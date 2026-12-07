//! Writes meshopt test vectors for `tools/meshopt-ref`, which checks them against meshoptimizer's
//! own JavaScript build: every encoder's bytes must match its encoder exactly, its decoders
//! (the reference decoder and the production one) must decode them to what polysmelt decodes,
//! and `reorder_mesh` must match `MeshoptEncoder.reorderMesh`. CI runs:
//!
//! ```text
//! cargo test --test meshopt_ref --test lossy
//! node tools/meshopt-ref/check.mjs target/tmp/meshopt-ref
//! ```
//!
//! Each vector is a few raw little-endian files under `target/tmp/meshopt-ref/<kind>/` and an
//! entry in that folder's `manifest.json`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test data is small and quantized from 0 up"
)]

use std::path::{Path, PathBuf};

use polysmelt::meshopt::{
    self, ExpMode, Filter, TriangleOrder, apply_filter, decode_index_buffer, encode_filter_color, encode_filter_exp,
    encode_filter_oct, encode_filter_quat, encode_index_buffer, encode_index_sequence, encode_vertex_buffer_level,
    reorder_mesh,
};
use serde_json::{Value, json};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("meshopt-ref")
}

/// Writes `bytes` as `<kind>/<name>` and returns the name.
fn put(kind: &str, name: &str, bytes: &[u8]) -> String {
    let d = dir().join(kind);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join(name), bytes).unwrap();
    name.to_owned()
}

fn manifest(kind: &str, entries: &[Value]) {
    let d = dir().join(kind);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("manifest.json"), serde_json::to_vec_pretty(entries).unwrap()).unwrap();
}

/// A small fixed generator, so the vectors are the same on every run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    /// From -1 to 1.
    fn unit(&mut self) -> f32 {
        self.next() as f32 / 2f32.powi(31) * 2.0 - 1.0
    }
}

/// Positions, normals, texture coordinates and indices.
type Mesh = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>);

/// A wavy sphere of `rings` by `sides` quads, with its triangles shuffled so the reorderers
/// have work to do.
fn sphere(rings: u32, sides: u32, rng: &mut Lcg) -> Mesh {
    let (mut p, mut n, mut uv) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..=rings {
        for s in 0..=sides {
            let (v, u) = (r as f32 / rings as f32, s as f32 / sides as f32);
            let (th, ph) = (v * std::f32::consts::PI, u * std::f32::consts::TAU);
            let d = [th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()];
            let k = 1.0 + 0.05 * (u * 37.0).sin() * (v * 23.0).cos();
            p.push(d.map(|c| c * k * 3.5));
            n.push(d);
            uv.push([u, v]);
        }
    }
    let mut tris = Vec::new();
    for r in 0..rings {
        for s in 0..sides {
            let a = r * (sides + 1) + s;
            let b = a + sides + 1;
            tris.push([a, b, a + 1]);
            tris.push([a + 1, b, b + 1]);
        }
    }
    for i in (1..tris.len()).rev() {
        tris.swap(i, rng.next() as usize % (i + 1));
    }
    (p, n, uv, tris.concat())
}

fn bytes<T: Copy, const N: usize>(v: &[[T; N]], f: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    v.iter().flat_map(|e| e.iter().flat_map(|&c| f(c))).collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

#[test]
fn reference_vectors() {
    let mut rng = Lcg(0x5eed);
    let (pos, nrm, uv, indices) = sphere(40, 64, &mut rng);
    let count = pos.len();
    let floats = bytes(&pos, f32::to_le_bytes);

    // Vertex streams: raw floats, 16-bit quantized positions, packed bytes and an odd stride,
    // through codec version 0 and every level of version 1.
    let quantized: Vec<u8> = pos
        .iter()
        .flat_map(|p| {
            let q = p.map(|c| ((c / 4.0 * 0.5 + 0.5) * 65535.0).round() as u16);
            [q[0], q[1], q[2], 0].into_iter().flat_map(u16::to_le_bytes)
        })
        .collect();
    let packed: Vec<u8> = nrm
        .iter()
        .zip(&uv)
        .flat_map(|(n, t)| {
            let b = |c: f32| ((c * 0.5 + 0.5) * 255.0).round() as u8;
            [b(n[0]), b(n[1]), b(n[2]), b(t[0] * 2.0 - 1.0)]
        })
        .collect();
    let odd: Vec<u8> = (0..count * 20)
        .map(|i| (rng.next() % 7) as u8 + (i % 20) as u8)
        .collect();
    let mut vertex = Vec::new();
    for (name, data, stride) in [
        ("floats", &floats, 12),
        ("quantized", &quantized, 8),
        ("packed", &packed, 4),
        ("odd", &odd, 20),
    ] {
        let raw = put("vertex", &format!("{name}.raw"), data);
        for (version, level) in [(0, 2), (1, 0), (1, 1), (1, 2), (1, 3)] {
            let enc = encode_vertex_buffer_level(data, stride, level, version);
            let file = put("vertex", &format!("{name}.v{version}l{level}.bin"), &enc);
            vertex.push(json!({ "raw": raw, "encoded": file, "count": count, "size": stride, "version": version, "level": level }));
        }
    }
    manifest("vertex", &vertex);

    // Index streams: shuffled triangles, the same in cache and strip order, and a line list.
    let cache = reorder_mesh(&indices, count, true, TriangleOrder::Cache).indices;
    let strip = reorder_mesh(&indices, count, true, TriangleOrder::Strip).indices;
    let mut index = Vec::new();
    for (name, list) in [("shuffled", &indices), ("cache", &cache), ("strip", &strip)] {
        let raw = put("index", &format!("{name}.raw"), &u32s(list));
        // The triangle codec may rotate a triangle's corners, so it decodes to what it decodes to.
        let tri = encode_index_buffer(list);
        let dec = put(
            "index",
            &format!("{name}.tri.dec"),
            &u32s(&decode_index_buffer(&tri, list.len()).unwrap()),
        );
        let enc = put("index", &format!("{name}.tri.bin"), &tri);
        index.push(json!({ "raw": raw, "encoded": enc, "decoded": dec, "count": list.len(), "mode": "TRIANGLES" }));
        let enc = put(
            "index",
            &format!("{name}.seq.bin"),
            &encode_index_sequence(list).unwrap(),
        );
        index.push(json!({ "raw": raw, "encoded": enc, "decoded": raw, "count": list.len(), "mode": "INDICES" }));
    }
    manifest("index", &index);

    // Filters, from floats to filtered bytes; `decoded` is what polysmelt makes of them.
    let tangents: Vec<[f32; 4]> = nrm
        .iter()
        .map(|n| [n[2], 0.0, -n[0], if rng.next() & 1 == 0 { 1.0 } else { -1.0 }])
        .collect();
    let quats: Vec<[f32; 4]> = (0..count)
        .map(|_| {
            let q = [rng.unit(), rng.unit(), rng.unit(), rng.unit()];
            let l = q.iter().map(|c| c * c).sum::<f32>().sqrt().max(1e-3);
            q.map(|c| c / l)
        })
        .collect();
    let colors: Vec<[f32; 4]> = (0..count)
        .map(|_| [0.0; 4].map(|_: f32| (rng.unit() * 0.5 + 0.5).clamp(0.0, 1.0)))
        .collect();
    let exp: Vec<f32> = pos.iter().flatten().map(|c| c * 1000.0 + rng.unit()).collect();
    let mut filters = Vec::new();
    let mut filter = |name: String,
                      kind: Filter,
                      source: Vec<f32>,
                      components: usize,
                      stride: usize,
                      bits: u32,
                      mode: Option<ExpMode>,
                      enc: Vec<u8>| {
        let src = put("filter", &format!("{name}.f32"), &f32s(&source));
        let mut dec = enc.clone();
        apply_filter(kind, &mut dec, stride).unwrap();
        let file = put("filter", &format!("{name}.bin"), &enc);
        let decoded = put("filter", &format!("{name}.dec"), &dec);
        filters.push(json!({
            "source": src, "encoded": file, "decoded": decoded, "count": source.len() / components,
            "stride": stride, "bits": bits, "filter": kind.as_str(), "mode": mode.map(|m| format!("{m:?}")),
        }));
    };
    for (stride, bits) in [(4, 8), (4, 6), (8, 12), (8, 16)] {
        let flat: Vec<f32> = tangents.iter().flatten().copied().collect();
        filter(
            format!("oct{bits}"),
            Filter::Octahedral,
            flat,
            4,
            stride,
            bits,
            None,
            encode_filter_oct(&tangents, stride, bits),
        );
    }
    for bits in [8, 10, 12, 16] {
        let flat: Vec<f32> = quats.iter().flatten().copied().collect();
        filter(
            format!("quat{bits}"),
            Filter::Quaternion,
            flat,
            4,
            8,
            bits,
            None,
            encode_filter_quat(&quats, bits),
        );
    }
    for (bits, mode) in [
        (13, ExpMode::Separate),
        (13, ExpMode::SharedVector),
        (15, ExpMode::SharedComponent),
        (15, ExpMode::Clamped),
        (24, ExpMode::Separate),
    ] {
        filter(
            format!("exp{bits}{mode:?}"),
            Filter::Exponential,
            exp.clone(),
            3,
            12,
            bits,
            Some(mode),
            encode_filter_exp(&exp, 12, bits, mode),
        );
    }
    for (stride, bits) in [(4, 8), (4, 5), (8, 10), (8, 16)] {
        let flat: Vec<f32> = colors.iter().flatten().copied().collect();
        filter(
            format!("color{bits}"),
            Filter::Color,
            flat,
            4,
            stride,
            bits,
            None,
            encode_filter_color(&colors, stride, bits),
        );
    }
    manifest("filter", &filters);

    // Reordering: triangles both ways, and points, against `reorderMesh`.
    let mut reorder = Vec::new();
    let gappy: Vec<u32> = indices.iter().map(|&i| i * 2).collect();
    for (name, list, triangles) in [
        ("sphere", &indices, true),
        ("gappy", &gappy, true),
        ("points", &gappy, false),
    ] {
        let vertex_count = *list.iter().max().unwrap() as usize + 1;
        let raw = put("reorder", &format!("{name}.raw"), &u32s(list));
        for (order, optsize) in [(TriangleOrder::Cache, false), (TriangleOrder::Strip, true)] {
            let r = reorder_mesh(list, vertex_count, triangles, order);
            let tag = format!("{name}.{optsize}");
            reorder.push(json!({
                "raw": raw, "triangles": triangles, "optsize": optsize, "unique": r.vertex_count,
                "indices": put("reorder", &format!("{tag}.indices"), &u32s(&r.indices)),
                "remap": put("reorder", &format!("{tag}.remap"), &u32s(&r.remap)),
            }));
        }
    }
    manifest("reorder", &reorder);

    std::fs::write(
        dir().join("version.json"),
        json!({ "encoder": meshopt::ENCODER_VERSION }).to_string(),
    )
    .unwrap();
}
