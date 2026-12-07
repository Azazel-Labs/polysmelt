//! Lossy meshopt compression through the public API: `gltf::compress_report` with quantization
//! and reordering on a skinned, morphed, animated model, decoded back with `gltf::decompress`
//! and checked against the original stream by stream. The decoded GLBs go to
//! `target/tmp/conformance/meshopt` for the Khronos validator, as CI runs it.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test model values are small"
)]

use std::path::Path;

use polysmelt::gltf::{self, CompressOptions};
use polysmelt::meshopt::{ExpMode, Filter, Mode, Quantization, Semantic, TriangleOrder};
use serde_json::{Value, json};

/// A glTF built up view by view.
#[derive(Default)]
struct Builder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Builder {
    fn view(&mut self, data: &[u8], stride: Option<usize>, target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut v = json!({ "buffer": 0, "byteOffset": self.bin.len(), "byteLength": data.len() });
        if let Some(s) = stride {
            v["byteStride"] = json!(s);
        }
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.bin.extend_from_slice(data);
        self.views.push(v);
        self.views.len() - 1
    }

    fn accessor(&mut self, view: usize, offset: usize, component: u32, count: usize, ty: &str) -> usize {
        self.accessors.push(json!({
            "bufferView": view, "byteOffset": offset, "componentType": component, "count": count, "type": ty,
        }));
        self.accessors.len() - 1
    }

    /// Floats in a view of their own, `n` per element, with bounds when `bounds`.
    fn floats(&mut self, data: &[f32], n: usize, target: Option<u32>, bounds: bool) -> usize {
        let ty = match n {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            _ => "MAT4",
        };
        let view = self.view(bytemuck::cast_slice(data), None, target);
        let a = self.accessor(view, 0, 5126, data.len() / n, ty);
        if bounds {
            let (mut lo, mut hi) = (vec![f32::MAX; n], vec![f32::MIN; n]);
            for e in data.chunks_exact(n) {
                for k in 0..n {
                    lo[k] = lo[k].min(e[k]);
                    hi[k] = hi[k].max(e[k]);
                }
            }
            self.accessors[a]["min"] = json!(lo);
            self.accessors[a]["max"] = json!(hi);
        }
        a
    }
}

/// A one pixel PNG, so the decoded outputs pass the validator.
const PNG: &[u8] =
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90\x77\x53\xde\
    \x00\x00\x00\x0cIDAT\x78\x9c\x63\x38\x90\x60\x00\x00\x03\x34\x01\x51\x84\x58\xe5\xba\
    \x00\x00\x00\x00IEND\xae\x42\x60\x82";

const RINGS: usize = 24;
const SIDES: usize = 32;
const KEYS: usize = 12;

/// A skinned cylinder with a morph target and two primitives sharing its vertices, animated by
/// linear, step and cubic samplers and a morph weight track; normals and texture coordinates
/// interleaved in one view; and an image.
#[allow(clippy::too_many_lines, reason = "one model, built in order")]
fn model() -> Vec<u8> {
    let mut b = Builder::default();
    let (mut pos, mut nrm_uv, mut tan, mut col, mut joints, mut wts, mut dpos, mut dnrm) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for r in 0..=RINGS {
        let t = r as f32 / RINGS as f32;
        for s in 0..=SIDES {
            let a = s as f32 / SIDES as f32 * std::f32::consts::TAU;
            let (sin, cos) = a.sin_cos();
            pos.extend([cos * 0.5, t * 2.0 - 1.0, sin * 0.5]);
            nrm_uv.extend([cos, 0.0, sin, s as f32 / SIDES as f32, t]);
            tan.extend([-sin, 0.0, cos, if s % 2 == 0 { 1.0 } else { -1.0 }]);
            col.extend([t, 1.0 - t, (a / 7.0).fract(), 1.0]);
            joints.extend([0u8, 1, 0, 0]);
            wts.extend([1.0 - t, t, 0.0, 0.0]);
            let bulge = (t * std::f32::consts::PI).sin() * 0.2;
            dpos.extend([cos * bulge, 0.0, sin * bulge]);
            dnrm.extend([cos * 0.1, -0.05, sin * 0.1]);
        }
    }
    let row = SIDES + 1;
    let (mut lower, mut upper) = (Vec::new(), Vec::new());
    for r in 0..RINGS {
        for s in 0..SIDES {
            let a = (r * row + s) as u16;
            let (b1, c, d) = (a + 1, a + row as u16, a + row as u16 + 1);
            let tris = if r < RINGS / 2 { &mut lower } else { &mut upper };
            tris.extend([a, c, b1, b1, c, d]);
        }
    }
    let count = pos.len() / 3;
    let p = b.floats(&pos, 3, Some(34962), true);
    let nv = b.view(bytemuck::cast_slice(&nrm_uv), Some(20), Some(34962));
    let n = b.accessor(nv, 0, 5126, count, "VEC3");
    let uv = b.accessor(nv, 12, 5126, count, "VEC2");
    let t = b.floats(&tan, 4, Some(34962), false);
    let c = b.floats(&col, 4, Some(34962), false);
    let jv = b.view(&joints, None, Some(34962));
    let j = b.accessor(jv, 0, 5121, count, "VEC4");
    let w = b.floats(&wts, 4, Some(34962), false);
    let dp = b.floats(&dpos, 3, Some(34962), true);
    let dn = b.floats(&dnrm, 3, Some(34962), false);
    let mut index = |tris: &[u16]| {
        let v = b.view(bytemuck::cast_slice(tris), None, Some(34963));
        b.accessor(v, 0, 5123, tris.len(), "SCALAR")
    };
    let (i0, i1) = (index(&lower), index(&upper));
    // Skin: two joints, inverse binds at y = 0 and y = -1.
    let ibm: Vec<f32> = [0.0f32, -1.0]
        .iter()
        .flat_map(|&y| [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., y, 0., 1.])
        .collect();
    let ibm = b.floats(&ibm, 16, None, false);
    // Animation keys.
    let times: Vec<f32> = (0..KEYS).map(|k| k as f32 / 10.0).collect();
    let input = b.floats(&times, 1, None, true);
    let mut rot = Vec::new();
    let mut trn = Vec::new();
    let mut scl = Vec::new();
    let mut mw = Vec::new();
    for k in 0..KEYS {
        let a = k as f32 * 0.13;
        let (s, c) = (a * 0.5).sin_cos();
        rot.extend([s * 0.6, s * 0.8, 0.0, c]);
        trn.extend([a.sin() * 0.3, 1.0 + a * 0.01, 0.0]);
        scl.extend([1.0 + a * 0.1, 1.0, 1.0 - a * 0.05]);
        mw.push((a * 2.0).sin().abs());
    }
    let rot = b.floats(&rot, 4, None, false);
    let trn = b.floats(&trn, 3, None, false);
    let scl = b.floats(&scl, 3, None, false);
    let mw = b.floats(&mw, 1, None, false);
    let cubic: Vec<f32> = (0..KEYS * 3)
        .flat_map(|k| [k as f32 * 0.01, 0.5, -(k as f32) * 0.02])
        .collect();
    let cubic = b.floats(&cubic, 3, None, false);
    let image = b.view(PNG, None, None);
    let attributes = json!({
        "POSITION": p, "NORMAL": n, "TANGENT": t, "TEXCOORD_0": uv, "COLOR_0": c, "JOINTS_0": j, "WEIGHTS_0": w,
    });
    let targets = json!([{ "POSITION": dp, "NORMAL": dn }]);
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "children": [1, 3] },
            { "children": [2] },
            { "translation": [0.0, 1.0, 0.0] },
            { "mesh": 0, "skin": 0 },
        ],
        "skins": [{ "inverseBindMatrices": ibm, "joints": [1, 2] }],
        "meshes": [{
            "primitives": [
                { "attributes": attributes, "indices": i0, "targets": targets, "material": 0 },
                { "attributes": attributes, "indices": i1, "targets": targets, "material": 0 },
            ],
            "weights": [0.0],
        }],
        "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
        "textures": [{ "source": 0 }],
        "images": [{ "bufferView": image, "mimeType": "image/png" }],
        "animations": [{
            "channels": [
                { "sampler": 0, "target": { "node": 2, "path": "rotation" } },
                { "sampler": 1, "target": { "node": 1, "path": "translation" } },
                { "sampler": 2, "target": { "node": 2, "path": "scale" } },
                { "sampler": 3, "target": { "node": 2, "path": "translation" } },
                { "sampler": 4, "target": { "node": 3, "path": "weights" } },
            ],
            "samplers": [
                { "input": input, "output": rot },
                { "input": input, "output": trn, "interpolation": "STEP" },
                { "input": input, "output": scl },
                { "input": input, "output": cubic, "interpolation": "CUBICSPLINE" },
                { "input": input, "output": mw },
            ],
        }],
        "bufferViews": b.views,
        "accessors": b.accessors,
        "buffers": [{ "byteLength": b.bin.len() }],
    });
    glb(&doc, &b.bin)
}

fn glb(json: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(json).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut bin = bin.to_vec();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + bin.len();
    let mut out = b"glTF".to_vec();
    for v in [2, total, j.len()] {
        out.extend((v as u32).to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(&j);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(&bin);
    out
}

/// A GLB's JSON and binary chunk.
fn parse(glb: &[u8]) -> (Value, Vec<u8>) {
    let len = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap()) as usize;
    let jl = len(12);
    let json = serde_json::from_slice(&glb[20..20 + jl]).unwrap();
    let at = 20 + jl;
    let bin = if at < glb.len() {
        glb[at + 8..at + 8 + len(at)].to_vec()
    } else {
        Vec::new()
    };
    (json, bin)
}

/// Accessor `a` of a plain GLB as floats per element, normalized integers scaled to -1..1 or
/// 0..1 as a reader takes them.
fn read(json: &Value, bin: &[u8], a: usize) -> Vec<Vec<f32>> {
    let acc = &json["accessors"][a];
    let view = &json["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let n = match acc["type"].as_str().unwrap() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        t => panic!("{t}"),
    };
    let component = acc["componentType"].as_u64().unwrap();
    let size = match component {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        _ => 4,
    };
    let normalized = acc["normalized"].as_bool() == Some(true);
    let stride = view["byteStride"].as_u64().map_or(n * size, |s| s as usize);
    let base = view["byteOffset"].as_u64().unwrap_or(0) as usize + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    (0..acc["count"].as_u64().unwrap() as usize)
        .map(|i| {
            (0..n)
                .map(|k| {
                    let at = base + i * stride + k * size;
                    let b = &bin[at..at + size];
                    match (component, normalized) {
                        (5120, true) => (f32::from(b[0].cast_signed()) / 127.0).max(-1.0),
                        (5121, true) => f32::from(b[0]) / 255.0,
                        (5122, true) => (f32::from(i16::from_le_bytes([b[0], b[1]])) / 32767.0).max(-1.0),
                        (5123, true) => f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0,
                        (5121, false) => f32::from(b[0]),
                        (5123, false) => f32::from(u16::from_le_bytes([b[0], b[1]])),
                        (5125, false) => u32::from_le_bytes(b.try_into().unwrap()) as f32,
                        (5126, _) => f32::from_le_bytes(b.try_into().unwrap()),
                        c => panic!("{c:?}"),
                    }
                })
                .collect()
        })
        .collect()
}

/// The accessor a primitive attribute, morph target attribute or sampler names.
fn at(json: &Value, pointer: &str) -> usize {
    json.pointer(pointer).and_then(Value::as_u64).unwrap() as usize
}

/// Writes a decoded GLB where CI's validator run finds it.
fn save(name: &str, glb: &[u8]) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("conformance")
        .join("meshopt");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(name), glb).unwrap();
}

fn close(a: &[Vec<f32>], b: &[Vec<f32>], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        for (k, (p, q)) in x.iter().zip(y).enumerate() {
            assert!((p - q).abs() <= tol, "{what} {i}.{k}: {p} vs {q}");
        }
    }
}

/// The small preset streams are asked for in: 12-bit positions and texture coordinates, 8-bit
/// normals, tangents and weights, 10-bit rotations, 14-bit translations and scales.
const SMALL: Quantization = Quantization {
    position: 12,
    texcoord: 12,
    normal: 8,
    tangent: 8,
    weights: 8,
    morph: 12,
    rotation: 10,
    translation: 14,
    scale: 14,
    ..Quantization::DEFAULT
};

#[test]
fn quantized_streams_decode_within_their_bits() {
    let input = model();
    let (src, src_bin) = parse(&input);
    for (name, options) in [
        ("khr", CompressOptions::KHR.level(3).quantize(SMALL)),
        ("ext", CompressOptions::EXT.quantize(SMALL)),
    ] {
        let (packed, report) = gltf::compress_report(&input, options).unwrap();
        assert_eq!(report.bytes_after, packed.len());
        assert!(
            packed.len() * 3 < input.len(),
            "{name}: {} of {}",
            packed.len(),
            input.len()
        );
        let (j, _) = parse(&packed);
        let required = j["extensionsRequired"].as_array().unwrap();
        assert!(required.contains(&json!("KHR_mesh_quantization")), "{name}");
        // Every stream is encoded, and says how.
        let find = |s: Semantic| report.views.iter().find(|v| v.stream.semantic == s).unwrap().stream;
        let p = find(Semantic::Position);
        assert_eq!(
            (p.filter, p.bits, p.exp_mode),
            (Filter::Exponential, 12, Some(ExpMode::SharedComponent))
        );
        assert_eq!(find(Semantic::Normal).filter, Filter::Octahedral);
        assert_eq!(find(Semantic::Rotation).filter, Filter::Quaternion);
        assert_eq!(find(Semantic::Translation).exp_mode, Some(ExpMode::SharedVector));
        assert_eq!(find(Semantic::Triangles).mode, Mode::Triangles);
        let color = if name == "khr" { Filter::Color } else { Filter::None };
        assert_eq!(find(Semantic::Color).filter, color);
        for v in &report.views {
            assert!(v.stream.bytes_after > 0 && v.stream.bytes_before > 0);
        }

        let plain = gltf::decompress(&packed).unwrap();
        save(&format!("lossy-{name}.glb"), &plain);
        let (out, bin) = parse(&plain);
        let both = |ptr: &str| (read(&src, &src_bin, at(&src, ptr)), read(&out, &bin, at(&out, ptr)));
        let prim = "/meshes/0/primitives/0";

        let (a, b) = both(&format!("{prim}/attributes/POSITION"));
        close(&a, &b, 1.0 / 2048.0, "POSITION");
        // Bounds are the decoded values', so a reader's checks hold.
        let acc = &out["accessors"][at(&out, &format!("{prim}/attributes/POSITION"))];
        let hi: Vec<f32> = (0..3)
            .map(|k| b.iter().map(|e| e[k]).fold(f32::MIN, f32::max))
            .collect();
        assert_eq!(acc["max"], json!(hi.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()));
        assert_eq!(acc["componentType"], 5126);

        let (a, b) = both(&format!("{prim}/attributes/NORMAL"));
        close(&a, &b, 0.02, "NORMAL");
        let n = &out["accessors"][at(&out, &format!("{prim}/attributes/NORMAL"))];
        assert_eq!(
            (n["componentType"].as_u64(), n["normalized"].as_bool()),
            (Some(5120), Some(true))
        );
        let (a, b) = both(&format!("{prim}/attributes/TANGENT"));
        close(&a, &b, 0.02, "TANGENT");
        let (a, b) = both(&format!("{prim}/attributes/TEXCOORD_0"));
        close(&a, &b, 1.0 / 4096.0, "TEXCOORD_0");
        let (a, b) = both(&format!("{prim}/attributes/COLOR_0"));
        // The KHR color filter truncates its chroma terms and keeps 7 bits of alpha.
        close(&a, &b, 2.5 / 255.0, "COLOR_0");
        let (a, b) = both(&format!("{prim}/attributes/JOINTS_0"));
        assert_eq!(a, b, "JOINTS_0");
        let (a, b) = both(&format!("{prim}/attributes/WEIGHTS_0"));
        close(&a, &b, 1.0 / 255.0, "WEIGHTS_0");
        for e in &b {
            assert!(
                (e.iter().sum::<f32>() - 1.0).abs() < 1e-5,
                "weights sum to {}",
                e.iter().sum::<f32>()
            );
        }
        let (a, b) = both(&format!("{prim}/targets/0/POSITION"));
        close(&a, &b, 0.2 / 2048.0, "morph POSITION");
        let (a, b) = both(&format!("{prim}/targets/0/NORMAL"));
        close(&a, &b, 1.0 / 256.0, "morph NORMAL");
        // Indices and lossless streams come back exactly.
        for ptr in [
            format!("{prim}/indices"),
            "/meshes/0/primitives/1/indices".into(),
            "/skins/0/inverseBindMatrices".into(),
            "/animations/0/samplers/0/input".into(),
            "/animations/0/samplers/3/output".into(),
            "/animations/0/samplers/4/output".into(),
        ] {
            let (a, b) = both(&ptr);
            assert_eq!(a, b, "{name}: {ptr}");
        }
        let (a, b) = both("/animations/0/samplers/0/output");
        for (x, y) in a.iter().zip(&b) {
            let dot: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
            assert!(dot.abs() > 0.9999, "rotation dot {dot}");
        }
        let (a, b) = both("/animations/0/samplers/1/output");
        close(&a, &b, 2.0 / 16384.0, "translation");
        let (a, b) = both("/animations/0/samplers/2/output");
        close(&a, &b, 2.0 / 16384.0, "scale");
        // The image is untouched.
        let image = |j: &Value, bin: &[u8]| {
            let v = &j["bufferViews"][at(j, "/images/0/bufferView")];
            let off = v["byteOffset"].as_u64().unwrap_or(0) as usize;
            bin[off..off + v["byteLength"].as_u64().unwrap() as usize].to_vec()
        };
        assert_eq!(image(&src, &src_bin), image(&out, &bin));
    }
}

/// Each triangle as its corners' positions, texture coordinates and morph deltas, starting
/// from its least corner.
fn triangles(glb: &[u8]) -> Vec<Vec<u32>> {
    let (j, bin) = parse(glb);
    let mut out = Vec::new();
    for p in 0..2 {
        let prim = format!("/meshes/0/primitives/{p}");
        let indices = read(&j, &bin, at(&j, &format!("{prim}/indices")));
        let attrs: Vec<Vec<Vec<f32>>> = ["attributes/POSITION", "attributes/TEXCOORD_0", "targets/0/POSITION"]
            .iter()
            .map(|a| read(&j, &bin, at(&j, &format!("{prim}/{a}"))))
            .collect();
        for t in indices.chunks_exact(3) {
            let corner = |i: &Vec<f32>| -> Vec<u32> {
                attrs
                    .iter()
                    .flat_map(|a| a[i[0] as usize].iter().map(|v| v.to_bits()))
                    .collect()
            };
            let c: Vec<Vec<u32>> = t.iter().map(corner).collect();
            let first = (0..3).min_by_key(|&k| &c[k]).unwrap();
            out.push((0..3).flat_map(|k| c[(first + k) % 3].clone()).collect());
        }
    }
    out.sort();
    out
}

#[test]
fn reordering_keeps_every_triangle_and_vertex() {
    let input = model();
    let before = triangles(&input);
    // The same streams laid out by the lossy path, without reordering.
    let relaid = gltf::compress_with(&input, CompressOptions::KHR.quantize(Quantization::NONE)).unwrap();
    for order in [TriangleOrder::Cache, TriangleOrder::Strip] {
        let packed = gltf::compress_with(&input, CompressOptions::KHR.reorder(order)).unwrap();
        let plain = gltf::decompress(&packed).unwrap();
        save(&format!("reorder-{order:?}.glb"), &plain);
        assert_eq!(triangles(&plain), before, "{order:?}");
        let (j, _) = parse(&plain);
        assert_eq!(j["accessors"][0]["count"], json!((RINGS + 1) * (SIDES + 1)));
        // Strip order is the size-first order. Cache order serves the GPU and may cost bytes
        // on a grid that is already in row order, so it is held to nothing here.
        if order == TriangleOrder::Strip {
            assert!(packed.len() < relaid.len(), "{} vs {}", packed.len(), relaid.len());
        }
    }
}

#[test]
fn unquantized_streams_stay_exact() {
    let input = model();
    let packed = gltf::compress_with(&input, CompressOptions::KHR.quantize(Quantization::NONE)).unwrap();
    let plain = gltf::decompress(&packed).unwrap();
    let ((a, abin), (b, bbin)) = (parse(&input), parse(&plain));
    for i in 0..a["accessors"].as_array().unwrap().len() {
        assert_eq!(read(&a, &abin, i), read(&b, &bbin, i), "accessor {i}");
    }
}

/// Lossless compression encodes animation keys and inverse bind matrices as well as meshes;
/// only the image stays raw, and every accessor decodes exactly.
#[test]
fn lossless_compression_covers_animations_and_skins() {
    let input = model();
    let packed = gltf::compress(&input).unwrap();
    let (j, _) = parse(&packed);
    let images: Vec<u64> = j["images"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["bufferView"].as_u64())
        .collect();
    for p in [
        "/skins/0/inverseBindMatrices",
        "/animations/0/samplers/0/input",
        "/animations/0/samplers/0/output",
    ] {
        assert!(j.pointer(p).is_some(), "{p}");
    }
    for (i, v) in j["bufferViews"].as_array().unwrap().iter().enumerate() {
        let encoded = v["extensions"]["EXT_meshopt_compression"].is_object();
        assert_eq!(encoded, !images.contains(&(i as u64)), "view {i}: {v}");
    }
    let plain = gltf::decompress(&packed).unwrap();
    let ((a, abin), (b, bbin)) = (parse(&input), parse(&plain));
    for i in 0..a["accessors"].as_array().unwrap().len() {
        assert_eq!(read(&a, &abin, i), read(&b, &bbin, i), "accessor {i}");
    }
}

/// FNV-1a, for a short stand-in of a whole output.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn output_is_the_same_everywhere() {
    let input = model();
    let options = CompressOptions::KHR.quantize(SMALL).reorder(TriangleOrder::Strip);
    let once = gltf::compress_with(&input, options).unwrap();
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let input = input.clone();
            std::thread::spawn(move || gltf::compress_with(&input, options).unwrap())
        })
        .collect();
    for t in threads {
        assert_eq!(t.join().unwrap(), once);
    }
    // Pinned across platforms (CI runs Linux and Windows). A change here changes what the
    // encoders write: bump `meshopt::ENCODER_VERSION` with it.
    assert_eq!(
        (fnv(&once), once.len(), polysmelt::meshopt::ENCODER_VERSION),
        (9_641_223_743_930_263_497, 20144, 2),
        "output changed"
    );
}

#[test]
fn bad_bits_are_refused() {
    let q = Quantization {
        position: 30,
        ..Quantization::DEFAULT
    };
    let e = gltf::compress_with(&model(), CompressOptions::KHR.quantize(q)).unwrap_err();
    assert_eq!(e.kind(), polysmelt::ErrorKind::Invalid);
}

#[cfg(feature = "serde")]
#[test]
fn options_serialize() {
    let options = CompressOptions::KHR.quantize(SMALL).reorder(TriangleOrder::Strip);
    let text = serde_json::to_string(&options).unwrap();
    assert_eq!(serde_json::from_str::<CompressOptions>(&text).unwrap(), options);
    // Fields left out take their defaults.
    let partial: CompressOptions = serde_json::from_str(r#"{"quantization":{"position":12}}"#).unwrap();
    assert_eq!(partial.quantization.unwrap().position, 12);
    assert_eq!(partial.quantization.unwrap().normal, Quantization::DEFAULT.normal);
    assert_eq!(partial.extension, CompressOptions::EXT.extension);
}

/// Writes the model packed every way, and polysmelt's decoding of each, for
/// `tools/meshopt-ref` to decode with meshoptimizer's decoders and load in three.js.
#[test]
fn reference_glbs() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("meshopt-ref").join("glb");
    std::fs::create_dir_all(&dir).unwrap();
    let input = model();
    std::fs::write(dir.join("input.glb"), &input).unwrap();
    let mut entries = Vec::new();
    for (name, options) in [
        ("ext", CompressOptions::EXT),
        ("khr", CompressOptions::KHR.level(3)),
        (
            "ext-small",
            CompressOptions::EXT.quantize(SMALL).reorder(TriangleOrder::Strip),
        ),
        ("khr-small", CompressOptions::KHR.level(3).quantize(SMALL)),
        (
            "khr-small-color",
            CompressOptions::KHR
                .level(3)
                .quantize(SMALL)
                .color_filter(true)
                .reorder(TriangleOrder::Strip),
        ),
        ("khr-default", CompressOptions::KHR.quantize(Quantization::DEFAULT)),
        (
            "soup-khr-small",
            CompressOptions::KHR
                .level(3)
                .quantize(SMALL)
                .reorder(TriangleOrder::Strip),
        ),
        (
            "soup-ext-small",
            CompressOptions::EXT.quantize(SMALL).reorder(TriangleOrder::Cache),
        ),
    ] {
        let input = if name.starts_with("soup") {
            soup()
        } else {
            input.clone()
        };
        let packed = gltf::compress_with(&input, options).unwrap();
        let decoded = gltf::decompress(&packed).unwrap();
        std::fs::write(dir.join(format!("{name}.glb")), &packed).unwrap();
        std::fs::write(dir.join(format!("{name}.decoded.glb")), &decoded).unwrap();
        entries.push(json!({ "packed": format!("{name}.glb"), "decoded": format!("{name}.decoded.glb") }));
    }
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&entries).unwrap()).unwrap();
}

const QUADS_X: usize = 10;
const QUADS_Y: usize = 5;
const SOUP_KEYS: usize = 10;

/// A skinned grid stored as a triangle soup (every quad its own six vertices, so grid points
/// repeat) with 16-bit joints that fit 8 bits, plus a primitive indexing the same vertices with
/// 8-bit indices; an image between the vertex views; and two animations. The first repeats its
/// keyframe times in two accessors, and has a track that never moves, one that moves less than
/// 0.1 mm, and one that moves. The second only has tracks that never move.
fn soup() -> Vec<u8> {
    let mut b = Builder::default();
    let (mut pos, mut uv, mut joints, mut wts) = (vec![], vec![], Vec::<u16>::new(), vec![]);
    for qy in 0..QUADS_Y {
        for qx in 0..QUADS_X {
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1)] {
                let (x, y) = (qx + dx, qy + dy);
                pos.extend([x as f32 * 0.1, y as f32 * 0.1, 0.0]);
                uv.extend([x as f32 / QUADS_X as f32, y as f32 / QUADS_Y as f32]);
                joints.extend([((x + y) % 3) as u16, 0, 0, 0]);
                wts.extend([1.0, 0.0, 0.0, 0.0]);
            }
        }
    }
    let count = pos.len() / 3;
    let p = b.floats(&pos, 3, Some(34962), true);
    let image = b.view(PNG, None, None);
    let t = b.floats(&uv, 2, Some(34962), false);
    let jv = b.view(bytemuck::cast_slice(&joints), None, Some(34962));
    let j = b.accessor(jv, 0, 5123, count, "VEC4");
    let w = b.floats(&wts, 4, Some(34962), false);
    let iv = b.view(&[0u8, 1, 2, 9, 10, 11], None, Some(34963));
    let i = b.accessor(iv, 0, 5121, 6, "SCALAR");
    let times: Vec<f32> = (0..SOUP_KEYS).map(|k| k as f32 * 0.1).collect();
    let (ta, tb) = (b.floats(&times, 1, None, true), b.floats(&times, 1, None, true));
    let slow: Vec<f32> = (0..SOUP_KEYS).map(|k| k as f32 * 0.2).collect();
    let tc = b.floats(&slow, 1, None, true);
    let still: Vec<f32> = (0..SOUP_KEYS).flat_map(|_| [0.0, 0.0, 0.0, 1.0]).collect();
    let still = b.floats(&still, 4, None, false);
    let drift: Vec<f32> = (0..SOUP_KEYS).flat_map(|k| [k as f32 * 5e-6, 0.0, 0.0]).collect();
    let drift = b.floats(&drift, 3, None, false);
    let moving: Vec<f32> = (0..SOUP_KEYS).flat_map(|k| [0.0, k as f32 * 0.1, 0.0]).collect();
    let moving = b.floats(&moving, 3, None, false);
    let ones: Vec<f32> = (0..SOUP_KEYS).flat_map(|_| [1.0, 1.0, 1.0]).collect();
    let ones = b.floats(&ones, 3, None, false);
    let turned: Vec<f32> = (0..SOUP_KEYS).flat_map(|_| [0.0, 0.0, 0.6, 0.8]).collect();
    let turned = b.floats(&turned, 4, None, false);
    let attributes = json!({ "POSITION": p, "TEXCOORD_0": t, "JOINTS_0": j, "WEIGHTS_0": w });
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 4] }],
        "nodes": [
            { "children": [1, 2, 3] },
            { "name": "a" },
            { "name": "b" },
            { "name": "c" },
            { "mesh": 0, "skin": 0 },
        ],
        "skins": [{ "joints": [1, 2, 3] }],
        "meshes": [{
            "primitives": [
                { "attributes": attributes, "material": 0 },
                { "attributes": attributes, "indices": i, "material": 0 },
            ],
        }],
        "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
        "textures": [{ "source": 0 }],
        "images": [{ "bufferView": image, "mimeType": "image/png" }],
        "animations": [
            {
                "name": "moves",
                "channels": [
                    { "sampler": 0, "target": { "node": 1, "path": "rotation" } },
                    { "sampler": 1, "target": { "node": 2, "path": "translation" } },
                    { "sampler": 2, "target": { "node": 3, "path": "translation" } },
                ],
                "samplers": [
                    { "input": ta, "output": still },
                    { "input": tb, "output": drift },
                    { "input": ta, "output": moving },
                ],
            },
            {
                "name": "holds",
                "channels": [
                    { "sampler": 0, "target": { "node": 1, "path": "scale" } },
                    { "sampler": 1, "target": { "node": 2, "path": "rotation" } },
                ],
                "samplers": [{ "input": tc, "output": ones }, { "input": tc, "output": turned }],
            },
        ],
        "bufferViews": b.views,
        "accessors": b.accessors,
        "buffers": [{ "byteLength": b.bin.len() }],
    });
    glb(&doc, &b.bin)
}

/// Each triangle of a primitive as its corners' positions and texture coordinates, starting
/// from its least corner; unindexed primitives read vertex by vertex.
fn corners(glb: &[u8], p: usize) -> Vec<Vec<u32>> {
    let (j, bin) = parse(glb);
    let prim = format!("/meshes/0/primitives/{p}");
    let attrs: Vec<Vec<Vec<f32>>> = ["POSITION", "TEXCOORD_0"]
        .iter()
        .map(|a| read(&j, &bin, at(&j, &format!("{prim}/attributes/{a}"))))
        .collect();
    let indices: Vec<usize> = match j.pointer(&format!("{prim}/indices")) {
        Some(_) => read(&j, &bin, at(&j, &format!("{prim}/indices")))
            .iter()
            .map(|e| e[0] as usize)
            .collect(),
        None => (0..attrs[0].len()).collect(),
    };
    let mut out: Vec<Vec<u32>> = indices
        .chunks_exact(3)
        .map(|t| {
            let c: Vec<Vec<u32>> = t
                .iter()
                .map(|&i| attrs.iter().flat_map(|a| a[i].iter().map(|v| v.to_bits())).collect())
                .collect();
            let first = (0..3).min_by_key(|&k| &c[k]).unwrap();
            (0..3).flat_map(|k| c[(first + k) % 3].clone()).collect()
        })
        .collect();
    out.sort();
    out
}

#[test]
fn soups_are_welded_and_indexed() {
    let input = soup();
    let packed = gltf::compress_with(
        &input,
        CompressOptions::KHR.quantize(SMALL).reorder(TriangleOrder::Strip),
    )
    .unwrap();
    let plain = gltf::decompress(&packed).unwrap();
    save("soup.glb", &plain);
    let (j, bin) = parse(&plain);
    // Every grid point once, and an index list for the soup.
    let grid = (QUADS_X + 1) * (QUADS_Y + 1);
    assert_eq!(
        j["accessors"][at(&j, "/meshes/0/primitives/0/attributes/POSITION")]["count"],
        json!(grid)
    );
    let soup_indices = &j["accessors"][at(&j, "/meshes/0/primitives/0/indices")];
    assert_eq!(soup_indices["count"], json!(QUADS_X * QUADS_Y * 6));
    assert_eq!(soup_indices["componentType"], json!(5123));
    // The same triangles, at 12 bits: compare against the quantized-only output.
    let quantized =
        gltf::decompress(&gltf::compress_with(&input, CompressOptions::KHR.quantize(SMALL)).unwrap()).unwrap();
    for p in 0..2 {
        assert_eq!(corners(&plain, p), corners(&quantized, p), "primitive {p}");
    }
    // Joints narrow to 8 bits, unchanged.
    let src = parse(&input);
    let joints = at(&j, "/meshes/0/primitives/0/attributes/JOINTS_0");
    assert_eq!(j["accessors"][joints]["componentType"], json!(5121));
    let mut want = read(&src.0, &src.1, at(&src.0, "/meshes/0/primitives/0/attributes/JOINTS_0"));
    let mut got = read(&j, &bin, joints);
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());
    want.dedup();
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    got.dedup();
    assert_eq!(got, want);
    // The image survives views being dropped and renumbered.
    let v = &j["bufferViews"][at(&j, "/images/0/bufferView")];
    let off = v["byteOffset"].as_u64().unwrap_or(0) as usize;
    assert_eq!(&bin[off..off + v["byteLength"].as_u64().unwrap() as usize], PNG);
}

/// (input count, output count) of each sampler of animation `n`.
fn keys(j: &Value, n: usize) -> Vec<(u64, u64)> {
    j["animations"][n]["samplers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let count = |k: &str| {
                j["accessors"][s[k].as_u64().unwrap() as usize]["count"]
                    .as_u64()
                    .unwrap()
            };
            (count("input"), count("output"))
        })
        .collect()
}

#[test]
fn constant_tracks_keep_one_key() {
    let input = soup();
    let k = SOUP_KEYS as u64;
    // Unquantized, only the track that never moves loses its keys.
    let exact =
        gltf::decompress(&gltf::compress_with(&input, CompressOptions::KHR.quantize(Quantization::NONE)).unwrap())
            .unwrap();
    let (j, _) = parse(&exact);
    assert_eq!(keys(&j, 0), [(1, 1), (k, k), (k, k)]);
    // Quantized, the drift under 0.1 mm goes too. In the second animation one track keeps its
    // keys, so the animation still lasts as long.
    let packed = gltf::compress_with(&input, CompressOptions::KHR.quantize(SMALL)).unwrap();
    let plain = gltf::decompress(&packed).unwrap();
    save("soup-tracks.glb", &plain);
    let (j, bin) = parse(&plain);
    assert_eq!(keys(&j, 0), [(1, 1), (1, 1), (k, k)]);
    assert_eq!(keys(&j, 1), [(k, k), (1, 1)]);
    // A collapsed track holds its first key from its first time.
    let src = parse(&input);
    for (n, s) in [(0, 0), (0, 1), (1, 1)] {
        let ptr = |k: &str| format!("/animations/{n}/samplers/{s}/{k}");
        let first = |json: &Value, bin: &[u8], k: &str| read(json, bin, at(json, &ptr(k)))[0].clone();
        assert_eq!(first(&j, &bin, "input"), first(&src.0, &src.1, "input"), "{n}/{s}");
        let (a, b) = (first(&j, &bin, "output"), first(&src.0, &src.1, "output"));
        close(&[a], &[b], 2.0 / 1024.0, &ptr("output"));
        let input = &j["accessors"][at(&j, &ptr("input"))];
        assert_eq!((input["count"].as_u64(), &input["min"]), (Some(1), &input["max"]));
    }
    // Repeated times share their bytes: the first animation's two one-key inputs are one, and
    // the times live in one view, one after another.
    let (pj, _) = parse(&packed);
    let place = |n: usize, s: usize| {
        let a = &pj["accessors"][at(&pj, &format!("/animations/{n}/samplers/{s}/input"))];
        (a["bufferView"].clone(), a["byteOffset"].as_u64().unwrap_or(0))
    };
    assert_eq!(place(0, 0), place(0, 1));
    assert_eq!(place(0, 2).0, place(1, 0).0);
    assert_ne!(place(0, 2).1, place(1, 0).1);
}
