//! Meshopt-compresses or decompresses a GLB.
//!
//! ```text
//! cargo run --example meshopt -- compress     in.glb out.glb
//! cargo run --example meshopt -- compress-khr in.glb out.glb
//! cargo run --example meshopt -- decompress   in.glb out.glb
//! cargo run --example meshopt -- pack         in.gltf out.glb
//! cargo run --example meshopt -- sample       out.glb
//! cargo run --example meshopt -- lossy [flags] in.glb out.glb
//! ```
//!
//! `compress` writes `EXT_meshopt_compression`, losslessly; `compress-khr` writes
//! `KHR_meshopt_compression` at level 3 with vertex colors `COLOR`-filtered (gltfpack's `-cz`
//! codec settings). `sample` writes a small compressed test file (a textured, wavy grid) without
//! any input.
//!
//! `lossy` quantizes and reorders as well, and prints what each kind of stream came to. Its
//! flags follow gltfpack's where they mean the same: `-vp -vt -vn -vc -ar -at -as N` set the
//! bits (gltfpack's defaults otherwise; positions and texture coordinates always go through the
//! exponential filter, as with gltfpack's `-vpf -vtf`), `-ce ext|khr` the extension (KHR
//! unless told), `-l N` the KHR level (3), `-o cache|strip|none` the triangle order (strip),
//! `-pm separate|shared-vector|shared-component|clamped` the positions' exponent mode, and
//! `-cf` allows the `COLOR` filter.

use std::path::Path;

use polysmelt::gltf::{self, CompressOptions};
use polysmelt::mesh::{Material, Mesh, Prim};
use polysmelt::meshopt::{ExpMode, Quantization, Semantic, TriangleOrder};

/// `lossy`'s options from its flags, and the input and output paths after them.
fn lossy_options(args: &[String]) -> Result<(CompressOptions, &str, &str), String> {
    let mut q = Quantization::DEFAULT;
    let (mut khr, mut level, mut color_filter) = (true, 3, false);
    let mut order = Some(TriangleOrder::Strip);
    let mut it = args.iter();
    let mut paths = Vec::new();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} needs a value"));
        let mut bits = || -> Result<u8, String> { value()?.parse().map_err(|e| format!("{a}: {e}")) };
        match a.as_str() {
            "-vp" => q.position = bits()?,
            "-vt" => q.texcoord = bits()?,
            "-vn" => {
                (q.normal, q.tangent) = {
                    let b = bits()?;
                    (b, b.min(8))
                }
            }
            "-vc" => q.color = bits()?,
            "-ar" => q.rotation = bits()?,
            "-at" => q.translation = bits()?,
            "-as" => q.scale = bits()?,
            "-l" => level = bits()?,
            "-cf" => color_filter = true,
            "-ce" => {
                khr = match value()?.as_str() {
                    "ext" => false,
                    "khr" => true,
                    e => return Err(format!("-ce {e}")),
                };
            }
            "-o" => {
                order = match value()?.as_str() {
                    "cache" => Some(TriangleOrder::Cache),
                    "strip" => Some(TriangleOrder::Strip),
                    "none" => None,
                    o => return Err(format!("-o {o}")),
                };
            }
            "-pm" => {
                q.position_mode = match value()?.as_str() {
                    "separate" => ExpMode::Separate,
                    "shared-vector" => ExpMode::SharedVector,
                    "shared-component" => ExpMode::SharedComponent,
                    "clamped" => ExpMode::Clamped,
                    m => return Err(format!("-pm {m}")),
                };
            }
            p => paths.push(p),
        }
    }
    let [input, out] = paths[..] else {
        return Err("lossy needs an input and an output".into());
    };
    let codec = if khr {
        CompressOptions::KHR.level(level)
    } else {
        CompressOptions::EXT
    };
    let mut options = codec.color_filter(color_filter).quantize(q);
    if let Some(order) = order {
        options = options.reorder(order);
    }
    Ok((options, input, out))
}

/// Writes `lossy`'s output and prints its bytes by kind of stream.
fn lossy(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (options, input, out) = lossy_options(args)?;
    let (glb, report) = gltf::compress_report(&std::fs::read(input)?, options)?;
    std::fs::write(out, &glb)?;
    println!("{input}: {} -> {} bytes", report.bytes_before, report.bytes_after);
    let mut kinds: Vec<(Semantic, [usize; 3], String)> = Vec::new();
    for v in &report.views {
        let s = v.stream;
        let how = format!(
            "{} bits {} {}{}",
            s.bits,
            s.mode,
            s.filter,
            s.exp_mode.map(|m| format!(" {m:?}")).unwrap_or_default()
        );
        match kinds.iter_mut().find(|k| k.0 == s.semantic && k.2 == how) {
            Some(k) => {
                k.1[0] += s.bytes_before;
                k.1[1] += s.bytes_quantized;
                k.1[2] += s.bytes_after;
            }
            None => kinds.push((s.semantic, [s.bytes_before, s.bytes_quantized, s.bytes_after], how)),
        }
    }
    for (semantic, [before, quantized, after], how) in kinds {
        println!(
            "  {:<14} {before:>10} {quantized:>10} {after:>10}  {how}",
            format!("{semantic:?}")
        );
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss, reason = "a 25 by 25 grid")]
fn sample() -> polysmelt::Result<Vec<u8>> {
    let n = 24u32;
    let mut prim = Prim::default();
    for y in 0..=n {
        for x in 0..=n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            prim.positions
                .push([u - 0.5, (u * 9.0).sin() * (v * 5.0).cos() * 0.05, v - 0.5]);
            prim.normals.push([0.0, 1.0, 0.0]);
            prim.uvs.push([u, v]);
        }
    }
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            prim.indices.extend([a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]);
        }
    }
    let mesh = Mesh {
        prims: vec![prim],
        materials: vec![Material::plain("grid", [0.8, 0.6, 0.3, 1.0])],
        images: Vec::new(),
        skeleton: Vec::new(),
    };
    gltf::compress(&mesh.to_glb()?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "lossy") {
        return lossy(&args[1..]);
    }
    let (out, glb) = match args.as_slice() {
        [cmd, input, out] => {
            let data = std::fs::read(input)?;
            let glb = match cmd.as_str() {
                "compress" => gltf::compress(&data)?,
                "compress-khr" => {
                    let options = gltf::CompressOptions::KHR.level(3).color_filter(true);
                    gltf::compress_with(&data, options)?
                }
                "decompress" => gltf::decompress(&data)?,
                "pack" => {
                    let dir = Path::new(input).parent().unwrap_or(Path::new("."));
                    gltf::pack_glb(&data, gltf::files_in(dir))?
                }
                c => return Err(format!("unknown command {c}").into()),
            };
            (out, glb)
        }
        [cmd, out] if cmd == "sample" => (out, sample()?),
        _ => {
            return Err("usage: meshopt compress|compress-khr|decompress|pack <in> <out> | sample <out> | lossy [flags] <in> <out>".into());
        }
    };
    std::fs::write(out, &glb)?;
    println!("wrote {} bytes to {out}", glb.len());
    Ok(())
}
