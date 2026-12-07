# glTF tools

Besides reading other formats into glTF, polysmelt has tools for glTF files themselves:
compressing and decompressing them with meshopt, and packing a `.gltf` and its files into one
GLB. They work on the GLB bytes directly and don't need the file decoded first.

## Compression (`gltf`)

- `gltf::compress` compresses a GLB losslessly with `EXT_meshopt_compression`, keeping any
  quantization it has.
- `gltf::compress_with` takes `CompressOptions`: the extension (`EXT` or `KHR`, whose version 1
  attribute codec is smaller), the codec level, the `COLOR` filter, and gltfpack's lossy steps,
  quantization and reordering. Any glTF or GLB goes in, already compressed or not.
- `gltf::compress_report` does the same and says what each encoded buffer view holds: its
  semantic, element count, bytes before, after quantizing and after encoding, bits, filter,
  exponent mode and codec mode.
- `gltf::decompress` turns a meshopt-compressed GLB back into a plain one. Quantization is kept;
  use `Document::decode` to turn quantized attributes into floats too.

```rust
use polysmelt::gltf::{self, CompressOptions};
use polysmelt::meshopt::{Quantization, TriangleOrder};

let bits = Quantization {
    position: 12, texcoord: 12, normal: 8, tangent: 8, weights: 8,
    rotation: 10, translation: 14, scale: 14,
    ..Quantization::DEFAULT
};
let options = CompressOptions::KHR.level(3).quantize(bits).reorder(TriangleOrder::Strip);
let (small, report) = gltf::compress_report(&glb, options)?;
```

With the `serde` feature, `CompressOptions`, `Quantization` and the report serialize, and
fields left out of a settings file take their defaults.

### Quantization

`Quantization` holds bits per kind of stream, with gltfpack's meanings and defaults (0 keeps
that kind as floats):

| Field | gltfpack | Stored as |
|---|---|---|
| `position`, `position_mode` | `-vp`, `-vpf` | floats, `EXPONENTIAL` filter at bits + 1 |
| `texcoord`, `texcoord_mode` | `-vt`, `-vtf` | floats, `EXPONENTIAL` filter at bits + 1 |
| `normal`, `tangent` | `-vn` | `OCTAHEDRAL` filter, bytes up to 8 bits |
| `color` | `-vc` | `COLOR` filter (KHR), or normalized integers |
| `weights` | | normalized bytes up to 8 bits, sums kept |
| `morph`, `morph_mode` | | position deltas: `EXPONENTIAL`; normal and tangent deltas: `EXPONENTIAL`, clamped |
| `rotation` | `-ar` | `QUATERNION` filter |
| `translation`, `translation_mode` | `-at` | `EXPONENTIAL` filter |
| `scale`, `scale_mode` | `-as` | `EXPONENTIAL` filter |

Positions stay floats through the exponential filter, so skinned and morphed meshes are
quantized like static ones and no node, skin or texture transform changes. Joint indices that
fit a byte become bytes. A track whose keys stay within 0.1 mm, 0.1 degree or 0.1% of its first
keeps one key, as gltfpack does.

### Reordering

`reorder` welds vertices that are the same in every attribute and morph target, gives
unindexed triangle lists indices, then puts each triangle list in vertex cache order and
vertices in the order they're first used. `TriangleOrder::Strip` compresses smallest (gltfpack's
`-cc`, and with `KHR` its `-cz`); `TriangleOrder::Cache` is the faster order for the GPU
(gltfpack's `-c`). It works with either extension. `meshopt::reorder_mesh` does the same on raw
index lists and returns the vertex remap.

### Determinism

The quantizers, filters, codecs and reorderers use integer arithmetic and single-precision
addition, multiplication and division in a fixed order, with no library math. The same input
and options give the same bytes on every platform and thread count (CI pins a test model's
output on Linux and Windows). `meshopt::ENCODER_VERSION` changes whenever any of them writes different bytes,
so it belongs in a cache key.

### Decoding, and which viewers read the output

polysmelt decodes both extensions, every codec version and level, and every filter, natively
and on wasm32. Its encoders write meshoptimizer 1.3.0's bytes exactly, and CI decodes them with
meshoptimizer's reference decoder and its production decoder (`tools/meshopt-ref`). Filtered
integers may decode a unit apart between decoders: meshoptimizer's own two decoders differ the
same way.

three.js reads `EXT_meshopt_compression` in any release with meshopt support.
`KHR_meshopt_compression` needs **three.js r183** (0.183.0) or later, with `MeshoptDecoder` set on
`GLTFLoader`. CI loads every variant in r183 and r187 and compares the vertex data.

### Sizes against gltfpack

`tools/meshopt-ref/sizes.mjs` compresses with polysmelt and gltfpack 1.3.0 at the same bits:
12-bit positions and texture coordinates (exponential filter), 8-bit normals, tangents and
colors, 10-bit rotations, 14-bit translations and scales. gltfpack also gets `-kn -km -ke -kv
-ac -af 0`, so it keeps nodes, materials, attributes and keyframes as polysmelt does. Image
bytes are left out. Models are from the Khronos glTF sample assets (Sponza without its images).

| Model | Kind | Source | EXT, cache (`-c`) | EXT, strip (`-cc`) | KHR level 3, strip (`-cz`) |
|---|---|--:|--:|--:|--:|
| Fox | skinned character | 136,088 | 31,176 (84.8%) | 30,360 (102.8%) | 29,244 (102.9%) |
| BrainStem | animation-heavy skinned | 3,194,848 | 441,952 (86.9%) | 411,348 (103.6%) | 389,052 (103.9%) |
| DamagedHelmet | static prop | 560,692 | 149,452 (93.4%) | 132,988 (100.3%) | 125,628 (100.3%) |
| Sponza | big environment | 9,618,424 | 1,931,364 (78.4%) | 1,817,496 (93.7%) | 1,696,980 (94.1%) |
| MorphStressTest | morph targets | 397,072 | 44,588 (102.1%) | 42,924 (106.5%) | 35,640 (99.7%) |

Bytes from polysmelt, with the percentage of gltfpack's size for the same codec and order.

`KHR_meshopt_compression` at level 3 against `EXT_meshopt_compression`, both in strip order:

| Model | polysmelt | gltfpack |
|---|--:|--:|
| Fox | 3.7% smaller | 3.8% smaller |
| BrainStem | 5.4% smaller | 5.6% smaller |
| DamagedHelmet | 5.5% smaller | 5.6% smaller |
| Sponza | 6.6% smaller | 7.0% smaller |
| MorphStressTest | 17.0% smaller | 11.3% smaller |

## Packing (`gltf`)

- `gltf::pack_glb` turns a `.gltf` and the files it refers to into one GLB, and
  `gltf::pack_glb_decompressed` does the same while decompressing meshopt data.
- `gltf::files_in` is a fetch for those that stays inside the model's folder, so a `.gltf` can't
  read files outside it (it needs the `fs` feature).

## The meshopt bitstreams (`meshopt`)

The `meshopt` module is a Rust port of meshoptimizer's codecs for `EXT_meshopt_compression` and
`KHR_meshopt_compression`, byte for byte meshoptimizer's own output on its test vectors:

- the attribute encoder (codec versions 0 and 1, levels 0 to 3), the triangle and index-sequence
  encoders, and their size bounds;
- the filter encoders: octahedral, quaternion, exponential (all four exponent modes) and color;
- decoders for every mode and filter;
- `quantize_stream` and `encode_stream`, the per-accessor step `compress_with` uses: a stream's
  bytes, quantized and filtered for its semantic, encoded, with the accessor that decodes it
  and its stats;
- the reorderers: `optimize_vertex_cache_with`, `optimize_overdraw`,
  `optimize_vertex_fetch_remap` and `reorder_mesh`, which matches meshoptimizer's `reorderMesh`.

`cargo run --example meshopt -- sample out.glb` writes a small compressed test file, and
`cargo run --release --example meshopt -- lossy -vp 12 -ar 10 -ce khr -l 3 -o strip in.glb out.glb`
compresses a model with gltfpack-style flags and prints each kind of stream's stats.
