// Checks the meshopt vectors polysmelt's tests write against meshoptimizer's own JavaScript
// build (the version package.json pins), and loads the packed GLBs in three.js:
//
//   cargo test --test meshopt_ref --test lossy
//   node tools/meshopt-ref/check.mjs target/tmp/meshopt-ref
//
// - vertex, index, filter: polysmelt's encoded bytes equal MeshoptEncoder's, byte for byte, and
//   both the reference decoder and the production decoder decode them to what polysmelt does.
//   Filtered integers may be a unit apart: the reference decoder rounds in doubles and the
//   production one in float SIMD, and those two are a unit apart now and then as well;
// - reorder: reorder_mesh equals MeshoptEncoder.reorderMesh;
// - glb: every accessor of each packed GLB, decoded by both decoders, equals the same accessor
//   in polysmelt's decoding of it; and GLTFLoader with MeshoptDecoder (three r183, the first
//   with KHR_meshopt_compression, and the latest) loads it with the same vertex data.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { MeshoptEncoder } from "meshoptimizer/encoder";
import { MeshoptDecoder } from "meshoptimizer/decoder";
// Not in the package exports; a module all the same.
import { MeshoptDecoder as ReferenceDecoder } from "./node_modules/meshoptimizer/meshopt_decoder_reference.js";

const root = process.argv[2] ?? "target/tmp/meshopt-ref";
await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);

let checks = 0;
let failures = 0;
function fail(what) {
  failures++;
  console.error(`FAIL ${what}`);
}

const read = (kind, name) => new Uint8Array(readFileSync(join(root, kind, name)));
const manifest = (kind) => JSON.parse(readFileSync(join(root, kind, "manifest.json"), "utf8"));

/** Where two byte arrays first differ, or -1 when they're the same. */
function differ(a, b) {
  if (a.length !== b.length) return Math.min(a.length, b.length);
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return i;
  return -1;
}

function same(what, ours, theirs) {
  checks++;
  const at = differ(ours, theirs);
  if (at >= 0) fail(`${what}: differs at byte ${at} (lengths ${ours.length} and ${theirs.length})`);
}

/**
 * Like `same`, but integers of `type` ("i8", "u8", "i16" or "u16") may be a unit apart, as
 * meshoptimizer's own decoders are from each other after a filter. Counts how many are.
 */
let offByOne = 0;
function near(what, ours, theirs, type) {
  if (!type) return same(what, ours, theirs);
  checks++;
  if (ours.length !== theirs.length) return fail(`${what}: lengths ${ours.length} and ${theirs.length}`);
  const T = { i8: Int8Array, u8: Uint8Array, i16: Int16Array, u16: Uint16Array }[type];
  const a = new T(ours.buffer.slice(ours.byteOffset, ours.byteOffset + ours.byteLength));
  const b = new T(theirs.buffer.slice(theirs.byteOffset, theirs.byteOffset + theirs.byteLength));
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > 1) return fail(`${what}: component ${i} is ${a[i]}, theirs ${b[i]}`);
    if (d === 1) offByOne++;
  }
}

/** The integer type a filter's output is compared in, by stride; none for exact data. */
function filtered(filter, stride) {
  if (filter === "OCTAHEDRAL" || filter === "QUATERNION") return stride === 4 ? "i8" : "i16";
  if (filter === "COLOR") return stride === 4 ? "u8" : "u16";
  return undefined;
}

// three's meshopt decoder looks for a worker global.
globalThis.self ??= globalThis;

const decoders = [
  ["reference decoder", ReferenceDecoder],
  ["decoder", MeshoptDecoder],
];

function decode(decoder, count, size, source, mode, filter) {
  const out = new Uint8Array(count * size);
  decoder.decodeGltfBuffer(out, count, size, source, mode, filter);
  return out;
}

// Vertex streams.
for (const v of manifest("vertex")) {
  const raw = read("vertex", v.raw);
  const ours = read("vertex", v.encoded);
  const theirs = MeshoptEncoder.encodeVertexBufferLevel(raw, v.count, v.size, v.level, v.version);
  same(`vertex ${v.encoded} encoding`, ours, theirs);
  for (const [name, d] of decoders) same(`vertex ${v.encoded} by the ${name}`, decode(d, v.count, v.size, ours, "ATTRIBUTES"), raw);
}

// Index streams.
for (const v of manifest("index")) {
  const raw = read("index", v.raw);
  const ours = read("index", v.encoded);
  const encode = v.mode === "TRIANGLES" ? MeshoptEncoder.encodeIndexBuffer : MeshoptEncoder.encodeIndexSequence;
  same(`index ${v.encoded} encoding`, ours, encode(raw, v.count, 4));
  for (const [name, d] of decoders) same(`index ${v.encoded} by the ${name}`, decode(d, v.count, 4, ours, v.mode), read("index", v.decoded));
}

// Filters: encoded the same, and decoded the same through a vertex stream that carries them.
const filterEncoders = {
  OCTAHEDRAL: (src, v) => MeshoptEncoder.encodeFilterOct(src, v.count, v.stride, v.bits),
  QUATERNION: (src, v) => MeshoptEncoder.encodeFilterQuat(src, v.count, v.stride, v.bits),
  EXPONENTIAL: (src, v) => MeshoptEncoder.encodeFilterExp(src, v.count, v.stride, v.bits, v.mode),
  COLOR: (src, v) => MeshoptEncoder.encodeFilterColor(src, v.count, v.stride, v.bits),
};
for (const v of manifest("filter")) {
  const src = read("filter", v.source);
  const floats = new Float32Array(src.buffer, src.byteOffset, src.byteLength / 4);
  const ours = read("filter", v.encoded);
  same(`filter ${v.encoded} encoding`, ours, filterEncoders[v.filter](floats, v));
  const stream = MeshoptEncoder.encodeGltfBuffer(ours, v.count, v.stride, "ATTRIBUTES", 1);
  for (const [name, d] of decoders) {
    near(`filter ${v.encoded} by the ${name}`, read("filter", v.decoded), decode(d, v.count, v.stride, stream, "ATTRIBUTES", v.filter), filtered(v.filter, v.stride));
  }
}

// Reordering.
for (const v of manifest("reorder")) {
  const raw = read("reorder", v.raw);
  const indices = new Uint32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  const [remap, unique] = MeshoptEncoder.reorderMesh(indices, v.triangles, v.optsize);
  checks++;
  if (unique !== v.unique) fail(`reorder ${v.raw} ${v.optsize}: ${v.unique} vertices, reorderMesh has ${unique}`);
  same(`reorder ${v.raw} optsize=${v.optsize} remap`, read("reorder", v.remap), new Uint8Array(remap.buffer, remap.byteOffset, remap.byteLength));
  same(`reorder ${v.raw} optsize=${v.optsize} indices`, read("reorder", v.indices), new Uint8Array(indices.buffer));
}

// GLBs.
function parseGlb(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLength = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));
  const at = 20 + jsonLength;
  const bin = at < bytes.length ? bytes.subarray(at + 8, at + 8 + view.getUint32(at, true)) : new Uint8Array();
  return { json, bin };
}

/** Each buffer view's bytes and stride, meshopt-compressed views decoded by `decoder`. */
function views({ json, bin }, decoder) {
  return (json.bufferViews ?? []).map((v) => {
    const ext = v.extensions?.KHR_meshopt_compression ?? v.extensions?.EXT_meshopt_compression;
    if (!ext) return { data: bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), stride: v.byteStride };
    const source = bin.subarray(ext.byteOffset ?? 0, (ext.byteOffset ?? 0) + ext.byteLength);
    const filter = ext.filter ?? "NONE";
    return { data: decode(decoder, ext.count, ext.byteStride, source, ext.mode, filter), stride: ext.byteStride, type: filtered(filter, ext.byteStride) };
  });
}

const sizes = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const widths = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

/** An accessor's elements packed tightly (column padding of small matrices aside). */
function accessor(json, vs, i) {
  const a = json.accessors[i];
  const size = sizes[a.componentType] * widths[a.type];
  const out = new Uint8Array(a.count * size);
  if (a.bufferView === undefined) return out;
  const { data, stride } = vs[a.bufferView];
  const step = stride ?? size;
  for (let k = 0; k < a.count; k++) {
    const from = (a.byteOffset ?? 0) + k * step;
    out.set(data.subarray(from, from + size), k * size);
  }
  return out;
}

const glbs = manifest("glb");
for (const g of glbs) {
  const packed = parseGlb(read("glb", g.packed));
  const plain = parseGlb(read("glb", g.decoded));
  const plainViews = views(plain, null);
  for (const [name, d] of decoders) {
    const vs = views(packed, d);
    for (let i = 0; i < packed.json.accessors.length; i++) {
      const type = vs[packed.json.accessors[i].bufferView]?.type;
      near(`${g.packed} accessor ${i} by the ${name}`, accessor(plain.json, plainViews, i), accessor(packed.json, vs, i), type);
    }
  }
}

// three.js: GLTFLoader with MeshoptDecoder, each release. Node has no image decoding, so the
// loader's notes that it couldn't load the model's texture are dropped.
const error = console.error;
console.error = (...args) => String(args[0]).includes("Couldn't load texture") || error(...args);
for (const three of ["three-r183", "three"]) {
  const { GLTFLoader } = await import(`${three}/examples/jsm/loaders/GLTFLoader.js`);
  const { MeshoptDecoder: ThreeDecoder } = await import(`${three}/examples/jsm/libs/meshopt_decoder.module.js`);
  for (const g of glbs) {
    const bytes = read("glb", g.packed);
    const plain = parseGlb(read("glb", g.decoded));
    const plainViews = views(plain, null);
    const loader = new GLTFLoader().setMeshoptDecoder(ThreeDecoder);
    checks++;
    let gltf;
    try {
      gltf = await loader.parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), "");
    } catch (e) {
      fail(`${three} ${g.packed}: ${e.message ?? e}`);
      continue;
    }
    const meshes = [];
    gltf.scene.traverse((o) => o.isMesh && meshes.push(o));
    checks++;
    if (meshes.length === 0) fail(`${three} ${g.packed}: no meshes`);
    if (gltf.animations.length !== (plain.json.animations ?? []).length) fail(`${three} ${g.packed}: ${gltf.animations.length} animations`);
    // Each primitive's attributes as three holds them, against polysmelt's decoding.
    const prims = plain.json.meshes.flatMap((m) => m.primitives);
    for (const [k, mesh] of meshes.entries()) {
      const prim = prims[k];
      for (const [semantic, i] of Object.entries(prim.attributes)) {
        const name = { POSITION: "position", NORMAL: "normal", TANGENT: "tangent", TEXCOORD_0: "uv", COLOR_0: "color", JOINTS_0: "skinIndex", WEIGHTS_0: "skinWeight" }[semantic];
        const attr = mesh.geometry.getAttribute(name);
        if (!attr) {
          fail(`${three} ${g.packed}: no ${name}`);
          continue;
        }
        const arr = attr.isInterleavedBufferAttribute ? null : attr.array;
        if (!arr) continue;
        const type = views(parseGlb(bytes), MeshoptDecoder)[parseGlb(bytes).json.accessors[i].bufferView]?.type;
        near(`${three} ${g.packed} ${semantic}`, accessor(plain.json, plainViews, i), new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), type);
      }
      checks++;
      if (prim.targets && !(mesh.geometry.morphAttributes.position?.length > 0)) fail(`${three} ${g.packed}: no morph targets`);
    }
  }
}

console.log(`${checks} checks (${offByOne} filtered components a unit apart) against meshoptimizer ${JSON.parse(readFileSync(new URL("node_modules/meshoptimizer/package.json", import.meta.url))).version}, ${failures} failed`);
process.exit(failures ? 1 : 0);
