// Compares polysmelt's lossy meshopt output with gltfpack's at the same bits, on whatever GLBs
// are given. A size comparison, not a timing: run it anywhere.
//
//   cargo build --release --example meshopt
//   node tools/meshopt-ref/sizes.mjs a.glb b.glb ...
//
// Both get 12-bit positions and texture coordinates (through the exponential filter: gltfpack's
// -vpf -vtf), 8-bit normals, tangents and colors, 10-bit rotations and 14-bit translations and
// scales. gltfpack keeps nodes, materials, extras, vertex attributes and keyframes (-kn -km -ke
// -kv -ac -af 0), as polysmelt does; both collapse constant tracks to one key. Image bytes are left out of the totals: neither tool touches them.
// Every polysmelt output is also decoded with meshoptimizer's decoder, which must not throw.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";
import { MeshoptDecoder } from "meshoptimizer/decoder";

await MeshoptDecoder.ready;
const here = fileURLToPath(new URL(".", import.meta.url));
const exe = join(here, "..", "..", "target", "release", "examples", process.platform === "win32" ? "meshopt.exe" : "meshopt");
const gltfpack = join(here, "node_modules", "gltfpack", "cli.js");
const bits = ["-vp", "12", "-vt", "12", "-vn", "8", "-vc", "8", "-ar", "10", "-at", "14", "-as", "14"];
const configs = [
  { name: "EXT, cache order (-c)", ours: ["-ce", "ext", "-o", "cache", "-pm", "separate"], theirs: ["-c"] },
  { name: "EXT, strip order (-cc)", ours: ["-ce", "ext", "-o", "strip"], theirs: ["-cc"] },
  { name: "KHR level 3, strip order (-cz)", ours: ["-ce", "khr", "-l", "3", "-o", "strip", "-cf"], theirs: ["-cz"] },
];

function parseGlb(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLength = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));
  const at = 20 + jsonLength;
  const bin = at < bytes.length ? bytes.subarray(at + 8, at + 8 + view.getUint32(at, true)) : new Uint8Array();
  return { json, bin };
}

/** The file's bytes without its embedded images. */
function geometryBytes(bytes) {
  const { json } = parseGlb(bytes);
  const images = (json.images ?? []).filter((i) => i.bufferView !== undefined).reduce((n, i) => n + json.bufferViews[i.bufferView].byteLength, 0);
  return bytes.length - images;
}

/** Decodes every compressed view; throws if meshoptimizer can't. */
function decodeAll(bytes) {
  const { json, bin } = parseGlb(bytes);
  for (const v of json.bufferViews ?? []) {
    const ext = v.extensions?.KHR_meshopt_compression ?? v.extensions?.EXT_meshopt_compression;
    if (!ext) continue;
    const out = new Uint8Array(ext.count * ext.byteStride);
    const src = bin.subarray(ext.byteOffset ?? 0, (ext.byteOffset ?? 0) + ext.byteLength);
    MeshoptDecoder.decodeGltfBuffer(out, ext.count, ext.byteStride, src, ext.mode, ext.filter ?? "NONE");
  }
}

const dir = mkdtempSync(join(tmpdir(), "polysmelt-sizes-"));
const rows = [];
for (const input of process.argv.slice(2)) {
  const name = basename(input, ".glb");
  const source = geometryBytes(new Uint8Array(readFileSync(input)));
  for (const c of configs) {
    const ours = join(dir, `${name}.ours.glb`);
    const theirs = join(dir, `${name}.theirs.glb`);
    execFileSync(exe, ["lossy", ...bits, ...c.ours, input, ours], { stdio: "pipe" });
    execFileSync(process.execPath, [gltfpack, "-i", input, "-o", theirs, ...bits, "-vpf", "-vtf", "-kn", "-km", "-ke", "-kv", "-ac", "-af", "0", ...c.theirs], { stdio: "pipe" });
    const o = new Uint8Array(readFileSync(ours));
    decodeAll(o);
    rows.push({ name, config: c.name, source, ours: geometryBytes(o), theirs: geometryBytes(new Uint8Array(readFileSync(theirs))) });
  }
}
rmSync(dir, { recursive: true, force: true });

const pad = (s, n) => String(s).padStart(n);
const gltfpackVersion = JSON.parse(readFileSync(join(here, "node_modules", "gltfpack", "package.json"))).version;
console.log(`| Model | Codec | Source | polysmelt | gltfpack ${gltfpackVersion} | polysmelt / gltfpack |`);
console.log("|---|---|--:|--:|--:|--:|");
for (const r of rows) {
  console.log(`| ${r.name} | ${r.config} | ${pad(r.source, 9)} | ${pad(r.ours, 9)} | ${pad(r.theirs, 9)} | ${((r.ours / r.theirs) * 100).toFixed(1)}% |`);
}
console.log("\nKHR level 3 against EXT (strip order both):");
for (const name of [...new Set(rows.map((r) => r.name))]) {
  const ext = rows.find((r) => r.name === name && r.config.startsWith("EXT, strip"));
  const khr = rows.find((r) => r.name === name && r.config.startsWith("KHR"));
  console.log(`  ${name}: polysmelt ${((1 - khr.ours / ext.ours) * 100).toFixed(1)}% smaller, gltfpack ${((1 - khr.theirs / ext.theirs) * 100).toFixed(1)}% smaller`);
}
