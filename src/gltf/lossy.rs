//! The lossy steps of [`compress_with`](super::compress_with): collapsing constant animation
//! tracks, welding and reordering meshes for the vertex cache and the codecs, and quantizing
//! streams, on a plain glTF (every view in its binary chunk) before the meshopt codecs run.
//!
//! Every accessor read from a buffer view moves to a tightly packed stream (one per distinct
//! stream: accessors with the same elements and use share one), and streams of one kind (the
//! same target, stride, codec mode, filter and semantic) go back to back in one new view, as
//! gltfpack writes them. Views left holding nothing but the moved accessors' old data are
//! dropped, the new views follow the rest, and every reference to a view (images, sparse
//! accessors, extensions) is renumbered.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use super::{element_size, pad4, require_extension, slice, view_len};
use crate::Result;
use crate::meshopt::{self, ComponentType, Elements, Filter, Mode, Quantization, Semantic, StreamStats, TriangleOrder};
use crate::num::usize_of;

/// How a view the lossy steps wrote is to be encoded.
#[derive(Clone, Copy, Debug)]
pub(super) struct Forced {
    pub mode: Mode,
    pub stride: usize,
    pub filter: Filter,
    /// What it holds and how it was quantized; `bytes_after` is filled in when it's encoded.
    pub stats: StreamStats,
}

/// What the lossy steps do.
pub(super) struct Lossy<'q> {
    pub quantization: Option<&'q Quantization>,
    pub reorder: Option<TriangleOrder>,
    /// `KHR_meshopt_compression`, so the `COLOR` filter is allowed.
    pub khr: bool,
    /// The `COLOR` filter on unquantized normalized colors.
    pub color_filter: bool,
}

/// An accessor's layout.
#[derive(Clone, Copy)]
struct Acc {
    view: Option<usize>,
    offset: usize,
    component: Option<ComponentType>,
    components: usize,
    normalized: bool,
    /// Bytes per element, matrix column padding included.
    size: Option<usize>,
    count: usize,
    sparse: bool,
}

impl Acc {
    fn of(a: &Value) -> Acc {
        let components = match a.get("type").and_then(Value::as_str) {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4" | "MAT2") => 4,
            Some("MAT3") => 9,
            Some("MAT4") => 16,
            _ => 0,
        };
        Acc {
            view: a.get("bufferView").and_then(Value::as_u64).map(usize_of),
            offset: a.get("byteOffset").and_then(Value::as_u64).map_or(0, usize_of),
            component: a
                .get("componentType")
                .and_then(Value::as_u64)
                .and_then(ComponentType::from_code),
            components,
            normalized: a.get("normalized").and_then(Value::as_bool) == Some(true),
            size: element_size(a),
            count: a.get("count").and_then(Value::as_u64).map_or(0, usize_of),
            sparse: a.get("sparse").is_some(),
        }
    }

    /// Whether elements are exactly `components` values (no matrix column padding).
    fn tight(&self) -> bool {
        self.component
            .is_some_and(|c| self.size == Some(c.size() * self.components))
    }
}

/// How an accessor is used, across every reference to it.
#[derive(Clone, Copy, Default)]
struct Use {
    /// What it holds, `None` when references disagree (then it's [`Semantic::Other`]).
    semantic: Option<Semantic>,
    /// References as a vertex attribute (morph targets included).
    vertex: usize,
    /// References as indices.
    index: usize,
    /// Every other reference this module knows of.
    other: usize,
    seen: bool,
}

impl Use {
    fn add(&mut self, semantic: Semantic) {
        self.semantic = match (self.seen, self.semantic) {
            (false, _) => Some(semantic),
            (true, Some(s)) if s == semantic => Some(s),
            _ => None,
        };
        self.seen = true;
    }

    fn semantic(&self) -> Semantic {
        self.semantic.unwrap_or(Semantic::Other)
    }

    fn refs(&self) -> usize {
        self.vertex + self.index + self.other
    }
}

fn attribute_semantic(name: &str, target: bool) -> Semantic {
    match (name, target) {
        ("POSITION", false) => Semantic::Position,
        ("NORMAL", false) => Semantic::Normal,
        ("TANGENT", false) => Semantic::Tangent,
        ("POSITION", true) => Semantic::MorphPosition,
        ("NORMAL", true) => Semantic::MorphNormal,
        ("TANGENT", true) => Semantic::MorphTangent,
        (n, false) if n.starts_with("TEXCOORD_") => Semantic::TexCoord,
        (n, false) if n.starts_with("COLOR_") => Semantic::Color,
        (n, false) if n.starts_with("JOINTS_") => Semantic::Joints,
        (n, false) if n.starts_with("WEIGHTS_") => Semantic::Weights,
        _ => Semantic::Other,
    }
}

fn list<'a>(json: &'a Map<String, Value>, key: &str) -> &'a [Value] {
    json.get(key).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn index_of(v: Option<&Value>) -> Option<usize> {
    v.and_then(Value::as_u64).map(usize_of)
}

/// A primitive's attribute sets: its attributes, then each morph target's.
fn attribute_sets(p: &Value) -> impl Iterator<Item = (bool, &Map<String, Value>)> {
    let targets = p.get("targets").and_then(Value::as_array);
    p.get("attributes")
        .and_then(Value::as_object)
        .map(|a| (false, a))
        .into_iter()
        .chain(
            targets
                .into_iter()
                .flatten()
                .filter_map(Value::as_object)
                .map(|t| (true, t)),
        )
}

fn uses(json: &Map<String, Value>, count: usize) -> Vec<Use> {
    fn at(uses: &mut [Use], a: Option<usize>) -> Option<&mut Use> {
        a.and_then(|a| uses.get_mut(a))
    }
    let mut uses = vec![Use::default(); count];
    for m in list(json, "meshes") {
        for p in m.get("primitives").and_then(Value::as_array).into_iter().flatten() {
            for (target, set) in attribute_sets(p) {
                for (name, a) in set {
                    if let Some(u) = at(&mut uses, index_of(Some(a))) {
                        u.add(attribute_semantic(name, target));
                        u.vertex += 1;
                    }
                }
            }
            if let Some(u) = at(&mut uses, index_of(p.get("indices"))) {
                let triangles = p.get("mode").and_then(Value::as_u64).unwrap_or(4) == 4;
                u.add(if triangles {
                    Semantic::Triangles
                } else {
                    Semantic::Indices
                });
                u.index += 1;
            }
        }
    }
    for anim in list(json, "animations") {
        let samplers = anim
            .get("samplers")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        let mut paths: Vec<Option<Option<&str>>> = vec![None; samplers.len()];
        for c in anim.get("channels").and_then(Value::as_array).into_iter().flatten() {
            let path = c.get("target").and_then(|t| t.get("path")).and_then(Value::as_str);
            if let Some(slot) = index_of(c.get("sampler")).and_then(|s| paths.get_mut(s)) {
                *slot = match *slot {
                    None => Some(path),
                    Some(p) if p == path => Some(p),
                    Some(_) => Some(None),
                };
            }
        }
        for (s, path) in samplers.iter().zip(paths) {
            if let Some(u) = at(&mut uses, index_of(s.get("input"))) {
                u.add(Semantic::Other);
                u.other += 1;
            }
            let linear = !matches!(s.get("interpolation").and_then(Value::as_str), Some("CUBICSPLINE"));
            let semantic = match path.flatten() {
                Some("rotation") if linear => Semantic::Rotation,
                Some("translation") if linear => Semantic::Translation,
                Some("scale") if linear => Semantic::Scale,
                _ => Semantic::Other,
            };
            if let Some(u) = at(&mut uses, index_of(s.get("output"))) {
                u.add(semantic);
                u.other += 1;
            }
        }
    }
    for s in list(json, "skins") {
        if let Some(u) = at(&mut uses, index_of(s.get("inverseBindMatrices"))) {
            u.add(Semantic::Other);
            u.other += 1;
        }
    }
    for n in list(json, "nodes") {
        let inst = n
            .get("extensions")
            .and_then(|e| e.get("EXT_mesh_gpu_instancing"))
            .and_then(|e| e.get("attributes"))
            .and_then(Value::as_object);
        for a in inst.into_iter().flat_map(|a| a.values()) {
            if let Some(u) = at(&mut uses, index_of(Some(a))) {
                u.add(Semantic::Other);
                u.vertex += 1;
            }
        }
    }
    uses
}

/// Counts how many times each view is named by a `"bufferView"` anywhere in `o`.
fn view_refs(o: &Map<String, Value>, refs: &mut [usize]) {
    fn walk(v: &Value, refs: &mut [usize]) {
        match v {
            Value::Object(o) => view_refs(o, refs),
            Value::Array(a) => a.iter().for_each(|v| walk(v, refs)),
            _ => {}
        }
    }
    for (k, v) in o {
        if k == "bufferView"
            && let Some(r) = index_of(Some(v)).and_then(|i| refs.get_mut(i))
        {
            *r += 1;
        }
        walk(v, refs);
    }
}

/// Points every `"bufferView"` in `o` at its view's new index. No reference to a dropped view
/// (`None`) is left by then.
fn renumber_views(o: &mut Map<String, Value>, renumber: &[Option<usize>]) {
    fn walk(v: &mut Value, renumber: &[Option<usize>]) {
        match v {
            Value::Object(o) => renumber_views(o, renumber),
            Value::Array(a) => a.iter_mut().for_each(|v| walk(v, renumber)),
            _ => {}
        }
    }
    for (k, v) in o.iter_mut() {
        if k == "bufferView"
            && let Some(Some(n)) = index_of(Some(v)).and_then(|i| renumber.get(i))
        {
            *v = json!(n);
            continue;
        }
        walk(v, renumber);
    }
}

/// Where each view's bytes are in the binary chunk.
fn view_spans(json: &Map<String, Value>, bin: &[u8]) -> Vec<Option<(usize, usize)>> {
    list(json, "bufferViews")
        .iter()
        .map(|v| {
            let buffer = index_of(v.get("buffer"))?;
            let off = v.get("byteOffset").and_then(Value::as_u64).map_or(0, usize_of);
            let len = view_len(v).ok()?;
            (buffer == 0 && slice(bin, off, len).is_some()).then_some((off, off + len))
        })
        .collect()
}

/// An accessor's elements' place in the binary chunk: the first byte, the stride and the
/// element size, when they all lie inside its view.
fn placement(a: &Acc, views: &[Value], spans: &[Option<(usize, usize)>]) -> Option<(usize, usize, usize)> {
    let v = a.view?;
    let (start, end) = (*spans.get(v)?)?;
    let size = a.size?;
    let stride = views[v]
        .get("byteStride")
        .and_then(Value::as_u64)
        .map_or(size, usize_of);
    let last = a
        .count
        .checked_sub(1)?
        .checked_mul(stride)?
        .checked_add(a.offset)?
        .checked_add(size)?;
    (stride >= size && last <= end - start).then_some((start + a.offset, stride, size))
}

/// Reads elements into a tightly packed copy.
fn gather(bin: &[u8], (at, stride, size): (usize, usize, usize), count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * size);
    for i in 0..count {
        out.extend_from_slice(&bin[at + i * stride..at + i * stride + size]);
    }
    out
}

fn read_indices(data: &[u8], component: ComponentType) -> Vec<u32> {
    match component {
        ComponentType::U8 => data.iter().map(|&i| u32::from(i)).collect(),
        ComponentType::U16 => data
            .chunks_exact(2)
            .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        _ => data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    }
}

/// How far a key is from another, and how far it may be for the track to count as constant
/// when its keys are quantized: gltfpack's measures, 0.1 mm, 0.1 degree (of half angle) and
/// 0.1% of scale.
fn key_delta(semantic: Semantic, a: &[f32], b: &[f32]) -> (f32, f32) {
    let most = |f: &dyn Fn(f32, f32) -> f32| a.iter().zip(b).map(|(&a, &b)| f(a, b)).fold(0.0, f32::max);
    match semantic {
        Semantic::Translation => (most(&|a, b| (a - b).abs()), 1e-4),
        Semantic::Scale => (most(&|a, b| (a / b - 1.0).abs()), 1e-3),
        _ => {
            let dot: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
            (dot.abs().min(1.0).acos(), 0.1f32.to_radians())
        }
    }
}

/// Collapses animation tracks whose keys are all the same to a single key at their first
/// time, as gltfpack does: a track holds its one key at every time, so nothing moves. Keys are
/// the same byte for byte, or when the track's keys are to be quantized, within
/// [`key_delta`]'s tolerance of the first. Cubic splines and sparse or out-of-view accessors
/// keep their keys, and so does one track of each animation whose collapsing would end it early.
#[allow(clippy::float_cmp, reason = "times are compared as stored")]
fn collapse_constant_tracks(json: &mut Map<String, Value>, bin: &[u8], quantization: Option<&Quantization>) {
    let accessors: Vec<Acc> = list(json, "accessors").iter().map(Acc::of).collect();
    let uses = uses(json, accessors.len());
    let views = list(json, "bufferViews").to_vec();
    let spans = view_spans(json, bin);
    let place = |i: usize| {
        accessors
            .get(i)
            .filter(|a| !a.sparse)
            .and_then(|a| placement(a, &views, &spans))
    };
    let time = |i: usize, k: usize| -> Option<f32> {
        let a = accessors[i];
        let (at, stride, _) = place(i)?;
        (a.component == Some(ComponentType::F32) && a.components == 1 && k < a.count)
            .then(|| f32::from_le_bytes(bin[at + k * stride..at + k * stride + 4].try_into().unwrap_or_default()))
    };
    // Per animation, the samplers to collapse: (animation, sampler, input, output, keys per time).
    let mut collapse: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    for (n, anim) in list(json, "animations").iter().enumerate() {
        let samplers = anim
            .get("samplers")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        let mut end = f32::NEG_INFINITY;
        let mut kept_end = f32::NEG_INFINITY;
        let mut found = Vec::new();
        for (s, sampler) in samplers.iter().enumerate() {
            let (Some(input), Some(output)) = (index_of(sampler.get("input")), index_of(sampler.get("output"))) else {
                continue;
            };
            let Some(last) = accessors
                .get(input)
                .and_then(|a| a.count.checked_sub(1))
                .and_then(|k| time(input, k))
            else {
                continue;
            };
            end = end.max(last);
            let cubic = sampler.get("interpolation").and_then(Value::as_str) == Some("CUBICSPLINE");
            let (keys, values) = (accessors[input].count, accessors.get(output).map_or(0, |a| a.count));
            let semantic = uses.get(output).map_or(Semantic::Other, Use::semantic);
            let bits = quantization.map_or(0, |q| match semantic {
                Semantic::Rotation => q.rotation,
                Semantic::Translation => q.translation,
                Semantic::Scale => q.scale,
                _ => 0,
            });
            let floats = (bits > 0 && values == keys && accessors[output].tight())
                .then_some(accessors[output])
                .filter(|a| a.component == Some(ComponentType::F32));
            let constant = !cubic
                && keys > 1
                && values % keys == 0
                && uses.get(output).is_some_and(|u| u.refs() == 1)
                && place(output).is_some_and(|(at, stride, size)| {
                    let per = values / keys;
                    let first = gather(bin, (at, stride, size), per);
                    let f32s = |b: &[u8]| -> Vec<f32> {
                        b.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let first_f = floats.map(|_| f32s(&first));
                    (1..keys).all(|k| {
                        let key = gather(bin, (at + k * per * stride, stride, size), per);
                        key == first
                            || first_f.as_ref().is_some_and(|f| {
                                let (d, tolerance) = key_delta(semantic, f, &f32s(&key));
                                d <= tolerance
                            })
                    })
                });
            if constant {
                found.push((n, s, input, output, values / keys, last));
            } else {
                kept_end = kept_end.max(last);
            }
        }
        // The animation still lasts as long: a track that ends it keeps its keys.
        if kept_end < end
            && let Some(i) = found.iter().position(|f| f.5 == end)
        {
            found.remove(i);
        }
        collapse.extend(found.into_iter().map(|(n, s, i, o, per, _)| (n, s, i, o, per)));
    }
    if collapse.is_empty() {
        return;
    }
    // Inputs only collapsed tracks read shrink in place; the rest get a one-key copy.
    let mut collapsed_refs = vec![0usize; accessors.len()];
    for c in &collapse {
        collapsed_refs[c.2] += 1;
    }
    let mut one_key: HashMap<usize, usize> = HashMap::new();
    let Some(accs) = json.get_mut("accessors").and_then(Value::as_array_mut) else {
        return;
    };
    for &(_, _, input, output, per) in &collapse {
        let t = time(input, 0).unwrap_or_default();
        let single = |a: &mut Value| {
            a["count"] = json!(1);
            a["min"] = json!([t]);
            a["max"] = json!([t]);
        };
        if collapsed_refs[input] == uses[input].refs() {
            single(&mut accs[input]);
        } else {
            one_key.entry(input).or_insert_with(|| {
                let mut copy = accs[input].clone();
                single(&mut copy);
                accs.push(copy);
                accs.len() - 1
            });
        }
        accs[output]["count"] = json!(per);
    }
    if one_key.is_empty() {
        return;
    }
    let Some(anims) = json.get_mut("animations").and_then(Value::as_array_mut) else {
        return;
    };
    for &(n, s, input, _, _) in &collapse {
        if let Some(&copy) = one_key.get(&input) {
            anims[n]["samplers"][s]["input"] = json!(copy);
        }
    }
}

/// Welds and reorders the vertex sets (triangle lists sharing one set of attributes and morph
/// targets) whose data nothing else reads, in place, as gltfpack does: vertices that are the
/// same in every attribute and target, byte for byte, become one (unindexed lists get indices),
/// then each list's triangles go in vertex cache order aiming for `order` and the vertices in
/// the order the set's indices first use them ([`meshopt::reorder_mesh`]). Vertices no index
/// uses go last, so bounds keep. New index data is appended to `bin`, with its views.
#[allow(clippy::cast_possible_truncation, reason = "vertex counts index u32 data")]
fn reorder(json: &mut Map<String, Value>, bin: &mut Vec<u8>, order: TriangleOrder) {
    let accessors: Vec<Acc> = list(json, "accessors").iter().map(Acc::of).collect();
    let uses = uses(json, accessors.len());
    let views = list(json, "bufferViews").to_vec();
    let spans = view_spans(json, bin);
    let places: Vec<_> = accessors.iter().map(|a| placement(a, &views, &spans)).collect();
    // Accessors by view, to find what shares bytes with a set.
    let mut by_view: Vec<Vec<usize>> = vec![Vec::new(); views.len()];
    for (i, a) in accessors.iter().enumerate() {
        if let Some(v) = a.view.filter(|&v| v < views.len()) {
            by_view[v].push(i);
        }
    }
    // Vertex sets in order of first appearance: (key, members as (mesh, primitive)).
    let mut sets: Vec<(String, Vec<(usize, usize)>)> = Vec::new();
    let mut set_of: HashMap<String, usize> = HashMap::new();
    for (m, mesh) in list(json, "meshes").iter().enumerate() {
        for (p, prim) in mesh
            .get("primitives")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            let key = json!([prim.get("attributes"), prim.get("targets")]).to_string();
            let s = *set_of.entry(key.clone()).or_insert_with(|| {
                sets.push((key, Vec::new()));
                sets.len() - 1
            });
            sets[s].1.push((m, p));
        }
    }
    let prim = |json: &Map<String, Value>, (m, p): (usize, usize)| -> Value {
        list(json, "meshes")[m]["primitives"][p].clone()
    };
    // Index lists made for unindexed primitives: (mesh, primitive, indices, vertex count).
    let mut made: Vec<((usize, usize), Vec<u32>, usize)> = Vec::new();
    'sets: for (_, members) in &sets {
        let first = prim(json, members[0]);
        let mut attrs: Vec<usize> = Vec::new();
        for (_, set) in attribute_sets(&first) {
            for a in set.values() {
                let Some(a) = index_of(Some(a)).filter(|&a| a < accessors.len()) else {
                    continue 'sets;
                };
                attrs.push(a);
            }
        }
        attrs.sort_unstable();
        // An accessor named twice in a set would be moved twice.
        if attrs.is_empty() || attrs.windows(2).any(|w| w[0] == w[1]) {
            continue;
        }
        let vertex_count = accessors[attrs[0]].count;
        // Each member's index accessor, `None` for an unindexed list (drawing every vertex).
        let mut indices: Vec<Option<usize>> = Vec::with_capacity(members.len());
        for &member in members {
            let p = prim(json, member);
            let draco = p
                .get("extensions")
                .and_then(|e| e.get("KHR_draco_mesh_compression"))
                .is_some();
            let triangles = p.get("mode").and_then(Value::as_u64).unwrap_or(4) == 4;
            if draco || !triangles {
                continue 'sets;
            }
            let Some(i) = p
                .get("indices")
                .map(|i| index_of(Some(i)).filter(|&i| i < accessors.len()))
            else {
                if vertex_count == 0 || !vertex_count.is_multiple_of(3) {
                    continue 'sets;
                }
                indices.push(None);
                continue;
            };
            let Some(i) = i else {
                continue 'sets;
            };
            let a = &accessors[i];
            let index_type = matches!(
                a.component,
                Some(ComponentType::U8 | ComponentType::U16 | ComponentType::U32)
            );
            if !index_type
                || a.components != 1
                || a.sparse
                || !a.count.is_multiple_of(3)
                || uses[i].refs() != 1
                || places[i].is_none()
            {
                continue 'sets;
            }
            indices.push(Some(i));
        }
        for &a in &attrs {
            let acc = &accessors[a];
            // Each member names each attribute once; any other reader rules the set out.
            if acc.sparse || acc.count != vertex_count || places[a].is_none() || uses[a].refs() != members.len() {
                continue 'sets;
            }
        }
        // Nothing outside the set may share its bytes.
        let mine: Vec<usize> = attrs.iter().copied().chain(indices.iter().flatten().copied()).collect();
        for &a in &mine {
            let (at, stride, size) = places[a].unwrap_or_default();
            let end = at + stride * (accessors[a].count - 1) + size;
            let v = accessors[a].view.unwrap_or_default();
            for (w, others) in by_view.iter().enumerate() {
                let overlaps = match (spans[v], spans[w]) {
                    (Some((s0, e0)), Some((s1, e1))) => s0 < e1 && s1 < e0,
                    _ => false,
                };
                if !overlaps {
                    continue;
                }
                for &o in others {
                    if mine.contains(&o) {
                        continue;
                    }
                    let Some((oat, ostride, osize)) = places[o] else {
                        continue;
                    };
                    let oend = oat + ostride * (accessors[o].count - 1) + osize;
                    if oat < end && at < oend {
                        continue 'sets;
                    }
                }
            }
        }
        let mut lists = Vec::with_capacity(indices.len());
        for &i in &indices {
            let list: Vec<u32> = match i {
                Some(i) => read_indices(
                    &gather(bin, places[i].unwrap_or_default(), accessors[i].count),
                    accessors[i].component.unwrap_or(ComponentType::U32),
                ),
                None => (0..vertex_count as u32).collect(),
            };
            if list.iter().any(|&v| v as usize >= vertex_count) {
                continue 'sets;
            }
            lists.push(list);
        }
        // Weld: each vertex's bytes across the set's attributes, the first of each kind kept.
        let olds: Vec<Vec<u8>> = attrs
            .iter()
            .map(|&a| gather(bin, places[a].unwrap_or_default(), vertex_count))
            .collect();
        let sizes: Vec<usize> = attrs.iter().map(|&a| places[a].unwrap_or_default().2).collect();
        let mut first: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vertex_count);
        let mut kept: Vec<u32> = Vec::new();
        let weld: Vec<u32> = (0..vertex_count)
            .map(|v| {
                let key: Vec<u8> = olds
                    .iter()
                    .zip(&sizes)
                    .flat_map(|(old, &size)| &old[v * size..(v + 1) * size])
                    .copied()
                    .collect();
                *first.entry(key).or_insert_with(|| {
                    kept.push(v as u32);
                    kept.len() as u32 - 1
                })
            })
            .collect();
        let unique = kept.len();
        let lists: Vec<Vec<u32>> = lists
            .iter()
            .map(|l| {
                let welded: Vec<u32> = l.iter().map(|&v| weld[v as usize]).collect();
                meshopt::optimize_vertex_cache_with(&welded, unique, order)
            })
            .collect();
        let (mut remap, used) = meshopt::optimize_vertex_fetch_remap(&lists.concat(), unique);
        let mut next = used as u32;
        for r in &mut remap {
            if *r == u32::MAX {
                *r = next;
                next += 1;
            }
        }
        // An index type too small for the new numbers (two lists sharing vertices, one of
        // bytes) leaves the set as it is. A type's largest value is primitive restart.
        for (i, list) in indices.iter().zip(&lists) {
            if let Some(i) = i {
                let max = list.iter().map(|&v| remap[v as usize]).max().unwrap_or(0);
                if u64::from(max) + 1 >= 1u64 << (8 * places[*i].unwrap_or_default().2) {
                    continue 'sets;
                }
            }
        }
        for ((i, list), &member) in indices.iter().zip(&lists).zip(members) {
            let renumbered: Vec<u32> = list.iter().map(|&v| remap[v as usize]).collect();
            let Some(i) = i else {
                made.push((member, renumbered, unique));
                continue;
            };
            let (at, stride, size) = places[*i].unwrap_or_default();
            for (k, &r) in renumbered.iter().enumerate() {
                let dst = &mut bin[at + k * stride..at + k * stride + size];
                match size {
                    1 => dst[0] = r as u8,
                    2 => dst.copy_from_slice(&(r as u16).to_le_bytes()),
                    _ => dst.copy_from_slice(&r.to_le_bytes()),
                }
            }
        }
        for (&a, (old, &size)) in attrs.iter().zip(olds.iter().zip(&sizes)) {
            let (at, stride, _) = places[a].unwrap_or_default();
            for (u, &v) in kept.iter().enumerate() {
                let to = at + remap[u] as usize * stride;
                bin[to..to + size].copy_from_slice(&old[v as usize * size..(v as usize + 1) * size]);
            }
        }
        // Attribute counts shrink by the welded vertices; index bounds, where given, follow
        // the new numbering.
        let accs = json.get_mut("accessors").and_then(Value::as_array_mut);
        for (n, acc) in accs.into_iter().flatten().enumerate() {
            let Some(acc) = acc.as_object_mut() else {
                continue;
            };
            if attrs.contains(&n) {
                acc.insert("count".into(), json!(unique));
            } else if let Some(k) = indices.iter().position(|&i| i == Some(n))
                && acc.contains_key("min")
            {
                let lo = lists[k].iter().map(|&v| remap[v as usize]).min().unwrap_or(0);
                let hi = lists[k].iter().map(|&v| remap[v as usize]).max().unwrap_or(0);
                acc.insert("min".into(), json!([lo]));
                acc.insert("max".into(), json!([hi]));
            }
        }
    }
    // The unindexed lists' new indices, each in a view of its own at the end.
    for ((m, p), list, vertices) in made {
        pad4(bin);
        let at = bin.len();
        // The type's largest value is primitive restart, which glTF indices may not hold.
        let component = if vertices < 1 << 16 {
            bin.extend(list.iter().flat_map(|&i| (i as u16).to_le_bytes()));
            ComponentType::U16
        } else {
            bin.extend(list.iter().flat_map(|&i| i.to_le_bytes()));
            ComponentType::U32
        };
        let views = json
            .entry("bufferViews")
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .map(|v| {
                v.push(json!({ "buffer": 0, "byteOffset": at, "byteLength": bin.len() - at, "target": 34963 }));
                v.len() - 1
            });
        let accessors = json.get_mut("accessors").and_then(Value::as_array_mut);
        let (Some(view), Some(accessors)) = (views, accessors) else {
            continue;
        };
        accessors.push(json!({
            "bufferView": view,
            "componentType": component.code(),
            "count": list.len(),
            "type": "SCALAR",
        }));
        let index = accessors.len() - 1;
        if let Some(prim) = json
            .get_mut("meshes")
            .and_then(|meshes| meshes.get_mut(m))
            .and_then(|mesh| mesh.get_mut("primitives"))
            .and_then(|prims| prims.get_mut(p))
            .and_then(Value::as_object_mut)
        {
            prim.insert("indices".into(), json!(index));
        }
    }
}

/// What makes two accessors' streams the same: (how it's used: vertex, index or other,
/// semantic, components, component type, normalized, elements).
type Key = (u8, Semantic, usize, Option<ComponentType>, bool, Vec<u8>);

/// What lets streams share a view, one after another, as gltfpack packs them: (target, byte
/// stride, codec, element stride, filter, semantic). The codec is `None` for data stored as it is.
type Group = (Option<u32>, Option<usize>, Option<Mode>, usize, Filter, Semantic);

/// A view the lossy steps write.
struct NewView {
    data: Vec<u8>,
    byte_stride: Option<usize>,
    target: Option<u32>,
    forced: Option<Forced>,
}

/// Runs the lossy steps on a plain glTF whose views all lie in `bin`, rewriting `json`'s
/// accessors and views: the new binary chunk, and for each view, how it's to be encoded
/// (`None`: stored as it is).
pub(super) fn rebuild(
    json: &mut Map<String, Value>,
    bin: &[u8],
    lossy: &Lossy<'_>,
) -> Result<(Vec<u8>, Vec<Option<Forced>>)> {
    collapse_constant_tracks(json, bin, lossy.quantization);
    let mut bin = bin.to_vec();
    if let Some(order) = lossy.reorder {
        reorder(json, &mut bin, order);
    }
    let accessors: Vec<Acc> = list(json, "accessors").iter().map(Acc::of).collect();
    let uses = uses(json, accessors.len());
    let views = list(json, "bufferViews").to_vec();
    let spans = view_spans(json, &bin);
    let mut refs = vec![0usize; views.len()];
    view_refs(json, &mut refs);
    // Accessors that move: read from a view, not sparse, used as one kind of thing (vertex,
    // index or other), with elements that lie inside their view.
    let places: Vec<_> = accessors
        .iter()
        .zip(&uses)
        .map(|(a, u)| {
            let kinds = usize::from(u.vertex > 0) + usize::from(u.index > 0) + usize::from(u.other > 0);
            let index_ok = u.index == 0
                || (a.components == 1
                    && matches!(
                        a.component,
                        Some(ComponentType::U8 | ComponentType::U16 | ComponentType::U32)
                    ));
            if a.sparse || a.count == 0 || kinds > 1 || !index_ok {
                return None;
            }
            placement(a, &views, &spans)
        })
        .collect();
    let mut moved = vec![0usize; views.len()];
    for (a, p) in accessors.iter().zip(&places) {
        if p.is_some()
            && let Some(v) = a.view
        {
            moved[v] += 1;
        }
    }
    // Views only moved accessors read go away.
    let orphan: Vec<bool> = moved.iter().zip(&refs).map(|(&m, &r)| m > 0 && m == r).collect();
    // The new views, each streams of one kind back to back; they follow the old views, so an
    // accessor in group `g` names view `views.len() + g` until the views are renumbered.
    let mut groups: Vec<NewView> = Vec::new();
    let mut group_of: HashMap<Group, usize> = HashMap::new();
    // Accessors with the same elements and use share their bytes, wherever they came from
    // (animations often repeat their keyframe times sampler by sampler): (group, offset).
    let mut dedupe: HashMap<Key, (usize, usize)> = HashMap::new();
    let mut quantized_vectors = false;
    let none = Quantization::NONE;
    let quantization = lossy.quantization.unwrap_or(&none);
    let accs = json.get_mut("accessors").and_then(Value::as_array_mut);
    for (i, acc) in accs.into_iter().flatten().enumerate() {
        let (Some(place), a) = (places[i], accessors[i]) else {
            continue;
        };
        let u = uses[i];
        let semantic = match u.semantic() {
            // Indices of triangle lists and of other primitives at once.
            s if u.index > 0 && !s.is_index() => Semantic::Indices,
            s => s,
        };
        let acc = acc
            .as_object_mut()
            .ok_or_else(|| crate::Error::corrupt("accessor is not an object"))?;
        let source = gather(&bin, place, a.count);
        let kind = if u.vertex > 0 {
            0
        } else if u.index > 0 {
            1
        } else {
            2
        };
        let key = (kind, semantic, a.components, a.component, a.normalized, source.clone());
        let (size, component) = (place.2, a.component);
        // What's stored: (bytes, stride, component, normalized, filter, bits, exp mode).
        let q = if u.index > 0 {
            Some(meshopt::quantize_stream(
                Elements::new(&source, component.unwrap_or(ComponentType::U32), 1),
                semantic,
                &none,
                false,
            ))
        } else if a.tight()
            && (component == Some(ComponentType::F32) || semantic == Semantic::Joints)
            && lossy.quantization.is_some()
            && (u.vertex > 0 || matches!(semantic, Semantic::Rotation | Semantic::Translation | Semantic::Scale))
        {
            let elements = Elements::new(&source, component.unwrap_or(ComponentType::F32), a.components);
            let q = meshopt::quantize_stream(elements.normalized(a.normalized), semantic, quantization, lossy.khr);
            // Only a vertex attribute's view may have a stride other than its element size.
            (u.vertex > 0 || q.stride == q.component.size() * q.components).then_some(q)
        } else {
            None
        };
        let q = q.filter(|q| q.filter != Filter::None || q.bits > 0 || u.index > 0);
        // A vertex view always gives its stride, as one that several accessors read must.
        let new_view = |data: Vec<u8>, stride: usize, _element: usize, forced: Option<Forced>| NewView {
            data,
            byte_stride: (u.vertex > 0).then_some(stride),
            target: if u.index > 0 {
                Some(34963)
            } else if u.vertex > 0 {
                Some(34962)
            } else {
                None
            },
            forced,
        };
        let stats = |count: usize, bytes_quantized: usize, bits: u8, filter: Filter, exp_mode, mode| StreamStats {
            semantic,
            count,
            bytes_before: a.count * size,
            bytes_quantized,
            bytes_after: 0,
            bits,
            filter,
            exp_mode,
            mode,
        };
        let (group, offset) = if let Some(&n) = dedupe.get(&key) {
            n
        } else {
            let view = if let Some(q) = &q {
                let element = q.component.size() * q.components;
                let mode = match semantic {
                    Semantic::Triangles if a.count.is_multiple_of(3) => Mode::Triangles,
                    Semantic::Triangles | Semantic::Indices => Mode::Indices,
                    _ => Mode::Attributes,
                };
                let stats = stats(a.count, q.data.len(), q.bits, q.filter, q.exp_mode, mode);
                let forced = Forced {
                    mode,
                    stride: q.stride,
                    filter: q.filter,
                    stats,
                };
                new_view(q.data.clone(), q.stride, element, Some(forced))
            } else if u.vertex > 0 {
                // Unquantized vertex data, padded to a multiple of 4 for the attribute codec;
                // with `color_filter`, normalized RGBA colors take the `COLOR` filter.
                let stride = size.next_multiple_of(4);
                let colors = lossy.color_filter
                    && lossy.khr
                    && semantic == Semantic::Color
                    && a.normalized
                    && a.components == 4
                    && matches!(component, Some(ComponentType::U8 | ComponentType::U16));
                let (data, filter) = if colors {
                    (super::color_filtered(&source, stride), Filter::Color)
                } else if stride == size {
                    (source.clone(), Filter::None)
                } else {
                    let mut out = Vec::with_capacity(a.count * stride);
                    for e in source.chunks_exact(size) {
                        out.extend_from_slice(e);
                        out.resize(out.len() + stride - size, 0);
                    }
                    (out, Filter::None)
                };
                let bits = match (colors, size) {
                    (false, _) => 0,
                    (true, 4) => 8,
                    (true, _) => 16,
                };
                let stats = stats(a.count, data.len(), bits, filter, None, Mode::Attributes);
                let forced = Forced {
                    mode: Mode::Attributes,
                    stride,
                    filter,
                    stats,
                };
                new_view(data, stride, size, (stride <= 256).then_some(forced))
            } else {
                // Other data, tightly packed; the attribute codec takes it when its elements
                // are a multiple of 4 bytes.
                let forced = (size.is_multiple_of(4) && size <= 256).then(|| Forced {
                    mode: Mode::Attributes,
                    stride: size,
                    filter: Filter::None,
                    stats: stats(a.count, source.len(), 0, Filter::None, None, Mode::Attributes),
                });
                new_view(source.clone(), size, size, forced)
            };
            let (stride, mode, filter) = view
                .forced
                .map_or((size, None, Filter::None), |f| (f.stride, Some(f.mode), f.filter));
            let g = *group_of
                .entry((view.target, view.byte_stride, mode, stride, filter, semantic))
                .or_insert_with(|| {
                    groups.push(NewView {
                        data: Vec::new(),
                        ..view
                    });
                    groups.len() - 1
                });
            let at = &mut groups[g];
            let offset = at.data.len();
            if offset > 0 {
                at.data.extend_from_slice(&view.data);
                if let (Some(f), Some(add)) = (&mut at.forced, view.forced) {
                    f.stats.count += add.stats.count;
                    f.stats.bytes_before += add.stats.bytes_before;
                    f.stats.bytes_quantized += add.stats.bytes_quantized;
                }
            } else {
                *at = view;
            }
            dedupe.insert(key, (g, offset));
            (g, offset)
        };
        acc.insert("bufferView".into(), json!(views.len() + group));
        if offset > 0 {
            acc.insert("byteOffset".into(), json!(offset));
        } else {
            acc.remove("byteOffset");
        }
        let Some(q) = q else {
            continue;
        };
        if q.component != component.unwrap_or(q.component) || q.normalized != a.normalized {
            acc.insert("componentType".into(), json!(q.component.code()));
            if q.normalized {
                acc.insert("normalized".into(), json!(true));
            } else {
                acc.remove("normalized");
            }
            if matches!(semantic, Semantic::Normal | Semantic::Tangent) {
                quantized_vectors = true;
            }
        }
        if q.component == ComponentType::F32 {
            if q.filter != Filter::None
                && (acc.contains_key("min") || matches!(semantic, Semantic::Position | Semantic::MorphPosition))
            {
                let mut decoded = q.data.clone();
                meshopt::apply_filter(q.filter, &mut decoded, q.stride)?;
                let (lo, hi) = meshopt::float_bounds(&decoded, q.components);
                acc.insert(
                    "min".into(),
                    json!(lo.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()),
                );
                acc.insert(
                    "max".into(),
                    json!(hi.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()),
                );
            }
        } else if u.index == 0 {
            // Bounds are optional here, and would be in the new type's terms.
            acc.remove("min");
            acc.remove("max");
        }
    }
    // Write the views: kept ones as they were, then the new ones.
    let mut out = Vec::with_capacity(bin.len());
    let mut forced = Vec::with_capacity(views.len() + groups.len());
    let mut new_views = Vec::with_capacity(views.len() + groups.len());
    let write = |view: NewView, out: &mut Vec<u8>, forced: &mut Vec<Option<Forced>>| {
        pad4(out);
        let mut v = json!({ "buffer": 0, "byteOffset": out.len(), "byteLength": view.data.len() });
        if let Some(s) = view.byte_stride {
            v["byteStride"] = json!(s);
        }
        if let Some(t) = view.target {
            v["target"] = json!(t);
        }
        out.extend_from_slice(&view.data);
        forced.push(view.forced);
        v
    };
    // Each old index's new one, `None` for an orphan.
    let mut renumber: Vec<Option<usize>> = Vec::with_capacity(views.len() + groups.len());
    for (i, old) in views.iter().enumerate() {
        if orphan[i] {
            renumber.push(None);
            continue;
        }
        let mut v = old.clone();
        if let Some((start, end)) = spans[i] {
            pad4(&mut out);
            v["byteOffset"] = json!(out.len());
            out.extend_from_slice(&bin[start..end]);
        }
        forced.push(None);
        renumber.push(Some(new_views.len()));
        new_views.push(v);
    }
    for view in groups {
        let v = write(view, &mut out, &mut forced);
        renumber.push(Some(new_views.len()));
        new_views.push(v);
    }
    if renumber.iter().enumerate().any(|(i, &n)| n != Some(i)) {
        renumber_views(json, &renumber);
    }
    json.insert("bufferViews".into(), Value::Array(new_views));
    if quantized_vectors {
        require_extension(json, "KHR_mesh_quantization");
    }
    Ok((out, forced))
}
