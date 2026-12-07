//! Reordering plain index and vertex arrays for the GPU and for compression, ported from
//! meshoptimizer: vertex cache order (`meshopt_optimizeVertexCache` and the strip-friendly
//! `meshopt_optimizeVertexCacheStrip`), overdraw order (`meshopt_optimizeOverdraw`) and vertex fetch
//! order (`meshopt_optimizeVertexFetchRemap`), each giving the same indices meshoptimizer does.
//! [`reorder_mesh`] is the usual sequence, as meshoptimizer's JavaScript `reorderMesh` runs it.
//!
//! Only integer arithmetic, table lookups, float sums in a fixed order and `sqrt` are used, so
//! results are the same bytes on every platform.

/// The cache the scores model.
const CACHE_SIZE: usize = 16;
/// Live triangle counts above this score alike.
const VALENCE_MAX: usize = 8;
/// Bits of [`optimize_overdraw`]'s sort keys.
const SORT_BITS: u32 = 11;

/// Scores by cache position (+1, 0 for not in the cache) and by live triangle count.
struct ScoreTable {
    cache: [f32; 1 + CACHE_SIZE],
    live: [f32; 1 + VALENCE_MAX],
}

/// meshoptimizer's table tuned for the ACMR of current GPUs.
const SCORES_CACHE: ScoreTable = ScoreTable {
    cache: [
        0.0, 0.779, 0.791, 0.789, 0.981, 0.843, 0.726, 0.847, 0.882, 0.867, 0.799, 0.642, 0.613, 0.600, 0.568, 0.372,
        0.234,
    ],
    live: [0.0, 0.995, 0.713, 0.450, 0.404, 0.059, 0.005, 0.147, 0.006],
};

/// meshoptimizer's table tuned for the size of the encoded index buffer.
const SCORES_STRIP: ScoreTable = ScoreTable {
    cache: [
        0.0, 1.000, 1.000, 1.000, 0.453, 0.561, 0.490, 0.459, 0.179, 0.526, 0.000, 0.227, 0.184, 0.490, 0.112, 0.050,
        0.131,
    ],
    live: [0.0, 0.956, 0.786, 0.577, 0.558, 0.618, 0.549, 0.499, 0.489],
};

/// Which triangle order [`reorder_mesh`] and [`optimize_vertex_cache_with`] aim for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum TriangleOrder {
    /// The fewest vertex cache misses: `meshopt_optimizeVertexCache`.
    #[default]
    Cache,
    /// Strip-like runs that the triangle codec and the attribute codec compress smaller, for a
    /// few more cache misses: `meshopt_optimizeVertexCacheStrip`, as meshoptimizer's `reorderMesh`
    /// with `optsize` and gltfpack's `-cc` use.
    Strip,
}

/// Vertex to triangle adjacency: each vertex's triangles at `data[offsets[v]..][..counts[v]]`.
struct Adjacency {
    counts: Vec<u32>,
    offsets: Vec<u32>,
    data: Vec<u32>,
}

fn adjacency(indices: &[u32], vertex_count: usize) -> Adjacency {
    let mut counts = vec![0u32; vertex_count];
    for &i in indices {
        counts[i as usize] += 1;
    }
    let mut offsets = vec![0u32; vertex_count];
    let mut offset = 0u32;
    for (o, &c) in offsets.iter_mut().zip(&counts) {
        *o = offset;
        offset += c;
    }
    let mut fill = offsets.clone();
    let mut data = vec![0u32; indices.len()];
    for (t, tri) in (0u32..).zip(indices.chunks_exact(3)) {
        for &v in tri {
            data[fill[v as usize] as usize] = t;
            fill[v as usize] += 1;
        }
    }
    Adjacency { counts, offsets, data }
}

fn check(indices: &[u32], vertex_count: usize) {
    assert!(indices.len().is_multiple_of(3), "index count isn't whole triangles");
    assert!(
        indices.iter().all(|&i| (i as usize) < vertex_count),
        "an index is out of range of the vertex count"
    );
}

/// Reorders triangles for the post-transform vertex cache, as meshoptimizer's
/// `meshopt_optimizeVertexCache`: the same triangles (each with its corners as given), in a new
/// order.
///
/// # Panics
///
/// When `indices` isn't whole triangles or holds an index of `vertex_count` or more.
#[must_use]
pub fn optimize_vertex_cache(indices: &[u32], vertex_count: usize) -> Vec<u32> {
    optimize_vertex_cache_with(indices, vertex_count, TriangleOrder::Cache)
}

/// [`optimize_vertex_cache`] aiming for `order`; [`TriangleOrder::Strip`] is meshoptimizer's
/// `meshopt_optimizeVertexCacheStrip`.
///
/// # Panics
///
/// When `indices` isn't whole triangles or holds an index of `vertex_count` or more.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "triangle counts fit u32, as meshoptimizer's do"
)]
pub fn optimize_vertex_cache_with(indices: &[u32], vertex_count: usize, order: TriangleOrder) -> Vec<u32> {
    check(indices, vertex_count);
    if indices.is_empty() || vertex_count == 0 {
        return indices.to_vec();
    }
    let table = match order {
        TriangleOrder::Cache => &SCORES_CACHE,
        TriangleOrder::Strip => &SCORES_STRIP,
    };
    let score = |cache_position: Option<usize>, live: u32| {
        table.cache[cache_position.map_or(0, |p| p + 1)] + table.live[(live as usize).min(VALENCE_MAX)]
    };
    let faces = indices.len() / 3;
    let mut adj = adjacency(indices, vertex_count);
    let mut emitted = vec![false; faces];
    let mut vertex_scores: Vec<f32> = adj.counts.iter().map(|&c| score(None, c)).collect();
    let mut triangle_scores: Vec<f32> = indices
        .chunks_exact(3)
        .map(|t| vertex_scores[t[0] as usize] + vertex_scores[t[1] as usize] + vertex_scores[t[2] as usize])
        .collect();
    let mut cache = [0u32; CACHE_SIZE + 4];
    let mut cache_new = [0u32; CACHE_SIZE + 4];
    let mut cache_count = 0;
    let mut current = 0u32;
    let mut input_cursor = 1usize;
    let mut out = Vec::with_capacity(indices.len());
    while current != u32::MAX {
        let t = current as usize;
        let [a, b, c] = [indices[3 * t], indices[3 * t + 1], indices[3 * t + 2]];
        out.extend_from_slice(&[a, b, c]);
        emitted[t] = true;
        triangle_scores[t] = 0.0;
        // The new triangle's vertices first, then the old cache without them.
        let mut cache_write = 3;
        cache_new[..3].copy_from_slice(&[a, b, c]);
        for &v in &cache[..cache_count] {
            cache_new[cache_write] = v;
            cache_write += usize::from(v != a && v != b && v != c);
        }
        std::mem::swap(&mut cache, &mut cache_new);
        cache_count = cache_write.min(CACHE_SIZE);
        // Drop the emitted triangle from its vertices' lists (and so their live counts).
        for v in [a, b, c] {
            let (off, n) = (adj.offsets[v as usize] as usize, adj.counts[v as usize] as usize);
            let list = &mut adj.data[off..off + n];
            if let Some(i) = list.iter().position(|&x| x == current) {
                list[i] = list[n - 1];
                adj.counts[v as usize] -= 1;
            }
        }
        let mut best = u32::MAX;
        let mut best_score = 0.0f32;
        for (i, &v) in cache[..cache_write].iter().enumerate() {
            let live = adj.counts[v as usize];
            if live == 0 {
                continue;
            }
            let s = score((i < CACHE_SIZE).then_some(i), live);
            let diff = s - vertex_scores[v as usize];
            vertex_scores[v as usize] = s;
            let off = adj.offsets[v as usize] as usize;
            for &tri in &adj.data[off..off + live as usize] {
                let ts = triangle_scores[tri as usize] + diff;
                if best_score < ts {
                    best = tri;
                    best_score = ts;
                }
                triangle_scores[tri as usize] = ts;
            }
        }
        current = best;
        if current == u32::MAX {
            // A dead end: the next triangle in input order.
            while input_cursor < faces && emitted[input_cursor] {
                input_cursor += 1;
            }
            if input_cursor < faces {
                current = input_cursor as u32;
            }
        }
    }
    out
}

/// Reorders cache-ordered triangles so that outer surfaces come first, cutting fewer pixels
/// that are drawn over later, as meshoptimizer's `meshopt_optimizeOverdraw`: the list is cut
/// into patches whose cache efficiency stays within `threshold` of their own (1.05 allows 5%
/// worse), which are sorted by how far they face out from the mesh's centroid. `positions` are
/// the vertices' positions; run [`optimize_vertex_cache`] first.
///
/// # Panics
///
/// When `indices` isn't whole triangles or holds an index past `positions`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "meshoptimizer's arithmetic, kept for identical output"
)]
pub fn optimize_overdraw(indices: &[u32], positions: &[[f32; 3]], threshold: f32) -> Vec<u32> {
    check(indices, positions.len());
    if indices.is_empty() || positions.is_empty() {
        return indices.to_vec();
    }
    let faces = indices.len() / 3;
    let cache_size = CACHE_SIZE as u32;
    let mut stamps = vec![0u32; positions.len()];
    let update = |t: usize, stamps: &mut [u32], timestamp: &mut u32| {
        let mut misses = 0;
        for &v in &indices[3 * t..3 * t + 3] {
            if timestamp.wrapping_sub(stamps[v as usize]) > cache_size {
                stamps[v as usize] = *timestamp;
                *timestamp = timestamp.wrapping_add(1);
                misses += 1;
            }
        }
        misses
    };
    // Hard boundaries: a triangle whose three vertices all miss starts a new patch.
    let mut hard = Vec::new();
    let mut timestamp = cache_size + 1;
    for t in 0..faces {
        if update(t, &mut stamps, &mut timestamp) == 3 || t == 0 {
            hard.push(t);
        }
    }
    // Soft boundaries: cut each hard patch where its running ACMR reaches its own times
    // `threshold`, then merge the incomplete tail into the patch before.
    stamps.fill(0);
    let mut timestamp = 0u32;
    let mut clusters = Vec::new();
    for (k, &start) in hard.iter().enumerate() {
        let end = hard.get(k + 1).copied().unwrap_or(faces);
        timestamp = timestamp.wrapping_add(cache_size + 1);
        let misses: u32 = (start..end).map(|t| update(t, &mut stamps, &mut timestamp)).sum();
        let limit = threshold * (misses as f32 / (end - start) as f32);
        clusters.push(start);
        timestamp = timestamp.wrapping_add(cache_size + 1);
        let (mut run_misses, mut run_faces) = (0u32, 0u32);
        for t in start..end {
            run_misses += update(t, &mut stamps, &mut timestamp);
            run_faces += 1;
            if run_misses as f32 / run_faces as f32 <= limit {
                clusters.push(t + 1);
                timestamp = timestamp.wrapping_add(cache_size + 1);
                (run_misses, run_faces) = (0, 0);
            }
        }
        if clusters.last() != Some(&start) {
            clusters.pop();
        }
    }
    // Sort keys: each patch's area-weighted centroid along its normal, from the mesh centroid.
    let mut centroid = [0.0f32; 3];
    for p in positions {
        for k in 0..3 {
            centroid[k] += p[k];
        }
    }
    let n = positions.len() as f32;
    let centroid = centroid.map(|c| c / n);
    let range = |c: usize| clusters[c]..clusters.get(c + 1).copied().unwrap_or(faces);
    let keys: Vec<f32> = (0..clusters.len())
        .map(|c| {
            let (mut area, mut center, mut normal) = (0.0f32, [0.0f32; 3], [0.0f32; 3]);
            for t in range(c) {
                let [p0, p1, p2] = [0, 1, 2].map(|k| positions[indices[3 * t + k] as usize]);
                let p10 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let p20 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let nx = p10[1] * p20[2] - p10[2] * p20[1];
                let ny = p10[2] * p20[0] - p10[0] * p20[2];
                let nz = p10[0] * p20[1] - p10[1] * p20[0];
                let a = (nx * nx + ny * ny + nz * nz).sqrt();
                for k in 0..3 {
                    center[k] += (p0[k] + p1[k] + p2[k]) * (a / 3.0);
                }
                normal[0] += nx;
                normal[1] += ny;
                normal[2] += nz;
                area += a;
            }
            let inv_area = if area == 0.0 { 0.0 } else { 1.0 / area };
            let center = center.map(|c| c * inv_area);
            let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            let inv_len = if len == 0.0 { 0.0 } else { 1.0 / len };
            let normal = normal.map(|c| c * inv_len);
            (center[0] - centroid[0]) * normal[0]
                + (center[1] - centroid[1]) * normal[1]
                + (center[2] - centroid[2]) * normal[2]
        })
        .collect();
    // A counting sort on 11-bit keys, the outermost first.
    let max = keys.iter().fold(1e-3f32, |m, k| m.max(k.abs()));
    let sort_keys: Vec<usize> = keys
        .iter()
        .map(|k| {
            let v = (0.5 - 0.5 * (k / max)).clamp(0.0, 1.0);
            (v * ((1 << SORT_BITS) - 1) as f32 + 0.5) as usize & ((1 << SORT_BITS) - 1)
        })
        .collect();
    let mut histogram = vec![0usize; 1 << SORT_BITS];
    for &k in &sort_keys {
        histogram[k] += 1;
    }
    let mut sum = 0;
    for h in &mut histogram {
        (*h, sum) = (sum, sum + *h);
    }
    let mut order = vec![0usize; clusters.len()];
    for (c, &k) in sort_keys.iter().enumerate() {
        order[histogram[k]] = c;
        histogram[k] += 1;
    }
    order
        .into_iter()
        .flat_map(|c| indices[range(c).start * 3..range(c).end * 3].iter().copied())
        .collect()
}

/// The vertex fetch order for `indices`, as meshoptimizer's `meshopt_optimizeVertexFetchRemap`:
/// `remap[old]` is each vertex's new index, in order of first use, `u32::MAX` for a vertex no
/// index uses; and the number of vertices used. Apply it with [`remap_indices`] and
/// [`remap_vertices`].
///
/// # Panics
///
/// When an index is `vertex_count` or more.
#[must_use]
pub fn optimize_vertex_fetch_remap(indices: &[u32], vertex_count: usize) -> (Vec<u32>, usize) {
    let mut remap = vec![u32::MAX; vertex_count];
    let mut next = 0u32;
    for &i in indices {
        let r = remap
            .get_mut(i as usize)
            .expect("an index is out of range of the vertex count");
        if *r == u32::MAX {
            *r = next;
            next += 1;
        }
    }
    (remap, next as usize)
}

/// `indices` through `remap` (from [`optimize_vertex_fetch_remap`] or [`reorder_mesh`]).
///
/// # Panics
///
/// When an index is past `remap` or maps to `u32::MAX`.
#[must_use]
pub fn remap_indices(indices: &[u32], remap: &[u32]) -> Vec<u32> {
    indices
        .iter()
        .map(|&i| {
            let r = remap[i as usize];
            assert!(r != u32::MAX, "index {i} maps to no vertex");
            r
        })
        .collect()
}

/// Vertex data (elements of `stride` bytes) moved by `remap` into `count` elements: element
/// `old` lands at `remap[old]`, and elements that map to `u32::MAX` are dropped.
///
/// # Panics
///
/// When `data` isn't `remap.len()` elements of `stride`, or `remap` points past `count`.
#[must_use]
pub fn remap_vertices(data: &[u8], stride: usize, remap: &[u32], count: usize) -> Vec<u8> {
    assert_eq!(
        data.len(),
        remap.len() * stride,
        "vertex data isn't one element per remap entry"
    );
    let mut out = vec![0u8; count * stride];
    for (old, &new) in remap.iter().enumerate() {
        if new != u32::MAX {
            let new = new as usize;
            out[new * stride..(new + 1) * stride].copy_from_slice(&data[old * stride..(old + 1) * stride]);
        }
    }
    out
}

/// A mesh reordered by [`reorder_mesh`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reordered {
    /// The triangles (or other primitives) in their new order, pointing at the new vertices.
    pub indices: Vec<u32>,
    /// Each old vertex's new index, `u32::MAX` for one no index used: pass it to
    /// [`remap_vertices`] for every vertex stream, morph targets included.
    pub remap: Vec<u32>,
    /// How many vertices are used, the new vertex count.
    pub vertex_count: usize,
}

/// Reorders a mesh as meshoptimizer's JavaScript `MeshoptEncoder.reorderMesh` does: when
/// `triangles` is set, triangles in vertex cache order ([`optimize_vertex_cache_with`] aiming for
/// `order`; [`TriangleOrder::Strip`] is `reorderMesh`'s `optsize`), then vertices in the order
/// the indices first use them ([`optimize_vertex_fetch_remap`]). Points and lines keep their
/// order and only have their vertices renumbered.
///
/// ```
/// use polysmelt::meshopt::{TriangleOrder, remap_vertices, reorder_mesh};
///
/// let indices = [2, 1, 0, 2, 3, 1];
/// let positions: Vec<u8> = (0..4u32).flat_map(|v| (v as f32).to_le_bytes()).collect();
/// let mesh = reorder_mesh(&indices, 4, true, TriangleOrder::Cache);
/// assert_eq!(mesh.vertex_count, 4);
/// let positions = remap_vertices(&positions, 4, &mesh.remap, mesh.vertex_count);
/// assert_eq!(&positions[..4], &2f32.to_le_bytes()); // vertex 2 was used first
/// ```
///
/// # Panics
///
/// When an index is `vertex_count` or more, or `triangles` is set and `indices` isn't whole
/// triangles.
#[must_use]
pub fn reorder_mesh(indices: &[u32], vertex_count: usize, triangles: bool, order: TriangleOrder) -> Reordered {
    let ordered = if triangles {
        optimize_vertex_cache_with(indices, vertex_count, order)
    } else {
        indices.to_vec()
    };
    let (remap, used) = optimize_vertex_fetch_remap(&ordered, vertex_count);
    Reordered {
        indices: remap_indices(&ordered, &remap),
        remap,
        vertex_count: used,
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, reason = "test grids are small")]
mod tests {
    use super::*;
    use crate::test_rng::Pcg32;

    /// A grid's triangles, shuffled.
    fn shuffled_grid(n: u32, seed: u64) -> (Vec<u32>, Vec<[f32; 3]>) {
        let mut positions = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                positions.push([x as f32, ((x * y) as f32 * 0.1).sin(), y as f32]);
            }
        }
        let mut tris = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let a = y * (n + 1) + x;
                tris.push([a, a + n + 1, a + 1]);
                tris.push([a + 1, a + n + 1, a + n + 2]);
            }
        }
        let mut r = Pcg32::new(seed);
        for i in (1..tris.len()).rev() {
            tris.swap(i, r.below(i as u32 + 1) as usize);
        }
        (tris.concat(), positions)
    }

    fn acmr(indices: &[u32], vertex_count: usize) -> f32 {
        let mut stamps = vec![0u32; vertex_count];
        let mut timestamp = CACHE_SIZE as u32 + 1;
        let mut misses = 0;
        for &v in indices {
            if timestamp - stamps[v as usize] > CACHE_SIZE as u32 {
                stamps[v as usize] = timestamp;
                timestamp += 1;
                misses += 1;
            }
        }
        misses as f32 / (indices.len() / 3) as f32
    }

    fn sorted_triangles(indices: &[u32]) -> Vec<[u32; 3]> {
        let mut t: Vec<[u32; 3]> = indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        t.sort_unstable();
        t
    }

    #[test]
    fn vertex_cache_order_keeps_triangles_and_cuts_misses() {
        let (indices, positions) = shuffled_grid(40, 7);
        for order in [TriangleOrder::Cache, TriangleOrder::Strip] {
            let out = optimize_vertex_cache_with(&indices, positions.len(), order);
            assert_eq!(sorted_triangles(&out), sorted_triangles(&indices));
            let (before, after) = (acmr(&indices, positions.len()), acmr(&out, positions.len()));
            // Strip order gives up some cache efficiency for runs that compress smaller.
            let limit = if order == TriangleOrder::Cache { 0.8 } else { 1.1 };
            assert!(after < limit && after < before / 2.0, "{order:?}: {before} -> {after}");
        }
    }

    #[test]
    fn strip_order_encodes_smaller() {
        let (indices, positions) = shuffled_grid(60, 3);
        let size = |order| {
            let m = reorder_mesh(&indices, positions.len(), true, order);
            crate::meshopt::encode_index_buffer(&m.indices).len()
        };
        assert!(size(TriangleOrder::Strip) < size(TriangleOrder::Cache));
    }

    #[test]
    fn overdraw_order_keeps_triangles_and_cache_efficiency() {
        let (indices, positions) = shuffled_grid(30, 11);
        let cached = optimize_vertex_cache(&indices, positions.len());
        let out = optimize_overdraw(&cached, &positions, 1.05);
        assert_eq!(sorted_triangles(&out), sorted_triangles(&cached));
        assert!(acmr(&out, positions.len()) <= acmr(&cached, positions.len()) * 1.25);
    }

    #[test]
    fn fetch_remap_follows_first_use_and_drops_unused() {
        let (remap, used) = optimize_vertex_fetch_remap(&[3, 1, 3, 0], 5);
        assert_eq!(remap, [2, 1, u32::MAX, 0, u32::MAX]);
        assert_eq!(used, 3);
        assert_eq!(remap_indices(&[3, 1, 3, 0], &remap), [0, 1, 0, 2]);
        let data: Vec<u8> = (0..5).collect();
        assert_eq!(remap_vertices(&data, 1, &remap, used), [3, 1, 0]);
    }

    #[test]
    fn reorder_mesh_renumbers_points_without_moving_them() {
        let m = reorder_mesh(&[4, 2, 4], 5, false, TriangleOrder::Cache);
        assert_eq!(m.indices, [0, 1, 0]);
        assert_eq!(m.vertex_count, 2);
        let empty = reorder_mesh(&[], 0, true, TriangleOrder::Strip);
        assert!(empty.indices.is_empty() && empty.vertex_count == 0);
    }
}
