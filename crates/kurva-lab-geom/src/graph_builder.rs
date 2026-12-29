//! Builder, corner splitter, and projection helpers for [`VectorGraph`].
//!
//! Converts a traced [`VectorImage`] into an explicit planar shared-boundary
//! graph (`SharedEdge` + `HalfEdge` + `FaceLoop`) with exact `twin` pointers
//! and projects fitted per-edge primitives back to [`VectorImage`] without
//! endpoint-coordinate heuristics.

use std::collections::{BTreeMap, BTreeSet};

use kurva_lab_core::{
    CurveReference, EdgeId, EdgePrimitive, FaceLoop, HalfEdge, HalfEdgeId, NodeId, SharedEdge,
    Vec2, VectorGraph, VectorImage,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum CanonicalKey {
    Open(Vec<u32>),
    Closed(Vec<u32>),
}

/// Computes canonical key and whether `chain` runs in the canonical direction (`false`)
/// or reversed (`true`).
fn canonicalize_chain(chain: &[u32], is_closed_loop: bool) -> (CanonicalKey, bool) {
    if is_closed_loop {
        // `chain` has `[v_0, ..., v_{n-1}, v_0]`.
        let body = if chain.len() > 1 && chain.first() == chain.last() {
            &chain[..chain.len() - 1]
        } else {
            chain
        };
        let n = body.len();
        if n == 0 {
            return (CanonicalKey::Closed(Vec::new()), false);
        }
        let min_val = *body.iter().min().unwrap();
        let mut best_fwd: Option<Vec<u32>> = None;
        let mut best_rev: Option<Vec<u32>> = None;

        for (start, &val) in body.iter().enumerate() {
            if val != min_val {
                continue;
            }
            let fwd: Vec<u32> = (0..n).map(|k| body[(start + k) % n]).collect();
            if best_fwd.as_ref().is_none_or(|b| fwd < *b) {
                best_fwd = Some(fwd);
            }
            let rev: Vec<u32> = (0..n).map(|k| body[(start + n - k) % n]).collect();
            if best_rev.as_ref().is_none_or(|b| rev < *b) {
                best_rev = Some(rev);
            }
        }
        let fwd = best_fwd.unwrap();
        let rev = best_rev.unwrap();
        if fwd <= rev {
            (CanonicalKey::Closed(fwd), false)
        } else {
            (CanonicalKey::Closed(rev), true)
        }
    } else {
        let rev: Vec<u32> = chain.iter().copied().rev().collect();
        if chain <= rev.as_slice() {
            (CanonicalKey::Open(chain.to_vec()), false)
        } else {
            (CanonicalKey::Open(rev), true)
        }
    }
}

/// Identifies vertices that must terminate [`SharedEdge`] chains:
/// - Explicit junction / corner / punctured nodes (`node_type == 3`)
/// - Any vertex with undirected adjacency degree != 2
/// - Any vertex visited more than once inside the same region loop
fn find_split_nodes(vi: &VectorImage) -> Vec<bool> {
    let n_nodes = vi.nodes.len();
    let mut is_split = vec![false; n_nodes];
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_nodes];

    for (i, nd) in vi.nodes.iter().enumerate() {
        if nd.node_type == 3 {
            is_split[i] = true;
        }
    }

    for reg in &vi.regions {
        let n = reg.node_indices.len();
        if n < 3 {
            continue;
        }
        let mut seen_in_reg = BTreeSet::new();
        for k in 0..n {
            let u = reg.node_indices[k];
            let v = reg.node_indices[(k + 1) % n];
            if u < n_nodes && v < n_nodes {
                if !seen_in_reg.insert(u) {
                    is_split[u] = true;
                }
                if u != v {
                    adj[u].insert(v);
                    adj[v].insert(u);
                }
            }
        }
    }

    for (i, nbs) in adj.iter().enumerate() {
        if nbs.len() > 2 {
            is_split[i] = true;
        }
    }

    is_split
}

struct ExtractedChain {
    nodes: Vec<u32>,
    step_lengths: Vec<i32>,
    is_closed_loop: bool,
    touches_outside: bool,
}

fn extract_region_chains(
    vi: &VectorImage,
    r: usize,
    is_split: &[bool],
) -> Vec<ExtractedChain> {
    let reg = &vi.regions[r];
    let n = reg.node_indices.len();
    if n < 3 {
        return Vec::new();
    }

    let first_split = (0..n).find(|&k| {
        let nid = reg.node_indices[k];
        nid < is_split.len() && is_split[nid]
    });

    let Some(s0) = first_split else {
        // Closed isolated loop (no junctions).
        let mut nodes = Vec::with_capacity(n + 1);
        let mut steps = Vec::with_capacity(n + 1);
        let mut touches_outside = false;
        for k in 0..n {
            let nid = reg.node_indices[k];
            nodes.push(nid as u32);
            let ce = reg.contour_elements.get(k);
            steps.push(ce.map(|e| e.step_length.max(1)).unwrap_or(1));
            if ce.is_some_and(|e| e.neighbor_region < 0) {
                touches_outside = true;
            }
        }
        nodes.push(reg.node_indices[0] as u32);
        steps.push(
            reg.contour_elements
                .first()
                .map(|e| e.step_length.max(1))
                .unwrap_or(1),
        );
        return vec![ExtractedChain {
            nodes,
            step_lengths: steps,
            is_closed_loop: true,
            touches_outside,
        }];
    };

    let mut chains = Vec::new();
    let mut k = 0usize;
    while k < n {
        let start_idx = (s0 + k) % n;
        let mut nodes = vec![reg.node_indices[start_idx] as u32];
        let mut steps = vec![
            reg.contour_elements
                .get(start_idx)
                .map(|e| e.step_length.max(1))
                .unwrap_or(1),
        ];
        let mut touches_outside = reg
            .contour_elements
            .get(start_idx)
            .is_some_and(|e| e.neighbor_region < 0);

        k += 1;
        while k < n {
            let idx = (s0 + k) % n;
            let nid = reg.node_indices[idx];
            let ce = reg.contour_elements.get(idx);
            nodes.push(nid as u32);
            steps.push(ce.map(|e| e.step_length.max(1)).unwrap_or(1));
            if nid < is_split.len() && is_split[nid] {
                break;
            }
            if ce.is_some_and(|e| e.neighbor_region < 0) {
                touches_outside = true;
            }
            k += 1;
        }
        if k == n {
            let end_idx = s0;
            nodes.push(reg.node_indices[end_idx] as u32);
            steps.push(
                reg.contour_elements
                    .get(end_idx)
                    .map(|e| e.step_length.max(1))
                    .unwrap_or(1),
            );
        }

        chains.push(ExtractedChain {
            nodes,
            step_lengths: steps,
            is_closed_loop: false,
            touches_outside,
        });
    }

    chains
}

#[derive(Debug, Clone, Copy)]
struct BBox {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl BBox {
    fn from_polygon(vi: &VectorImage, node_indices: &[usize]) -> Option<Self> {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut any = false;
        for &nid in node_indices {
            let Some(nd) = vi.nodes.get(nid) else {
                continue;
            };
            if !nd.pos.x.is_finite() || !nd.pos.y.is_finite() {
                continue;
            }
            min_x = min_x.min(nd.pos.x);
            min_y = min_y.min(nd.pos.y);
            max_x = max_x.max(nd.pos.x);
            max_y = max_y.max(nd.pos.y);
            any = true;
        }
        any.then_some(Self {
            min_x,
            min_y,
            max_x,
            max_y,
        })
    }

    #[inline]
    fn contains(self, inner: Self, eps: f64) -> bool {
        self.min_x <= inner.min_x + eps
            && self.min_y <= inner.min_y + eps
            && self.max_x + eps >= inner.max_x
            && self.max_y + eps >= inner.max_y
    }
}

fn polygon_abs_area(vi: &VectorImage, node_indices: &[usize]) -> f64 {
    let m = node_indices.len();
    if m < 3 {
        return 0.0;
    }
    let mut area2 = 0.0_f64;
    for i in 0..m {
        let (Some(na), Some(nb)) = (
            vi.nodes.get(node_indices[i]),
            vi.nodes.get(node_indices[(i + 1) % m]),
        ) else {
            continue;
        };
        if !na.pos.x.is_finite()
            || !na.pos.y.is_finite()
            || !nb.pos.x.is_finite()
            || !nb.pos.y.is_finite()
        {
            continue;
        }
        area2 += na.pos.x * nb.pos.y - nb.pos.x * na.pos.y;
    }
    0.5 * area2.abs()
}

fn scanline_probe_at_y(
    vi: &VectorImage,
    node_indices: &[usize],
    y: f64,
    xs_buf: &mut Vec<f64>,
) -> Option<Vec2<f64>> {
    xs_buf.clear();
    let m = node_indices.len();
    for i in 0..m {
        let (Some(na), Some(nb)) = (
            vi.nodes.get(node_indices[i]),
            vi.nodes.get(node_indices[(i + 1) % m]),
        ) else {
            continue;
        };
        let a = na.pos;
        let b = nb.pos;
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            continue;
        }
        if (a.y <= y && b.y > y) || (b.y <= y && a.y > y) {
            let t = (y - a.y) / (b.y - a.y);
            let ix = a.x + t * (b.x - a.x);
            if ix.is_finite() {
                xs_buf.push(ix);
            }
        }
    }
    if xs_buf.len() < 2 {
        return None;
    }
    xs_buf.sort_by(f64::total_cmp);
    let mut best_span = 0.0_f64;
    let mut best_x = 0.0_f64;
    let mut k = 0;
    while k + 1 < xs_buf.len() {
        let span = xs_buf[k + 1] - xs_buf[k];
        if span > best_span {
            best_span = span;
            best_x = 0.5 * (xs_buf[k] + xs_buf[k + 1]);
        }
        k += 2;
    }
    (best_span > 1e-9).then_some(Vec2::new(best_x, y))
}

/// Finds a point strictly inside `node_indices` using a horizontal scanline midpoint.
///
/// Works reliably for concave (C/U-shaped) and ring-like outer contours where a
/// naive bbox center or vertex centroid can fall outside the polygon.
fn interior_probe_point(
    vi: &VectorImage,
    node_indices: &[usize],
    bbox: BBox,
    xs_buf: &mut Vec<f64>,
) -> Option<Vec2<f64>> {
    if node_indices.len() < 3 {
        return None;
    }
    let y_mid = 0.5 * (bbox.min_y + bbox.max_y);
    if let Some(pt) = scanline_probe_at_y(vi, node_indices, y_mid, xs_buf) {
        return Some(pt);
    }
    let y_alt = bbox.min_y + (bbox.max_y - bbox.min_y) * 0.37;
    if let Some(pt) = scanline_probe_at_y(vi, node_indices, y_alt, xs_buf) {
        return Some(pt);
    }
    node_indices
        .iter()
        .find_map(|&nid| vi.nodes.get(nid).map(|nd| nd.pos))
}

/// Standard even-odd ray casting test (`+X` ray) for `pt` inside closed polygon `node_indices`.
fn point_in_polygon(pt: Vec2<f64>, vi: &VectorImage, node_indices: &[usize]) -> bool {
    let m = node_indices.len();
    if m < 3 || !pt.x.is_finite() || !pt.y.is_finite() {
        return false;
    }
    let mut inside = false;
    for i in 0..m {
        let (Some(na), Some(nb)) = (
            vi.nodes.get(node_indices[i]),
            vi.nodes.get(node_indices[(i + 1) % m]),
        ) else {
            continue;
        };
        let a = na.pos;
        let b = nb.pos;
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            continue;
        }
        let crosses = (a.y > pt.y) != (b.y > pt.y);
        if crosses {
            let x_int = a.x + (pt.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if pt.x < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Recomputes `parent_region`, `children`, and `is_hole` for the `VectorGraph v2` pipeline
/// using bounding-box prefiltering and ray-casting containment sorted by ascending area.
///
/// Handles both single-neighbor holes (`nbs.len() == 1`) and multi-region islands
/// (`nbs.len() >= 2`) without affecting legacy `v1.1` / parity behavior in `boundary_tracer`.
fn compute_geometric_nesting(vi: &VectorImage) -> (Vec<i32>, Vec<Vec<usize>>, Vec<bool>) {
    const BBOX_EPS: f64 = 1e-6;
    let n_reg = vi.regions.len();
    let mut face_parent = vec![-1i32; n_reg];
    let mut face_children = vec![Vec::new(); n_reg];
    let mut is_hole = vec![false; n_reg];

    let mut areas = vec![0.0_f64; n_reg];
    let mut bboxes: Vec<Option<BBox>> = Vec::with_capacity(n_reg);
    let mut touches_border = vec![false; n_reg];
    let mut probes: Vec<Option<Vec2<f64>>> = Vec::with_capacity(n_reg);
    let mut xs_buf = Vec::new();

    for (r, reg) in vi.regions.iter().enumerate() {
        let a = if reg.area.is_finite() && reg.area.abs() > 0.0 {
            reg.area.abs()
        } else {
            polygon_abs_area(vi, &reg.node_indices)
        };
        areas[r] = a;
        let bb = BBox::from_polygon(vi, &reg.node_indices);
        probes.push(bb.and_then(|b| interior_probe_point(vi, &reg.node_indices, b, &mut xs_buf)));
        bboxes.push(bb);
        touches_border[r] = reg.contour_elements.iter().any(|ce| ce.neighbor_region < 0);
    }

    let mut order: Vec<usize> = (0..n_reg).collect();
    order.sort_by(|&a, &b| areas[a].total_cmp(&areas[b]).then_with(|| a.cmp(&b)));

    for (pos, &r) in order.iter().enumerate() {
        if touches_border[r] || vi.regions[r].node_indices.len() < 3 || areas[r] <= 0.0 {
            continue;
        }
        // Fast path for isolated single-neighbor holes (matches legacy check).
        let mut unique_nb: Option<usize> = None;
        let mut multiple_nbs = false;
        for ce in &vi.regions[r].contour_elements {
            let nb = ce.neighbor_region;
            if nb >= 0 && (nb as usize) < n_reg && nb as usize != r {
                let nbu = nb as usize;
                match unique_nb {
                    None => unique_nb = Some(nbu),
                    Some(prev) if prev != nbu => {
                        multiple_nbs = true;
                        break;
                    }
                    _ => {}
                }
            }
        }
        let mut found_parent = None;
        if !multiple_nbs
            && let Some(par) = unique_nb
            && areas[par] > areas[r]
        {
            found_parent = Some(par);
        }

        // General geometric path for multi-region islands (nbs.len() >= 2) or fallback.
        if found_parent.is_none()
            && let (Some(inner_bb), Some(probe)) = (bboxes[r], probes[r])
        {
            for &p in &order[(pos + 1)..] {
                if areas[p] <= areas[r] {
                    continue;
                }
                let Some(outer_bb) = bboxes[p] else {
                    continue;
                };
                if !outer_bb.contains(inner_bb, BBOX_EPS) {
                    continue;
                }
                if point_in_polygon(probe, vi, &vi.regions[p].node_indices) {
                    found_parent = Some(p);
                    break;
                }
            }
        }

        if let Some(par) = found_parent {
            face_parent[r] = par as i32;
            face_children[par].push(r);
            is_hole[r] = true;
        }
    }

    (face_parent, face_children, is_hole)
}

/// Builds an explicit planar shared-boundary [`VectorGraph`] from a traced [`VectorImage`].
pub fn build_vector_graph(vi: &VectorImage, face_pixel_counts: &[usize]) -> VectorGraph {
    let n_reg = vi.regions.len();
    let is_split = find_split_nodes(vi);
    let (face_parent, face_children, face_is_hole) = compute_geometric_nesting(vi);

    let mut graph = VectorGraph {
        width: vi.width,
        height: vi.height,
        nodes: vi.nodes.clone(),
        edges: Vec::new(),
        half_edges: Vec::new(),
        face_loops: (0..n_reg)
            .map(|r| FaceLoop {
                half_edges: Vec::new(),
                is_hole: face_is_hole[r],
            })
            .collect(),
        face_pixel_counts: (0..n_reg)
            .map(|r| {
                face_pixel_counts
                    .get(r)
                    .copied()
                    .unwrap_or_else(|| vi.regions[r].node_indices.len())
            })
            .collect(),
        face_parent,
        face_children,
    };

    let mut edge_map: BTreeMap<CanonicalKey, EdgeId> = BTreeMap::new();

    for r in 0..n_reg {
        let chains = extract_region_chains(vi, r, &is_split);
        for ch in chains {
            if ch.nodes.len() < 2 {
                continue;
            }
            let (key, reversed) = canonicalize_chain(&ch.nodes, ch.is_closed_loop);
            if let Some(&edge_id) = edge_map.get(&key) {
                let edge = &mut graph.edges[edge_id.0 as usize];
                let he_id = if reversed {
                    edge.left_face = r as i32;
                    edge.half_edges[1]
                } else {
                    edge.right_face = r as i32;
                    edge.half_edges[0]
                };
                if ch.touches_outside {
                    edge.is_border = true;
                }
                graph.half_edges[he_id.0 as usize].face = r as i32;
                graph.face_loops[r].half_edges.push(he_id);
            } else {
                let edge_id = EdgeId(graph.edges.len() as u32);
                let h0 = HalfEdgeId(graph.half_edges.len() as u32);
                let h1 = HalfEdgeId(graph.half_edges.len() as u32 + 1);

                let canon_nodes: Vec<NodeId> = if reversed {
                    ch.nodes.iter().rev().map(|&id| NodeId(id)).collect()
                } else {
                    ch.nodes.iter().map(|&id| NodeId(id)).collect()
                };
                let canon_steps: Vec<i32> = if reversed {
                    // When reversing `n[0..k]`, step arriving at `n[i]` in forward order
                    // becomes the step leaving `n[i]` (arriving at `n[i-1]`) in reverse order.
                    let m = ch.step_lengths.len();
                    let mut rev_s = vec![1i32; m];
                    for (i, slot) in rev_s.iter_mut().enumerate().take(m) {
                        let fwd_idx = (m - 1 - i + 1) % m;
                        *slot = ch.step_lengths[fwd_idx].max(1);
                    }
                    rev_s
                } else {
                    ch.step_lengths.iter().map(|&s| s.max(1)).collect()
                };

                let start_node = canon_nodes[0];
                let end_node = *canon_nodes.last().unwrap();
                let (right_face, left_face, assigned_he) = if reversed {
                    (-1, r as i32, h1)
                } else {
                    (r as i32, -1, h0)
                };

                graph.half_edges.push(HalfEdge {
                    edge: edge_id,
                    reversed: false,
                    face: right_face,
                    twin: h1,
                });
                graph.half_edges.push(HalfEdge {
                    edge: edge_id,
                    reversed: true,
                    face: left_face,
                    twin: h0,
                });

                let corner_flags = vec![0u8; canon_nodes.len()];
                graph.edges.push(SharedEdge {
                    id: edge_id,
                    start_node,
                    end_node,
                    nodes: canon_nodes,
                    step_lengths: canon_steps,
                    right_face,
                    left_face,
                    half_edges: [h0, h1],
                    fitted_segments: Vec::new(),
                    is_border: ch.touches_outside,
                    is_closed_loop: ch.is_closed_loop,
                    corner_flags,
                });

                edge_map.insert(key, edge_id);
                graph.face_loops[r].half_edges.push(assigned_he);
            }
        }
    }

    // Any edge missing one side after scanning all regions lies on the outer border.
    for edge in &mut graph.edges {
        if edge.left_face < 0 || edge.right_face < 0 {
            edge.is_border = true;
        }
    }

    graph
}

/// Splits any [`SharedEdge`] containing interior nodes flagged as `node_type == 3`
/// (e.g., after corner puncturing) and updates affected [`FaceLoop`]s in place while
/// keeping `twin` pointers and orientation exact.
pub fn split_graph_at_corners(graph: &mut VectorGraph) -> usize {
    let mut split_map: BTreeMap<EdgeId, Vec<(HalfEdgeId, HalfEdgeId)>> = BTreeMap::new();
    let orig_edge_count = graph.edges.len();

    for ei in 0..orig_edge_count {
        let len = graph.edges[ei].nodes.len();
        if len < 3 || graph.edges[ei].is_closed_loop {
            continue;
        }
        let mut breaks = vec![0usize];
        for k in 1..(len - 1) {
            let nid = graph.edges[ei].nodes[k].0 as usize;
            if nid < graph.nodes.len() && graph.nodes[nid].node_type == 3 {
                breaks.push(k);
            }
        }
        if breaks.len() == 1 {
            continue;
        }
        breaks.push(len - 1);

        let orig = graph.edges[ei].clone();
        let mut sub_pairs = Vec::with_capacity(breaks.len() - 1);

        for (seg_idx, win) in breaks.windows(2).enumerate() {
            let a = win[0];
            let b = win[1];
            let sub_nodes = orig.nodes[a..=b].to_vec();
            let sub_steps = orig.step_lengths[a..=b].to_vec();
            let sub_flags = orig.corner_flags[a..=b].to_vec();
            let start_node = sub_nodes[0];
            let end_node = *sub_nodes.last().unwrap();

            if seg_idx == 0 {
                let e = &mut graph.edges[ei];
                e.end_node = end_node;
                e.nodes = sub_nodes;
                e.step_lengths = sub_steps;
                e.corner_flags = sub_flags;
                sub_pairs.push((e.half_edges[0], e.half_edges[1]));
            } else {
                let new_eid = EdgeId(graph.edges.len() as u32);
                let h0 = HalfEdgeId(graph.half_edges.len() as u32);
                let h1 = HalfEdgeId(graph.half_edges.len() as u32 + 1);
                graph.half_edges.push(HalfEdge {
                    edge: new_eid,
                    reversed: false,
                    face: orig.right_face,
                    twin: h1,
                });
                graph.half_edges.push(HalfEdge {
                    edge: new_eid,
                    reversed: true,
                    face: orig.left_face,
                    twin: h0,
                });
                graph.edges.push(SharedEdge {
                    id: new_eid,
                    start_node,
                    end_node,
                    nodes: sub_nodes,
                    step_lengths: sub_steps,
                    right_face: orig.right_face,
                    left_face: orig.left_face,
                    half_edges: [h0, h1],
                    fitted_segments: Vec::new(),
                    is_border: orig.is_border,
                    is_closed_loop: false,
                    corner_flags: sub_flags,
                });
                sub_pairs.push((h0, h1));
            }
        }
        split_map.insert(orig.id, sub_pairs);
    }

    if split_map.is_empty() {
        return 0;
    }

    let split_count = split_map.len();
    for fl in &mut graph.face_loops {
        let mut new_hes = Vec::with_capacity(fl.half_edges.len() + split_count);
        for &he_id in &fl.half_edges {
            let he = graph.half_edges[he_id.0 as usize];
            if let Some(subs) = split_map.get(&he.edge) {
                if !he.reversed {
                    for &(h_fwd, _) in subs {
                        new_hes.push(h_fwd);
                    }
                } else {
                    for &(_, h_rev) in subs.iter().rev() {
                        new_hes.push(h_rev);
                    }
                }
            } else {
                new_hes.push(he_id);
            }
        }
        fl.half_edges = new_hes;
    }

    split_count
}

/// Fast path for `ExactGmEngine` probes: copies only node positions without
/// recomputing region areas or touching node flags.
#[inline]
pub fn sync_positions_to_vector_image(graph: &VectorGraph, vi: &mut VectorImage) {
    if vi.nodes.len() == graph.nodes.len() {
        for (dst, src) in vi.nodes.iter_mut().zip(graph.nodes.iter()) {
            dst.pos = src.pos;
        }
    }
}

/// Copies smoothed/split node positions and corner flags back from `graph` into `vi`.
/// Resizes `vi.nodes` if adaptive subdivision appended new midpoint nodes.
pub fn sync_nodes_to_vector_image(graph: &VectorGraph, vi: &mut VectorImage) {
    if vi.nodes.len() != graph.nodes.len() {
        vi.nodes
            .resize_with(graph.nodes.len(), kurva_lab_core::Node::new);
    }
    for (dst, src) in vi.nodes.iter_mut().zip(graph.nodes.iter()) {
        dst.pos = src.pos;
        dst.init_pos = src.init_pos;
        dst.node_type = src.node_type;
        dst.flags = src.flags;
    }
    vi.update_all_areas();
}

/// Projects fitted per-edge primitives from `graph` into `vi.bezier_curves` and
/// `vi.regions[r].curve_refs` using exact [`HalfEdge::reversed`] orientation bits.
///
/// Guarantees that adjacent faces sharing an edge emit bit-identical control points
/// in forward or reversed order without any endpoint-coordinate matching heuristic.
pub fn materialize_to_vector_image(graph: &VectorGraph, vi: &mut VectorImage) {
    sync_nodes_to_vector_image(graph, vi);

    // Flatten fitted Bezier curves once per SharedEdge and record slice ranges.
    vi.bezier_curves.clear();
    let mut edge_refs: Vec<Vec<(i32, i32, NodeId, NodeId)>> = Vec::with_capacity(graph.edges.len());

    for edge in &graph.edges {
        let mut refs = Vec::with_capacity(edge.fitted_segments.len());
        if edge.fitted_segments.is_empty() {
            // Fallback: emit polyline segments if edge fitter hasn't run.
            for k in 0..edge.nodes.len().saturating_sub(1) {
                refs.push((0, 0, edge.nodes[k], edge.nodes[k + 1]));
            }
        } else {
            for prim in &edge.fitted_segments {
                match prim {
                    EdgePrimitive::Line {
                        start_node,
                        end_node,
                    } => {
                        refs.push((0, 0, *start_node, *end_node));
                    }
                    EdgePrimitive::Cubic {
                        curve,
                        start_node,
                        end_node,
                    } => {
                        let cidx = vi.bezier_curves.len() as i32;
                        vi.bezier_curves.push(*curve);
                        refs.push((cidx, 1, *start_node, *end_node));
                    }
                }
            }
        }
        edge_refs.push(refs);
    }

    for (r, fl) in graph.face_loops.iter().enumerate() {
        if r >= vi.regions.len() {
            break;
        }
        let mut out_refs = Vec::new();
        for &he_id in &fl.half_edges {
            let he = graph.half_edges[he_id.0 as usize];
            let edge = &graph.edges[he.edge.0 as usize];
            let nb = if he.reversed {
                edge.right_face
            } else {
                edge.left_face
            };
            let prims = &edge_refs[he.edge.0 as usize];
            if !he.reversed {
                for &(idx, ctype, sn, en) in prims {
                    out_refs.push(CurveReference {
                        index: idx,
                        curve_type: ctype,
                        neighbor_region: nb,
                        start_node: sn.0 as i32,
                        end_node: en.0 as i32,
                        start_contour: 0,
                        end_contour: 0,
                    });
                }
            } else {
                for &(idx, ctype, sn, en) in prims.iter().rev() {
                    let rev_ctype = if ctype == 1 { 2 } else { 0 };
                    out_refs.push(CurveReference {
                        index: idx,
                        curve_type: rev_ctype,
                        neighbor_region: nb,
                        start_node: en.0 as i32,
                        end_node: sn.0 as i32,
                        start_contour: 0,
                        end_contour: 0,
                    });
                }
            }
        }
        vi.regions[r].curve_refs = out_refs;
        if let Some(&parent) = graph.face_parent.get(r) {
            vi.regions[r].parent_region = parent;
        }
        if let Some(children) = graph.face_children.get(r) {
            vi.regions[r].children = children.clone();
        }
        vi.regions[r].is_hole = fl.is_hole;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{Color4, ContourElement, Node, Region, Vec2};

    fn make_node(x: f64, y: f64, node_type: i32) -> Node {
        let mut nd = Node::new();
        nd.pos = Vec2::new(x, y);
        nd.init_pos = nd.pos;
        nd.node_type = node_type;
        nd
    }

    fn make_ce(nb: i32) -> ContourElement {
        ContourElement {
            neighbor_region: nb,
            step_length: 1,
            flags: 0,
        }
    }

    #[test]
    fn two_adjacent_squares_share_single_interior_edge() {
        // Nodes:
        // 0(0,0) -- 1(1,0) -- 2(2,0)
        // |          |          |
        // 3(0,1) -- 4(1,1) -- 5(2,1)
        let vi = VectorImage {
            width: 2,
            height: 1,
            nodes: vec![
                make_node(0.0, 0.0, 3),
                make_node(1.0, 0.0, 3),
                make_node(2.0, 0.0, 3),
                make_node(0.0, 1.0, 3),
                make_node(1.0, 1.0, 3),
                make_node(2.0, 1.0, 3),
            ],
            regions: vec![
                Region {
                    id: 0,
                    color: Color4::new(255, 0, 0, 255),
                    node_indices: vec![0, 1, 4, 3],
                    contour_elements: vec![make_ce(-1), make_ce(1), make_ce(-1), make_ce(-1)],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    color: Color4::new(0, 255, 0, 255),
                    node_indices: vec![1, 2, 5, 4],
                    contour_elements: vec![make_ce(-1), make_ce(-1), make_ce(-1), make_ce(0)],
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };

        let graph = build_vector_graph(&vi, &[1, 1]);
        let report = graph.validate_watertight();
        assert!(report.ok, "report failed: {report:?}");
        assert_eq!(report.interior_edges, 1);
        assert_eq!(report.border_edges, 6);
        assert_eq!(report.open_interior_edges, 0);
        assert_eq!(report.mismatched_twins, 0);
        assert_eq!(report.discontinuous_loops, 0);
    }

    #[test]
    fn closed_island_loop_matches_forward_and_reversed() {
        let vi = VectorImage {
            width: 4,
            height: 4,
            nodes: vec![
                make_node(1.0, 1.0, 0),
                make_node(3.0, 1.0, 0),
                make_node(3.0, 3.0, 0),
                make_node(1.0, 3.0, 0),
            ],
            regions: vec![
                Region {
                    id: 0,
                    node_indices: vec![0, 1, 2, 3],
                    contour_elements: vec![make_ce(1), make_ce(1), make_ce(1), make_ce(1)],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    node_indices: vec![2, 1, 0, 3],
                    contour_elements: vec![make_ce(0), make_ce(0), make_ce(0), make_ce(0)],
                    is_hole: true,
                    parent_region: 0,
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };

        let graph = build_vector_graph(&vi, &[12, 4]);
        let report = graph.validate_watertight();
        assert!(report.ok, "report failed: {report:?}");
        assert_eq!(graph.edges.len(), 1);
        assert!(graph.edges[0].is_closed_loop);
        assert_eq!(graph.edges[0].right_face, 0);
        assert_eq!(graph.edges[0].left_face, 1);
    }

    #[test]
    fn split_graph_at_corners_preserves_watertightness() {
        // Two regions sharing a 3-node interior chain [1, 4, 7]
        let mut vi = VectorImage {
            width: 2,
            height: 2,
            nodes: vec![
                make_node(0.0, 0.0, 3), // 0
                make_node(1.0, 0.0, 3), // 1
                make_node(2.0, 0.0, 3), // 2
                make_node(0.0, 2.0, 3), // 3
                make_node(1.0, 1.0, 0), // 4 (interior)
                make_node(2.0, 2.0, 3), // 5
                make_node(1.0, 2.0, 3), // 6
            ],
            regions: vec![
                Region {
                    id: 0,
                    node_indices: vec![0, 1, 4, 6, 3],
                    contour_elements: vec![
                        make_ce(-1),
                        make_ce(1),
                        make_ce(1),
                        make_ce(-1),
                        make_ce(-1),
                    ],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    node_indices: vec![1, 2, 5, 6, 4],
                    contour_elements: vec![
                        make_ce(-1),
                        make_ce(-1),
                        make_ce(-1),
                        make_ce(0),
                        make_ce(0),
                    ],
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };
        let mut graph = build_vector_graph(&vi, &[2, 2]);
        assert_eq!(graph.validate_watertight().interior_edges, 1);

        graph.nodes[4].node_type = 3;
        let splits = split_graph_at_corners(&mut graph);
        assert_eq!(splits, 1);
        let report = graph.validate_watertight();
        assert!(report.ok, "report failed: {report:?}");
        assert_eq!(report.interior_edges, 2);

        materialize_to_vector_image(&graph, &mut vi);
        assert!(!vi.regions[0].curve_refs.is_empty());
        assert!(!vi.regions[1].curve_refs.is_empty());
    }

    #[test]
    fn multi_region_island_nests_under_outer_parent() {
        // Outer border-touching region P (0..20, 0..20) containing two adjacent
        // island regions A (4..10, 4..16) and B (10..16, 4..16).
        // Both A and B have 2 neighbors (the other island and P), so legacy
        // v1.1 (`nbs.len() == 1`) leaves them un-nested.
        let mut vi = VectorImage {
            width: 20,
            height: 20,
            nodes: vec![
                // Outer P: 0..3
                make_node(0.0, 0.0, 3),
                make_node(20.0, 0.0, 3),
                make_node(20.0, 20.0, 3),
                make_node(0.0, 20.0, 3),
                // Island A & B shared corners: 4..9
                make_node(4.0, 4.0, 3),   // 4
                make_node(10.0, 4.0, 3),  // 5
                make_node(16.0, 4.0, 3),  // 6
                make_node(16.0, 16.0, 3), // 7
                make_node(10.0, 16.0, 3), // 8
                make_node(4.0, 16.0, 3),  // 9
            ],
            regions: vec![
                Region {
                    id: 0,
                    area: 400.0,
                    node_indices: vec![0, 1, 2, 3],
                    contour_elements: vec![make_ce(-1); 4],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    area: 72.0,
                    node_indices: vec![4, 5, 8, 9],
                    contour_elements: vec![make_ce(0), make_ce(2), make_ce(0), make_ce(0)],
                    ..Region::default()
                },
                Region {
                    id: 2,
                    area: 72.0,
                    node_indices: vec![5, 6, 7, 8],
                    contour_elements: vec![make_ce(0), make_ce(0), make_ce(0), make_ce(1)],
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };

        let graph = build_vector_graph(&vi, &[256, 72, 72]);
        assert_eq!(graph.face_parent, vec![-1, 0, 0]);
        assert_eq!(graph.face_children[0], vec![1, 2]);
        assert!(!graph.face_loops[0].is_hole);
        assert!(graph.face_loops[1].is_hole);
        assert!(graph.face_loops[2].is_hole);

        materialize_to_vector_image(&graph, &mut vi);
        assert_eq!(vi.regions[0].parent_region, -1);
        assert_eq!(vi.regions[1].parent_region, 0);
        assert_eq!(vi.regions[2].parent_region, 0);
        assert_eq!(vi.regions[0].children, vec![1, 2]);
        assert!(!vi.regions[0].is_hole);
        assert!(vi.regions[1].is_hole);
        assert!(vi.regions[2].is_hole);
    }

    #[test]
    fn deeply_nested_multi_region_islands_pick_smallest_parent() {
        // Outer P (0..40, 0..40) -> [Q1 (4..24, 4..36), Q2 (24..36, 4..36)]
        // -> inside Q1: [R1 (8..14, 10..26), R2 (14..20, 10..26)].
        let vi = VectorImage {
            width: 40,
            height: 40,
            nodes: vec![
                // P: 0..3
                make_node(0.0, 0.0, 3),
                make_node(40.0, 0.0, 3),
                make_node(40.0, 40.0, 3),
                make_node(0.0, 40.0, 3),
                // Q1, Q2: 4..9
                make_node(4.0, 4.0, 3),   // 4
                make_node(24.0, 4.0, 3),  // 5
                make_node(36.0, 4.0, 3),  // 6
                make_node(36.0, 36.0, 3), // 7
                make_node(24.0, 36.0, 3), // 8
                make_node(4.0, 36.0, 3),  // 9
                // R1, R2: 10..15
                make_node(8.0, 10.0, 3),  // 10
                make_node(14.0, 10.0, 3), // 11
                make_node(20.0, 10.0, 3), // 12
                make_node(20.0, 26.0, 3), // 13
                make_node(14.0, 26.0, 3), // 14
                make_node(8.0, 26.0, 3),  // 15
            ],
            regions: vec![
                Region {
                    id: 0,
                    area: 1600.0,
                    node_indices: vec![0, 1, 2, 3],
                    contour_elements: vec![make_ce(-1); 4],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    area: 640.0,
                    node_indices: vec![4, 5, 8, 9],
                    contour_elements: vec![make_ce(0), make_ce(2), make_ce(0), make_ce(0)],
                    ..Region::default()
                },
                Region {
                    id: 2,
                    area: 384.0,
                    node_indices: vec![5, 6, 7, 8],
                    contour_elements: vec![make_ce(0), make_ce(0), make_ce(0), make_ce(1)],
                    ..Region::default()
                },
                Region {
                    id: 3,
                    area: 96.0,
                    node_indices: vec![10, 11, 14, 15],
                    contour_elements: vec![make_ce(1), make_ce(4), make_ce(1), make_ce(1)],
                    ..Region::default()
                },
                Region {
                    id: 4,
                    area: 96.0,
                    node_indices: vec![11, 12, 13, 14],
                    contour_elements: vec![make_ce(1), make_ce(1), make_ce(1), make_ce(3)],
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };

        let graph = build_vector_graph(&vi, &[576, 448, 384, 96, 96]);
        assert_eq!(graph.face_parent, vec![-1, 0, 0, 1, 1]);
        assert_eq!(graph.face_children[0], vec![2, 1]);
        assert_eq!(graph.face_children[1], vec![3, 4]);
        assert!(!graph.face_loops[0].is_hole);
        assert!(graph.face_loops[1].is_hole);
        assert!(graph.face_loops[2].is_hole);
        assert!(graph.face_loops[3].is_hole);
        assert!(graph.face_loops[4].is_hole);
    }

    #[test]
    fn concave_parent_polygon_nests_island_accurately() {
        // C-shaped region C (whose bbox center lies OUTSIDE C, inside the mouth)
        // and an island I located INSIDE the mouth of C.
        // An outer border region P surrounds both.
        // I's parent MUST be P, not C!
        let vi = VectorImage {
            width: 30,
            height: 30,
            nodes: vec![
                // Outer P: 0..3
                make_node(0.0, 0.0, 3),
                make_node(30.0, 0.0, 3),
                make_node(30.0, 30.0, 3),
                make_node(0.0, 30.0, 3),
                // C-shape: 4..11
                make_node(4.0, 4.0, 3),   // 4
                make_node(26.0, 4.0, 3),  // 5
                make_node(26.0, 9.0, 3),  // 6
                make_node(10.0, 9.0, 3),  // 7
                make_node(10.0, 21.0, 3), // 8
                make_node(26.0, 21.0, 3), // 9
                make_node(26.0, 26.0, 3), // 10
                make_node(4.0, 26.0, 3),  // 11
                // Island I inside the mouth of C: 12..15 (x: 15..23, y: 12..18)
                make_node(15.0, 12.0, 3), // 12
                make_node(23.0, 12.0, 3), // 13
                make_node(23.0, 18.0, 3), // 14
                make_node(15.0, 18.0, 3), // 15
            ],
            regions: vec![
                Region {
                    id: 0,
                    area: 900.0,
                    node_indices: vec![0, 1, 2, 3],
                    contour_elements: vec![make_ce(-1); 4],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    area: 292.0,
                    node_indices: vec![4, 5, 6, 7, 8, 9, 10, 11],
                    contour_elements: vec![make_ce(0); 8],
                    ..Region::default()
                },
                Region {
                    id: 2,
                    area: 48.0,
                    node_indices: vec![12, 13, 14, 15],
                    // Simulate multi-neighbor so it exercises the geometric path.
                    contour_elements: vec![make_ce(0), make_ce(1), make_ce(0), make_ce(0)],
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };

        let graph = build_vector_graph(&vi, &[560, 292, 48]);
        assert_eq!(graph.face_parent, vec![-1, 0, 0]);
        assert!(graph.face_loops[1].is_hole);
        assert!(graph.face_loops[2].is_hole);
    }

    #[test]
    fn materialize_resizes_vi_nodes_after_split() {
        let mut vi = VectorImage {
            width: 10,
            height: 10,
            nodes: vec![
                make_node(0.0, 0.0, 3),
                make_node(10.0, 0.0, 3),
                make_node(10.0, 10.0, 3),
                make_node(0.0, 10.0, 3),
            ],
            regions: vec![Region {
                id: 0,
                area: 100.0,
                node_indices: vec![0, 1, 2, 3],
                contour_elements: vec![make_ce(-1); 4],
                ..Region::default()
            }],
            ..VectorImage::default()
        };
        let mut graph = build_vector_graph(&vi, &[100]);
        // Simulate adaptive subdivision appending a midpoint node.
        graph.nodes.push(make_node(5.0, 0.0, 0));
        graph.nodes[1].pos = Vec2::new(9.5, 0.25);

        materialize_to_vector_image(&graph, &mut vi);

        assert_eq!(vi.nodes.len(), graph.nodes.len());
        assert_eq!(vi.nodes[4].pos, Vec2::new(5.0, 0.0));
        assert_eq!(vi.nodes[1].pos, Vec2::new(9.5, 0.25));
    }
}
