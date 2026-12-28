//! Builder, corner splitter, and projection helpers for [`VectorGraph`].
//!
//! Converts a traced [`VectorImage`] into an explicit planar shared-boundary
//! graph (`SharedEdge` + `HalfEdge` + `FaceLoop`) with exact `twin` pointers
//! and projects fitted per-edge primitives back to [`VectorImage`] without
//! endpoint-coordinate heuristics.

use std::collections::{BTreeMap, BTreeSet};

use kurva_lab_core::{
    CurveReference, EdgeId, EdgePrimitive, FaceLoop, HalfEdge, HalfEdgeId, NodeId, SharedEdge,
    VectorGraph, VectorImage,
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

/// Builds an explicit planar shared-boundary [`VectorGraph`] from a traced [`VectorImage`].
pub fn build_vector_graph(vi: &VectorImage, face_pixel_counts: &[usize]) -> VectorGraph {
    let n_reg = vi.regions.len();
    let is_split = find_split_nodes(vi);

    let mut graph = VectorGraph {
        width: vi.width,
        height: vi.height,
        nodes: vi.nodes.clone(),
        edges: Vec::new(),
        half_edges: Vec::new(),
        face_loops: (0..n_reg)
            .map(|r| FaceLoop {
                half_edges: Vec::new(),
                is_hole: vi.regions[r].is_hole,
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
        face_parent: vi.regions.iter().map(|r| r.parent_region).collect(),
        face_children: vi.regions.iter().map(|r| r.children.clone()).collect(),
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

/// Copies smoothed node positions and corner flags back from `graph` into `vi`.
pub fn sync_nodes_to_vector_image(graph: &VectorGraph, vi: &mut VectorImage) {
    if vi.nodes.len() == graph.nodes.len() {
        for (dst, src) in vi.nodes.iter_mut().zip(graph.nodes.iter()) {
            dst.pos = src.pos;
            dst.node_type = src.node_type;
            dst.flags = src.flags;
        }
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
}
