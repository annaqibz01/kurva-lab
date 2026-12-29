//! Builder, corner splitter, and projection helpers for [`VectorGraph`].
//!
//! Converts a traced [`VectorImage`] into an explicit planar shared-boundary
//! graph (`SharedEdge` + `HalfEdge` + `FaceLoop`) with exact `twin` pointers
//! and projects fitted per-edge primitives back to [`VectorImage`] without
//! endpoint-coordinate heuristics.

mod corners;
mod materialize;
mod nesting;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use kurva_lab_core::{
    EdgeId, FaceLoop, HalfEdge, HalfEdgeId, NodeId, SharedEdge, VectorGraph, VectorImage,
};

use corners::find_split_nodes;
pub use corners::split_graph_at_corners;
pub use materialize::{
    materialize_to_vector_image, sync_nodes_to_vector_image, sync_positions_to_vector_image,
};
use nesting::compute_geometric_nesting;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum CanonicalKey {
    Open(Vec<u32>),
    Closed(Vec<u32>),
}

/// Computes canonical key and whether `chain` runs in the canonical direction (`false`)
/// or reversed (`true`).
fn canonicalize_chain(chain: &[u32], is_closed_loop: bool) -> (CanonicalKey, bool) {
    if !is_closed_loop {
        let rev: Vec<u32> = chain.iter().copied().rev().collect();
        return if chain <= rev.as_slice() {
            (CanonicalKey::Open(chain.to_vec()), false)
        } else {
            (CanonicalKey::Open(rev), true)
        };
    }

    let body = if chain.len() > 1 && chain.first() == chain.last() {
        &chain[..chain.len() - 1]
    } else {
        chain
    };
    let n = body.len();
    let Some(&min_val) = body.iter().min() else {
        return (CanonicalKey::Closed(Vec::new()), false);
    };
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
    let (Some(fwd), Some(rev)) = (best_fwd, best_rev) else {
        return (CanonicalKey::Closed(Vec::new()), false);
    };
    if fwd <= rev {
        (CanonicalKey::Closed(fwd), false)
    } else {
        (CanonicalKey::Closed(rev), true)
    }
}

struct ExtractedChain {
    nodes: Vec<u32>,
    step_lengths: Vec<i32>,
    is_closed_loop: bool,
    touches_outside: bool,
}

fn extract_region_chains(vi: &VectorImage, r: usize, is_split: &[bool]) -> Vec<ExtractedChain> {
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
        let mut nodes = Vec::with_capacity(n + 1);
        let mut steps = Vec::with_capacity(n + 1);
        let mut touches_outside = false;
        for k in 0..n {
            nodes.push(reg.node_indices[k] as u32);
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
            nodes.push(reg.node_indices[s0] as u32);
            steps.push(
                reg.contour_elements
                    .get(s0)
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

fn register_chain(
    graph: &mut VectorGraph,
    edge_map: &mut BTreeMap<CanonicalKey, EdgeId>,
    r: usize,
    ch: ExtractedChain,
) {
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
        return;
    }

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
    let end_node = *canon_nodes.last().expect("chain has >= 2 nodes");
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
        for ch in extract_region_chains(vi, r, &is_split) {
            if ch.nodes.len() >= 2 {
                register_chain(&mut graph, &mut edge_map, r, ch);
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
