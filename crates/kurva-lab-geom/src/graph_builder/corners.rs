//! Split-node detection and corner-based `SharedEdge` splitting.

use std::collections::{BTreeMap, BTreeSet};

use kurva_lab_core::{EdgeId, HalfEdge, HalfEdgeId, SharedEdge, VectorGraph, VectorImage};

/// Identifies vertices that must terminate [`SharedEdge`] chains:
/// - Explicit junction / corner / punctured nodes (`node_type == 3`)
/// - Any vertex with undirected adjacency degree != 2
/// - Any vertex visited more than once inside the same region loop
pub(super) fn find_split_nodes(vi: &VectorImage) -> Vec<bool> {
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

fn split_single_edge(
    graph: &mut VectorGraph,
    ei: usize,
) -> Option<(EdgeId, Vec<(HalfEdgeId, HalfEdgeId)>)> {
    let len = graph.edges[ei].nodes.len();
    if len < 3 || graph.edges[ei].is_closed_loop {
        return None;
    }
    let mut breaks = vec![0usize];
    for k in 1..(len - 1) {
        let nid = graph.edges[ei].nodes[k].0 as usize;
        if nid < graph.nodes.len() && graph.nodes[nid].node_type == 3 {
            breaks.push(k);
        }
    }
    if breaks.len() == 1 {
        return None;
    }
    breaks.push(len - 1);

    let orig = graph.edges[ei].clone();
    let mut sub_pairs = Vec::with_capacity(breaks.len() - 1);

    for (seg_idx, win) in breaks.windows(2).enumerate() {
        let (a, b) = (win[0], win[1]);
        let sub_nodes = orig.nodes[a..=b].to_vec();
        let sub_steps = orig.step_lengths[a..=b].to_vec();
        let sub_flags = orig.corner_flags[a..=b].to_vec();
        let start_node = sub_nodes[0];
        let end_node = *sub_nodes.last().expect("split segment has >= 2 nodes");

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
    Some((orig.id, sub_pairs))
}

/// Splits any [`SharedEdge`] containing interior nodes flagged as `node_type == 3`
/// (e.g., after corner puncturing) and updates affected [`kurva_lab_core::FaceLoop`]s
/// in place while keeping `twin` pointers and orientation exact.
pub fn split_graph_at_corners(graph: &mut VectorGraph) -> usize {
    let mut split_map: BTreeMap<EdgeId, Vec<(HalfEdgeId, HalfEdgeId)>> = BTreeMap::new();
    let orig_edge_count = graph.edges.len();

    for ei in 0..orig_edge_count {
        if let Some((eid, subs)) = split_single_edge(graph, ei) {
            split_map.insert(eid, subs);
        }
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
