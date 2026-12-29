//! Projection of `VectorGraph` positions and fitted primitives back into `VectorImage`.

use kurva_lab_core::{CurveReference, EdgePrimitive, NodeId, VectorGraph, VectorImage};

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
/// `vi.regions[r].curve_refs` using exact [`kurva_lab_core::HalfEdge::reversed`] bits.
pub fn materialize_to_vector_image(graph: &VectorGraph, vi: &mut VectorImage) {
    sync_nodes_to_vector_image(graph, vi);

    vi.bezier_curves.clear();
    let mut edge_refs: Vec<Vec<(i32, i32, NodeId, NodeId)>> = Vec::with_capacity(graph.edges.len());

    for edge in &graph.edges {
        let mut refs = Vec::with_capacity(edge.fitted_segments.len());
        if edge.fitted_segments.is_empty() {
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
