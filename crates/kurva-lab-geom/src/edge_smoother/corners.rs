//! Corner puncturing using shared `clean_v2` geometric features and graph corner splitting.

use kurva_lab_core::{Vec2, VectorGraph};

use crate::corner_features::{extract_corner_features_v2, is_sharp_corner_v2};
use crate::graph_builder::split_graph_at_corners;

pub(super) fn puncture_corners_graph(graph: &mut VectorGraph) {
    for edge in &mut graph.edges {
        let m = edge.nodes.len();
        if m <= 6 {
            continue;
        }
        let n = if edge.is_closed_loop { m - 1 } else { m };
        let k_start = if edge.is_closed_loop { 0 } else { 3 };
        let k_end = if edge.is_closed_loop {
            n
        } else {
            m.saturating_sub(3)
        };
        if k_start >= k_end {
            continue;
        }
        for k in k_start..k_end {
            let mut wp = [Vec2::new(0.0, 0.0); 7];
            for (ofs, p) in wp.iter_mut().enumerate() {
                let idx = if edge.is_closed_loop {
                    (k + n + ofs - 3) % n
                } else {
                    k + ofs - 3
                };
                *p = graph.nodes[edge.nodes[idx].0 as usize].pos;
            }
            let f = extract_corner_features_v2(&wp);
            if f.is_peak >= 0.5 {
                edge.corner_flags[k] |= 0x08;
            }
            if is_sharp_corner_v2(&f) {
                let nid = edge.nodes[k].0 as usize;
                graph.nodes[nid].node_type = 3;
                edge.corner_flags[k] |= 0x01;
            }
        }
    }
    split_graph_at_corners(graph);
}
