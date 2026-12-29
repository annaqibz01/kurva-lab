//! Corner puncturing feature extraction and graph corner splitting.

use kurva_lab_core::{Vec2, VectorGraph};

use crate::contour_smoother::is_probably_punctured_node;
use crate::graph_builder::split_graph_at_corners;

fn extract_corner_features(wp: &[Vec2<f64>; 7]) -> ([f64; 21], bool) {
    let mut u = [Vec2::new(0.0, 0.0); 6];
    let mut l = [0.0_f64; 6];
    for idx in 0..6 {
        let e = wp[idx + 1].sub(wp[idx]);
        l[idx] = e.norm();
        u[idx] = if l[idx] > 0.0 {
            e.scale(1.0 / l[idx])
        } else {
            e
        };
    }
    let mut a = [0.0_f64; 5];
    for idx in 0..5 {
        a[idx] = 2.0 - 2.0 * u[idx].dot(u[idx + 1]);
    }
    let (s_out, s_in, o_in, o_out) = if a[1] <= a[3] {
        (a[0], a[1], a[3], a[4])
    } else {
        (a[4], a[3], a[1], a[0])
    };

    let mut f = [0.0_f64; 21];
    f[0] = a[0] + a[1] + a[3] + a[4];
    f[1] = a[1] + a[3];
    f[2] = s_out + s_in + o_out;
    f[3] = s_out + s_in;
    f[4] = s_out;
    f[5] = s_in;
    f[6] = a[2];
    f[7] = o_in;
    f[8] = o_out;
    f[9..15].copy_from_slice(&l);
    let max_a = a.into_iter().fold(f64::MIN, f64::max);
    let is_peak = a[2] == max_a;
    f[15] = if is_peak { 1.0 } else { 0.0 };

    let mut flk = [a[0], a[1], a[3], a[4]];
    flk.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    f[16] = flk[0];
    f[17] = flk[1];
    let mean4 = 0.25 * (flk[0] + flk[1] + flk[2] + flk[3]);
    let var4: f64 = flk.iter().map(|v| (v - mean4).powi(2)).sum();
    f[18] = (var4 * 0.25).sqrt();

    let mut tri = [s_out, s_in, o_out];
    tri.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    f[19] = tri[1];
    let mean3 = (tri[0] + tri[1] + tri[2]) / 3.0;
    let var3: f64 = tri.iter().map(|v| (v - mean3).powi(2)).sum();
    f[20] = (var3 / 3.0).sqrt();

    (f, is_peak)
}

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
            let (f, is_peak) = extract_corner_features(&wp);
            if is_peak {
                edge.corner_flags[k] |= 0x08;
            }
            if is_probably_punctured_node(&f) {
                let nid = edge.nodes[k].0 as usize;
                graph.nodes[nid].node_type = 3;
                edge.corner_flags[k] |= 0x01;
            }
        }
    }
    split_graph_at_corners(graph);
}
