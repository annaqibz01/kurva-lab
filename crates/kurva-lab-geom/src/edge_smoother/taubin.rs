//! Corner-preserving Taubin (lambda/mu) non-shrinking fairing.

use kurva_lab_core::{Vec2, VectorGraph};

use crate::geom_util::clamp_radial;

use super::has_area_inversion_fast;

/// Parameters for corner-preserving Taubin (lambda/mu) non-shrinking fairing.
#[derive(Debug, Clone, Copy)]
pub struct TaubinParams {
    /// Number of (lambda, mu) shrink-inflate smoothing iterations.
    pub iterations: usize,
    /// Positive shrink weight.
    pub lambda: f64,
    /// Negative inflate weight (satisfies 1/lambda + 1/mu > 0 for non-shrinking passband).
    pub mu: f64,
    /// Maximum radial displacement from `init_pos` (pixels).
    pub max_disp: f64,
}

impl Default for TaubinParams {
    fn default() -> Self {
        Self {
            iterations: 2,
            lambda: 0.35,
            mu: -0.37,
            max_disp: 0.65,
        }
    }
}

impl TaubinParams {
    /// Scales Taubin fairing iterations and radial clamp gently by canvas resolution
    /// while keeping corners and endpoints strictly pinned.
    pub fn for_canvas(width: usize, height: usize) -> Self {
        let min_dim = width.min(height);
        let (iterations, max_disp) = if min_dim <= 256 {
            (2, 0.65)
        } else if min_dim <= 768 {
            (4, 0.80)
        } else {
            (6, 1.00)
        };
        Self {
            iterations,
            lambda: 0.35,
            mu: -0.37,
            max_disp,
        }
    }
}

#[inline]
fn update_chain_node(
    graph: &mut VectorGraph,
    cur_pos: &[Vec2<f64>],
    tri: (usize, usize, usize),
    weight: f64,
    max_disp: f64,
) {
    let (w, h) = (graph.width as f64, graph.height as f64);
    let (prev_id, nid, next_id) = tri;
    let init = graph.nodes[nid].init_pos;
    if init.x <= 0.0 || init.x >= w || init.y <= 0.0 || init.y >= h {
        return;
    }
    let p0 = cur_pos[prev_id];
    let p1 = cur_pos[nid];
    let p2 = cur_pos[next_id];
    let l0 = p1.sub(p0).norm();
    let l1 = p2.sub(p1).norm();
    let (lap_x, lap_y) = if l0 + l1 > 1e-9 {
        let denom = l0 + l1;
        // Inverse-chord weighted Laplacian: (l1*p0 + l0*p2)/(l0+l1) - p1
        (
            (l1 * p0.x + l0 * p2.x) / denom - p1.x,
            (l1 * p0.y + l0 * p2.y) / denom - p1.y,
        )
    } else {
        (0.5 * (p0.x + p2.x) - p1.x, 0.5 * (p0.y + p2.y) - p1.y)
    };
    let cand = Vec2::new(p1.x + weight * lap_x, p1.y + weight * lap_y);
    let mut clamped = clamp_radial(cand, init, max_disp);
    if (graph.nodes[nid].flags & 0x04) != 0 {
        clamped.x = clamped.x.clamp(0.01, w - 0.01);
        clamped.y = clamped.y.clamp(0.01, h - 0.01);
    }
    graph.nodes[nid].pos = clamped;
}

fn taubin_substep(
    graph: &mut VectorGraph,
    weight: f64,
    max_disp: f64,
    cur_pos: &mut Vec<Vec2<f64>>,
) {
    cur_pos.clear();
    cur_pos.extend(graph.nodes.iter().map(|nd| nd.pos));

    let edge_count = graph.edges.len();
    for ei in 0..edge_count {
        let m = graph.edges[ei].nodes.len();
        if graph.edges[ei].is_closed_loop {
            let n = m - 1;
            if n < 6 {
                continue;
            }
            for k in 0..n {
                if graph.edges[ei]
                    .corner_flags
                    .get(k)
                    .is_some_and(|&f| (f & 1) != 0)
                {
                    continue;
                }
                let kp = if k == 0 { n - 1 } else { k - 1 };
                let kn = (k + 1) % n;
                let tri = (
                    graph.edges[ei].nodes[kp].0 as usize,
                    graph.edges[ei].nodes[k].0 as usize,
                    graph.edges[ei].nodes[kn].0 as usize,
                );
                update_chain_node(graph, cur_pos, tri, weight, max_disp);
            }
        } else {
            if m < 5 {
                continue;
            }
            for k in 1..(m - 1) {
                if graph.edges[ei]
                    .corner_flags
                    .get(k)
                    .is_some_and(|&f| (f & 1) != 0)
                {
                    continue;
                }
                let tri = (
                    graph.edges[ei].nodes[k - 1].0 as usize,
                    graph.edges[ei].nodes[k].0 as usize,
                    graph.edges[ei].nodes[k + 1].0 as usize,
                );
                update_chain_node(graph, cur_pos, tri, weight, max_disp);
            }
        }
    }
}

/// Applies corner-preserving Taubin (lambda/mu) non-shrinking smoothing with
/// fold-over / area-inversion rollback per iteration.
pub fn taubin_smooth_graph(
    graph: &mut VectorGraph,
    init_areas: &[f64],
    area_buf: &mut [f64],
    params: &TaubinParams,
) {
    if params.iterations == 0 || graph.nodes.is_empty() {
        return;
    }
    let mut backup_pos = Vec::with_capacity(graph.nodes.len());
    let mut cur_pos = Vec::with_capacity(graph.nodes.len());
    for _ in 0..params.iterations {
        backup_pos.clear();
        backup_pos.extend(graph.nodes.iter().map(|nd| nd.pos));

        taubin_substep(graph, params.lambda, params.max_disp, &mut cur_pos);
        taubin_substep(graph, params.mu, params.max_disp, &mut cur_pos);

        if has_area_inversion_fast(graph, init_areas, area_buf) {
            for (nd, &pos) in graph.nodes.iter_mut().zip(backup_pos.iter()) {
                nd.pos = pos;
            }
            break;
        }
    }
}
