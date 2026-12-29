//! Deduplicated per-edge CG contour smoother with fold-over / area-inversion guard.
//!
//! Evaluates curvature/angular priors **once per undirected [`SharedEdge`]** instead
//! of scanning both adjacent faces, and protects non-degenerate faces from area
//! inversion during line search.

use kurva_lab_core::{
    Array2, Color4, OptimizerSettings, Palette, PixelMap, SharedEdge, Vec2, VectorGraph,
    VectorImage,
};
use rayon::prelude::*;

use crate::contour_smoother::{
    ContourSmootherParams, dot_gg, is_probably_punctured_node, node_displacement_sq,
};
use crate::exact_gm::ExactGmEngine;
use crate::graph_builder::{
    split_graph_at_corners, sync_nodes_to_vector_image, sync_positions_to_vector_image,
};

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

struct GmCtx<'a> {
    gm: &'a mut ExactGmEngine,
    src: &'a Array2<Color4<u8>>,
    seg_map: &'a PixelMap,
}

/// Non-AA per-edge contour smoother operating directly on [`VectorGraph`].
pub fn smooth_graph(graph: &mut VectorGraph, vi: &mut VectorImage, params: &ContourSmootherParams) {
    for nd in &mut graph.nodes {
        nd.pos = nd.init_pos;
    }
    smooth_graph_inner(graph, vi, params, None);
}

/// AA-capable per-edge contour smoother operating directly on [`VectorGraph`].
pub fn smooth_graph_aa(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    params: &ContourSmootherParams,
    src: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    pal: &Palette,
) {
    // Reuse AA sub-pixel initialization on `vi`, then copy initialized positions to `graph`.
    let mut init_params = params.clone();
    init_params.is_enabled = [0, 0, 0];
    crate::contour_smoother::smooth_contours_aa(
        vi,
        &graph.face_pixel_counts,
        &init_params,
        src,
        seg_map,
        pal,
    );
    for (dst, src_nd) in graph.nodes.iter_mut().zip(vi.nodes.iter()) {
        dst.pos = src_nd.pos;
    }
    let mut gm = ExactGmEngine::new();
    let mut ctx = GmCtx {
        gm: &mut gm,
        src,
        seg_map,
    };
    smooth_graph_inner(graph, vi, params, Some(&mut ctx));
}

fn sync_state_to_graph(graph: &mut VectorGraph, state: &mut [f64]) {
    let w = graph.width as f64;
    let h = graph.height as f64;
    for (i, nd) in graph.nodes.iter_mut().enumerate() {
        nd.pos.x = state[i * 2];
        nd.pos.y = state[i * 2 + 1];
        if nd.init_pos.x <= 0.0 {
            nd.pos.x = 0.0;
        } else if nd.init_pos.x >= w {
            nd.pos.x = w;
        }
        if nd.init_pos.y <= 0.0 {
            nd.pos.y = 0.0;
        } else if nd.init_pos.y >= h {
            nd.pos.y = h;
        }
        if (nd.flags & 0x04) != 0 {
            nd.pos.x = nd.pos.x.clamp(0.01, w - 0.01);
            nd.pos.y = nd.pos.y.clamp(0.01, h - 0.01);
        }
        state[i * 2] = nd.pos.x;
        state[i * 2 + 1] = nd.pos.y;
    }
}

/// Computes signed areas for all faces in a **single pass** over `graph.edges`.
pub(crate) fn compute_all_face_areas_fast(graph: &VectorGraph, out: &mut [f64]) {
    out.fill(0.0);
    for edge in &graph.edges {
        let m = edge.nodes.len();
        if m < 2 {
            continue;
        }
        let mut edge_sum = 0.0_f64;
        for k in 0..(m - 1) {
            let p0 = graph.nodes[edge.nodes[k].0 as usize].pos;
            let p1 = graph.nodes[edge.nodes[k + 1].0 as usize].pos;
            edge_sum += p0.x * p1.y - p1.x * p0.y;
        }
        if edge.right_face >= 0 && (edge.right_face as usize) < out.len() {
            out[edge.right_face as usize] += edge_sum;
        }
        if edge.left_face >= 0 && (edge.left_face as usize) < out.len() {
            out[edge.left_face as usize] -= edge_sum;
        }
    }
    for a in out.iter_mut() {
        *a *= 0.5;
    }
}

/// Returns `true` if any face with `|initial_area| >= 0.5` flipped sign (inverted).
fn has_area_inversion_fast(graph: &VectorGraph, init_areas: &[f64], area_buf: &mut [f64]) -> bool {
    compute_all_face_areas_fast(graph, area_buf);
    for (&a0, &a1) in init_areas.iter().zip(area_buf.iter()) {
        if a0.abs() >= 0.5 && a1 * a0 <= 0.0 {
            return true;
        }
    }
    false
}

#[inline]
fn quad_prior_pot_pts(p0: Vec2<f64>, p1: Vec2<f64>, p2: Vec2<f64>, s0: f64, s1: f64) -> f64 {
    let ax = (p2.x - p1.x) / s1 - (p1.x - p0.x) / s0;
    let ay = (p2.y - p1.y) / s1 - (p1.y - p0.y) / s0;
    ay * ay + ax * ax
}

#[inline]
fn quad_prior_grad_pts(
    p0: Vec2<f64>,
    p1: Vec2<f64>,
    p2: Vec2<f64>,
    s0: f64,
    s1: f64,
) -> ([f64; 2], [f64; 2]) {
    let ax = (p2.x - p1.x) / s1 - (p1.x - p0.x) / s0;
    let ay = (p2.y - p1.y) / s1 - (p1.y - p0.y) / s0;
    let tax = ax + ax;
    let tay = ay + ay;
    ([tax / s0, tay / s0], [tax / s1, tay / s1])
}

#[inline]
fn ang_prior_pot_pts(
    p0: Vec2<f64>,
    p1: Vec2<f64>,
    p2: Vec2<f64>,
    inv_s0: f64,
    inv_s1: f64,
    len_w: f64,
) -> f64 {
    let ux = p1.x - p0.x;
    let uy = p1.y - p0.y;
    let vx = p2.x - p1.x;
    let vy = p2.y - p1.y;
    let l1 = (vy * vy + vx * vx).sqrt();
    let l0 = (uy * uy + ux * ux).sqrt();
    if l0 < 1e-12 || l1 < 1e-12 {
        return 0.0;
    }
    let inv_l0 = 1.0 / l0;
    let inv_l1 = 1.0 / l1;
    let c = (vy * inv_l1) * (uy * inv_l0) + (vx * inv_l1) * (ux * inv_l0);
    let d = ((2.0 - (c + c)) + 0.001).max(0.0).sqrt();
    let rho = l1 * inv_s1 - l0 * inv_s0;
    d + rho * rho * len_w
}

#[inline]
fn ang_prior_grad_pts(
    p0: Vec2<f64>,
    p1: Vec2<f64>,
    p2: Vec2<f64>,
    inv_s0: f64,
    inv_s1: f64,
    len_w: f64,
) -> ([f64; 2], [f64; 2]) {
    let ux = p1.x - p0.x;
    let uy = p1.y - p0.y;
    let vx = p2.x - p1.x;
    let vy = p2.y - p1.y;
    let l0 = (uy * uy + ux * ux).sqrt();
    let l1 = (vy * vy + vx * vx).sqrt();
    if l0 < 1e-12 || l1 < 1e-12 {
        return ([0.0, 0.0], [0.0, 0.0]);
    }
    let inv_l0 = 1.0 / l0;
    let inv_l1 = 1.0 / l1;
    let uhx = ux * inv_l0;
    let uhy = uy * inv_l0;
    let vhx = vx * inv_l1;
    let vhy = vy * inv_l1;
    let c = uhy * vhy + uhx * vhx;
    let inv_d = 1.0 / ((2.0 - (c + c)) + 0.001).max(1e-12).sqrt();
    let neg_c = -c;
    let inv_l0_d = inv_l0 * inv_d;
    let n_inv_l1_d = -inv_l1 * inv_d;
    let gpx = (uhx * neg_c + vhx) * inv_l0_d;
    let gpy = (uhy * neg_c + vhy) * inv_l0_d;
    let gnx = (neg_c * vhx + uhx) * n_inv_l1_d;
    let gny = (neg_c * vhy + uhy) * n_inv_l1_d;
    let rho = l1 * inv_s1 - l0 * inv_s0;
    let t = (rho + rho) * len_w;
    let t0 = t * inv_s0;
    let t1 = t * inv_s1;
    (
        [uhx * t0 + gpx, uhy * t0 + gpy],
        [vhx * t1 + gnx, vhy * t1 + gny],
    )
}

#[inline]
fn add_triplet_scaled(
    grad: &mut [f64],
    i_prev: usize,
    i_curr: usize,
    i_next: usize,
    gp: [f64; 2],
    gn: [f64; 2],
    scale: f64,
) {
    let gpx = gp[0] * scale;
    let gpy = gp[1] * scale;
    let gnx = gn[0] * scale;
    let gny = gn[1] * scale;
    grad[i_prev * 2] += gpx;
    grad[i_prev * 2 + 1] += gpy;
    grad[i_curr * 2] = (grad[i_curr * 2] - gpx) - gnx;
    grad[i_curr * 2 + 1] = (grad[i_curr * 2 + 1] - gpy) - gny;
    grad[i_next * 2] += gnx;
    grad[i_next * 2 + 1] += gny;
}

fn edge_prior_potential(
    edge: &SharedEdge,
    graph: &VectorGraph,
    len_w: f64,
    prior_is_quad: bool,
) -> f64 {
    let m = edge.nodes.len();
    if m < 3 {
        return 0.0;
    }
    // Weight = 2.0 when shared by two faces, 1.0 on image border.
    let face_mult = if !edge.is_border && edge.left_face >= 0 && edge.right_face >= 0 {
        2.0
    } else {
        1.0
    };
    let small_face = (edge.right_face >= 0
        && graph
            .face_pixel_counts
            .get(edge.right_face as usize)
            .is_some_and(|&c| c < 8))
        || (edge.left_face >= 0
            && graph
                .face_pixel_counts
                .get(edge.left_face as usize)
                .is_some_and(|&c| c < 8));

    let mut edge_tot = 0.0_f64;
    if edge.is_closed_loop {
        let n = m - 1;
        if n < 3 {
            return 0.0;
        }
        for k in 0..n {
            if (edge.corner_flags[k] & 1) != 0 && !small_face {
                continue;
            }
            let kp = if k == 0 { n - 1 } else { k - 1 };
            let kn = (k + 1) % n;
            let p0 = graph.nodes[edge.nodes[kp].0 as usize].pos;
            let p1 = graph.nodes[edge.nodes[k].0 as usize].pos;
            let p2 = graph.nodes[edge.nodes[kn].0 as usize].pos;
            let s0 = edge.step_lengths[k].max(1) as f64;
            let s1 = edge.step_lengths[kn].max(1) as f64;
            let e = if small_face || prior_is_quad {
                quad_prior_pot_pts(p0, p1, p2, s0, s1)
            } else {
                ang_prior_pot_pts(p0, p1, p2, 1.0 / s0, 1.0 / s1, len_w)
            };
            edge_tot += e * face_mult;
        }
    } else {
        for k in 1..(m - 1) {
            if (edge.corner_flags[k] & 1) != 0 && !small_face {
                continue;
            }
            let p0 = graph.nodes[edge.nodes[k - 1].0 as usize].pos;
            let p1 = graph.nodes[edge.nodes[k].0 as usize].pos;
            let p2 = graph.nodes[edge.nodes[k + 1].0 as usize].pos;
            let s0 = edge.step_lengths[k].max(1) as f64;
            let s1 = edge.step_lengths[k + 1].max(1) as f64;
            let e = if small_face || prior_is_quad {
                quad_prior_pot_pts(p0, p1, p2, s0, s1)
            } else {
                ang_prior_pot_pts(p0, p1, p2, 1.0 / s0, 1.0 / s1, len_w)
            };
            edge_tot += e * face_mult;
        }
    }
    edge_tot
}

/// Evaluates prior potential once per unique [`SharedEdge`] (2x weight for interior shared edges).
fn find_potential_graph(
    graph: &VectorGraph,
    vi: &mut VectorImage,
    params: &ContourSmootherParams,
    phase: usize,
    gm_ctx: Option<&mut GmCtx<'_>>,
) -> f64 {
    let wp = params.prior_strengths[phase];
    let len_w = params.length_penalty_weights[phase];
    let prior_is_quad = params.prior_types[phase] == 0;
    let mut tot: f64 = if graph.edges.len() >= 256 && graph.nodes.len() >= 16_384 {
        graph
            .edges
            .par_iter()
            .map(|edge| edge_prior_potential(edge, graph, len_w, prior_is_quad))
            .sum()
    } else {
        graph
            .edges
            .iter()
            .map(|edge| edge_prior_potential(edge, graph, len_w, prior_is_quad))
            .sum()
    };
    tot *= wp;

    // Air pressure term for very small faces (< 8 pixels).
    if params.air_pressure_weight != 0.0 {
        for r in 0..graph.face_loops.len() {
            let px_count = graph.face_pixel_counts.get(r).copied().unwrap_or(8);
            if px_count < 8 {
                let da = graph.face_signed_area(r) - px_count as f64;
                tot += da * da * params.air_pressure_weight * wp;
            }
        }
    }

    match params.measurement_types[phase] {
        0 => {
            for nd in &graph.nodes {
                tot += node_displacement_sq(nd.pos.x, nd.pos.y, nd.init_pos.x, nd.init_pos.y);
            }
        }
        1 => {
            if let Some(ctx) = gm_ctx {
                sync_positions_to_vector_image(graph, vi);
                tot += ctx.gm.find_potential_exact(vi, ctx.src, Some(ctx.seg_map));
            }
        }
        2 => {
            for nd in &graph.nodes {
                let r = nd.pos.sub(nd.init_pos).norm();
                if r > 0.7 {
                    let d = r - 0.7;
                    tot += d * d;
                }
            }
        }
        _ => {}
    }
    tot
}

/// Evaluates prior gradient once per unique [`SharedEdge`].
fn find_gradient_graph(
    graph: &VectorGraph,
    vi: &mut VectorImage,
    params: &ContourSmootherParams,
    phase: usize,
    grad: &mut [f64],
    gm_ctx: Option<&mut GmCtx<'_>>,
) {
    grad.fill(0.0);
    let wp = params.prior_strengths[phase];
    let len_w = params.length_penalty_weights[phase];
    let prior_is_quad = params.prior_types[phase] == 0;

    for edge in &graph.edges {
        let m = edge.nodes.len();
        if m < 3 {
            continue;
        }
        let face_mult = if !edge.is_border && edge.left_face >= 0 && edge.right_face >= 0 {
            2.0
        } else {
            1.0
        };
        let small_face = (edge.right_face >= 0
            && graph
                .face_pixel_counts
                .get(edge.right_face as usize)
                .is_some_and(|&c| c < 8))
            || (edge.left_face >= 0
                && graph
                    .face_pixel_counts
                    .get(edge.left_face as usize)
                    .is_some_and(|&c| c < 8));

        if edge.is_closed_loop {
            let n = m - 1;
            if n < 3 {
                continue;
            }
            for k in 0..n {
                if (edge.corner_flags[k] & 1) != 0 && !small_face {
                    continue;
                }
                let kp = if k == 0 { n - 1 } else { k - 1 };
                let kn = (k + 1) % n;
                let i_prev = edge.nodes[kp].0 as usize;
                let i_curr = edge.nodes[k].0 as usize;
                let i_next = edge.nodes[kn].0 as usize;
                let p0 = graph.nodes[i_prev].pos;
                let p1 = graph.nodes[i_curr].pos;
                let p2 = graph.nodes[i_next].pos;
                let s0 = edge.step_lengths[k].max(1) as f64;
                let s1 = edge.step_lengths[kn].max(1) as f64;
                let (gp, gn) = if small_face || prior_is_quad {
                    quad_prior_grad_pts(p0, p1, p2, s0, s1)
                } else {
                    ang_prior_grad_pts(p0, p1, p2, 1.0 / s0, 1.0 / s1, len_w)
                };
                add_triplet_scaled(grad, i_prev, i_curr, i_next, gp, gn, face_mult);
            }
        } else {
            for k in 1..(m - 1) {
                if (edge.corner_flags[k] & 1) != 0 && !small_face {
                    continue;
                }
                let i_prev = edge.nodes[k - 1].0 as usize;
                let i_curr = edge.nodes[k].0 as usize;
                let i_next = edge.nodes[k + 1].0 as usize;
                let p0 = graph.nodes[i_prev].pos;
                let p1 = graph.nodes[i_curr].pos;
                let p2 = graph.nodes[i_next].pos;
                let s0 = edge.step_lengths[k].max(1) as f64;
                let s1 = edge.step_lengths[k + 1].max(1) as f64;
                let (gp, gn) = if small_face || prior_is_quad {
                    quad_prior_grad_pts(p0, p1, p2, s0, s1)
                } else {
                    ang_prior_grad_pts(p0, p1, p2, 1.0 / s0, 1.0 / s1, len_w)
                };
                add_triplet_scaled(grad, i_prev, i_curr, i_next, gp, gn, face_mult);
            }
        }
    }

    for g in grad.iter_mut() {
        *g *= wp;
    }

    if params.air_pressure_weight != 0.0 {
        let air_wp = params.air_pressure_weight * wp;
        for r in 0..graph.face_loops.len() {
            let px_count = graph.face_pixel_counts.get(r).copied().unwrap_or(8);
            if px_count >= 8 {
                continue;
            }
            let alpha = (graph.face_signed_area(r) - px_count as f64) * (air_wp + air_wp);
            for &he_id in &graph.face_loops[r].half_edges {
                let he = graph.half_edges[he_id.0 as usize];
                let edge = &graph.edges[he.edge.0 as usize];
                let m = edge.nodes.len();
                if m < 2 {
                    continue;
                }
                if !he.reversed {
                    for k in 0..(m - 1) {
                        let i = edge.nodes[k].0 as usize;
                        let j = edge.nodes[k + 1].0 as usize;
                        let pi = graph.nodes[i].pos;
                        let pj = graph.nodes[j].pos;
                        grad[i * 2] += pj.y * 0.5 * alpha;
                        grad[i * 2 + 1] += pj.x * -0.5 * alpha;
                        grad[j * 2] += pi.y * -0.5 * alpha;
                        grad[j * 2 + 1] += pi.x * 0.5 * alpha;
                    }
                } else {
                    for k in (1..m).rev() {
                        let i = edge.nodes[k].0 as usize;
                        let j = edge.nodes[k - 1].0 as usize;
                        let pi = graph.nodes[i].pos;
                        let pj = graph.nodes[j].pos;
                        grad[i * 2] += pj.y * 0.5 * alpha;
                        grad[i * 2 + 1] += pj.x * -0.5 * alpha;
                        grad[j * 2] += pi.y * -0.5 * alpha;
                        grad[j * 2 + 1] += pi.x * 0.5 * alpha;
                    }
                }
            }
        }
    }

    match params.measurement_types[phase] {
        0 => {
            for (i, nd) in graph.nodes.iter().enumerate() {
                let mx = nd.pos.x - nd.init_pos.x;
                let my = nd.pos.y - nd.init_pos.y;
                grad[i * 2 + 1] += my + my;
                grad[i * 2] += mx + mx;
            }
        }
        1 => {
            if let Some(ctx) = gm_ctx {
                sync_positions_to_vector_image(graph, vi);
                ctx.gm
                    .find_gradient_exact(vi, ctx.src, Some(ctx.seg_map), grad);
            }
        }
        2 => {
            for (i, nd) in graph.nodes.iter().enumerate() {
                let m = nd.pos.sub(nd.init_pos);
                let r = m.norm();
                if r > 0.7 {
                    let s = 2.0 * (1.0 - 0.7 / r);
                    grad[i * 2] += m.x * s;
                    grad[i * 2 + 1] += m.y * s;
                }
            }
        }
        _ => {}
    }

    let w = graph.width as f64;
    let h = graph.height as f64;
    for (i, nd) in graph.nodes.iter().enumerate() {
        if nd.init_pos.x <= 0.0 || nd.init_pos.x >= w {
            grad[i * 2] = 0.0;
        }
        if nd.init_pos.y <= 0.0 || nd.init_pos.y >= h {
            grad[i * 2 + 1] = 0.0;
        }
    }
}

fn puncture_corners_graph(graph: &mut VectorGraph) {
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
            f[15] = if a[2] == max_a { 1.0 } else { 0.0 };
            if f[15] == 1.0 {
                edge.corner_flags[k] |= 0x08;
            }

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

            if is_probably_punctured_node(&f) {
                let nid = edge.nodes[k].0 as usize;
                graph.nodes[nid].node_type = 3;
                edge.corner_flags[k] |= 0x01;
            }
        }
    }
    split_graph_at_corners(graph);
}

#[inline]
fn clamp_node_disp(pos: Vec2<f64>, init: Vec2<f64>, max_disp: f64) -> Vec2<f64> {
    let dx = pos.x - init.x;
    let dy = pos.y - init.y;
    let d2 = dx * dx + dy * dy;
    let md2 = max_disp * max_disp;
    if d2 > md2 && d2 > 1e-18 {
        let s = max_disp / d2.sqrt();
        Vec2::new(init.x + dx * s, init.y + dy * s)
    } else {
        pos
    }
}

fn taubin_substep(
    graph: &mut VectorGraph,
    weight: f64,
    max_disp: f64,
    cur_pos: &mut Vec<Vec2<f64>>,
) {
    let w = graph.width as f64;
    let h = graph.height as f64;
    cur_pos.clear();
    cur_pos.extend(graph.nodes.iter().map(|nd| nd.pos));

    for edge in &graph.edges {
        let m = edge.nodes.len();
        if edge.is_closed_loop {
            let n = m - 1;
            if n < 6 {
                continue;
            }
            for k in 0..n {
                if edge.corner_flags.get(k).is_some_and(|&f| (f & 1) != 0) {
                    continue;
                }
                let nid = edge.nodes[k].0 as usize;
                let init = graph.nodes[nid].init_pos;
                if init.x <= 0.0 || init.x >= w || init.y <= 0.0 || init.y >= h {
                    continue;
                }
                let kp = if k == 0 { n - 1 } else { k - 1 };
                let kn = (k + 1) % n;
                let p0 = cur_pos[edge.nodes[kp].0 as usize];
                let p1 = cur_pos[nid];
                let p2 = cur_pos[edge.nodes[kn].0 as usize];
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
                let mut clamped = clamp_node_disp(cand, init, max_disp);
                if (graph.nodes[nid].flags & 0x04) != 0 {
                    clamped.x = clamped.x.clamp(0.01, w - 0.01);
                    clamped.y = clamped.y.clamp(0.01, h - 0.01);
                }
                graph.nodes[nid].pos = clamped;
            }
        } else {
            if m < 5 {
                continue;
            }
            for k in 1..(m - 1) {
                if edge.corner_flags.get(k).is_some_and(|&f| (f & 1) != 0) {
                    continue;
                }
                let nid = edge.nodes[k].0 as usize;
                let init = graph.nodes[nid].init_pos;
                if init.x <= 0.0 || init.x >= w || init.y <= 0.0 || init.y >= h {
                    continue;
                }
                let p0 = cur_pos[edge.nodes[k - 1].0 as usize];
                let p1 = cur_pos[nid];
                let p2 = cur_pos[edge.nodes[k + 1].0 as usize];
                let l0 = p1.sub(p0).norm();
                let l1 = p2.sub(p1).norm();
                let (lap_x, lap_y) = if l0 + l1 > 1e-9 {
                    let denom = l0 + l1;
                    (
                        (l1 * p0.x + l0 * p2.x) / denom - p1.x,
                        (l1 * p0.y + l0 * p2.y) / denom - p1.y,
                    )
                } else {
                    (0.5 * (p0.x + p2.x) - p1.x, 0.5 * (p0.y + p2.y) - p1.y)
                };
                let cand = Vec2::new(p1.x + weight * lap_x, p1.y + weight * lap_y);
                let mut clamped = clamp_node_disp(cand, init, max_disp);
                if (graph.nodes[nid].flags & 0x04) != 0 {
                    clamped.x = clamped.x.clamp(0.01, w - 0.01);
                    clamped.y = clamped.y.clamp(0.01, h - 0.01);
                }
                graph.nodes[nid].pos = clamped;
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

fn smooth_graph_inner(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    params: &ContourSmootherParams,
    mut gm_ctx: Option<&mut GmCtx<'_>>,
) {
    let n_nodes = graph.nodes.len();
    if n_nodes < 1 {
        return;
    }
    let n_faces = graph.face_loops.len();
    let mut init_areas = vec![0.0_f64; n_faces];
    compute_all_face_areas_fast(graph, &mut init_areas);
    let mut area_buf = vec![0.0_f64; n_faces];

    let mut state = vec![0.0_f64; n_nodes * 2];
    let mut grad = vec![0.0_f64; n_nodes * 2];
    let mut dir = vec![0.0_f64; n_nodes * 2];
    let mut backup = vec![0.0_f64; n_nodes * 2];

    for (i, nd) in graph.nodes.iter_mut().enumerate() {
        nd.state_offset = (i * 2) as i32;
        state[i * 2] = nd.pos.x;
        state[i * 2 + 1] = nd.pos.y;
    }

    for phase in 0..3 {
        if params.is_enabled[phase] == 0 {
            continue;
        }
        run_cg_phase_graph(
            graph,
            vi,
            &init_areas,
            &mut area_buf,
            params,
            phase,
            &mut state,
            &mut grad,
            &mut dir,
            &mut backup,
            gm_ctx.as_deref_mut(),
        );
        if params.do_puncture_corners[phase] != 0 {
            puncture_corners_graph(graph);
        }
    }

    taubin_smooth_graph(graph, &init_areas, &mut area_buf, &TaubinParams::default());

    sync_nodes_to_vector_image(graph, vi);
}

#[allow(clippy::too_many_arguments)]
fn run_cg_phase_graph(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    init_areas: &[f64],
    area_buf: &mut [f64],
    params: &ContourSmootherParams,
    phase: usize,
    state: &mut [f64],
    grad: &mut [f64],
    dir: &mut [f64],
    backup: &mut [f64],
    mut gm_ctx: Option<&mut GmCtx<'_>>,
) {
    let opt = &params.phases[phase];
    let n = state.len();
    if n < 2 {
        return;
    }
    let mut eps = opt.cg_max_eps;
    let mut knock_out = 0i32;

    let mut cur_pot = find_potential_graph(graph, vi, params, phase, gm_ctx.as_deref_mut());
    find_gradient_graph(graph, vi, params, phase, grad, gm_ctx.as_deref_mut());
    let mut g_old_sq = 0.0_f64;
    for i in 0..n {
        dir[i] = -grad[i];
        g_old_sq += grad[i] * grad[i];
    }
    let mut track_pot = cur_pot;
    let mut cg_iter = 0i32;
    let mut blind_avg_step = 0.0_f64;

    for iter in 0..opt.cg_max_iter.max(0) {
        let best_pot = track_pot;
        match opt.cg_line_search_type {
            5 => {
                cur_pot = blind_seeing_line_search_graph(
                    graph,
                    vi,
                    init_areas,
                    area_buf,
                    params,
                    phase,
                    opt,
                    state,
                    dir,
                    backup,
                    cur_pot,
                    &mut eps,
                    iter,
                    &mut cg_iter,
                    &mut blind_avg_step,
                    gm_ctx.as_deref_mut(),
                );
            }
            3 | 4 => {}
            _ => {
                let (_, pot) = guarded_line_search(
                    graph,
                    vi,
                    init_areas,
                    area_buf,
                    params,
                    phase,
                    opt,
                    state,
                    dir,
                    backup,
                    cur_pot,
                    &mut eps,
                    gm_ctx.as_deref_mut(),
                );
                cur_pot = pot;
            }
        }

        let delta = best_pot - cur_pot;
        let rel = if best_pot <= 0.0 {
            0.0
        } else {
            delta / best_pot
        };
        let (eff_rel_tol, eff_knock) = if n > 128 {
            (opt.cg_rel_tol.max(1e-4), opt.cg_knock_out_count_down.min(4))
        } else {
            (opt.cg_rel_tol, opt.cg_knock_out_count_down)
        };
        if rel < eff_rel_tol || (delta >= 0.0 && delta < opt.cg_abs_tol) {
            knock_out += 1;
            if knock_out > eff_knock && iter > opt.cg_min_iter {
                break;
            }
        } else {
            knock_out = 0;
        }

        find_gradient_graph(graph, vi, params, phase, grad, gm_ctx.as_deref_mut());
        let g_new_sq = dot_gg(grad);
        let beta = if g_old_sq.abs() < 1e-30 {
            0.0
        } else {
            g_new_sq / g_old_sq
        };
        for i in 0..n {
            dir[i] = beta * dir[i] - grad[i];
        }
        let d_dot_g = kurva_lab_core::simd::dot_f64_slice(dir, grad);
        if d_dot_g >= 0.0 || (opt.cg_iter_for_restart > 0 && iter % opt.cg_iter_for_restart == 0) {
            for i in 0..n {
                dir[i] = -grad[i];
            }
        }
        g_old_sq = g_new_sq;
        track_pot = best_pot.min(cur_pot);
    }
}

#[allow(clippy::too_many_arguments)]
fn blind_seeing_line_search_graph(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    init_areas: &[f64],
    area_buf: &mut [f64],
    params: &ContourSmootherParams,
    phase: usize,
    opt: &OptimizerSettings,
    state: &mut [f64],
    dir: &[f64],
    backup: &mut [f64],
    mut cur_pot: f64,
    eps: &mut f64,
    iter: i32,
    cg_iter: &mut i32,
    blind_avg_step: &mut f64,
    mut gm_ctx: Option<&mut GmCtx<'_>>,
) -> f64 {
    let cycle = (opt.cg_num_blind_steps + opt.cg_num_seeing_steps).max(1);
    let pos = *cg_iter % cycle;
    let f_old = cur_pot;
    let max_dir = dir.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    if max_dir <= 1e-18 {
        return cur_pot;
    }
    if pos >= opt.cg_num_seeing_steps && iter > 0 {
        backup.copy_from_slice(state);
        let mut h = *blind_avg_step;
        if opt.cg_max_step_size > 0.0 {
            let cap = opt.cg_max_step_size / max_dir;
            h = h.clamp(-cap, cap);
        }
        let step = 0.8 * h;
        for i in 0..state.len() {
            state[i] += step * dir[i];
        }
        sync_state_to_graph(graph, state);
        if !has_area_inversion_fast(graph, init_areas, area_buf) {
            cur_pot = find_potential_graph(graph, vi, params, phase, gm_ctx.as_deref_mut());
            if cur_pot <= f_old {
                *cg_iter += 1;
                return cur_pot;
            }
        }
        state.copy_from_slice(backup);
        sync_state_to_graph(graph, state);
        cur_pot = f_old;
        *cg_iter = 0;
    }
    let (prev_step, new_pot) = guarded_line_search(
        graph, vi, init_areas, area_buf, params, phase, opt, state, dir, backup, cur_pot, eps,
        gm_ctx,
    );
    if iter == 0 {
        *blind_avg_step = prev_step;
    } else {
        let alpha = opt.cg_blind_blend_latest;
        *blind_avg_step = (1.0 - alpha) * *blind_avg_step + alpha * prev_step;
    }
    *cg_iter += 1;
    new_pot
}

/// Quadratic line search with explicit **fold-over / area-inversion guard**.
///
/// Reuses the already-evaluated probe potentials (`f1`, `f2`, `f3`) directly
/// when the winning step passes the single-pass area-inversion check, avoiding
/// redundant `ExactGmEngine` evaluations. Only backtracks if an inversion occurs.
#[allow(clippy::too_many_arguments)]
fn guarded_line_search(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    init_areas: &[f64],
    area_buf: &mut [f64],
    params: &ContourSmootherParams,
    phase: usize,
    opt: &OptimizerSettings,
    state: &mut [f64],
    dir: &[f64],
    backup: &mut [f64],
    mut cur_pot: f64,
    eps: &mut f64,
    mut gm_ctx: Option<&mut GmCtx<'_>>,
) -> (f64, f64) {
    let saved_h = *eps;
    let max_dir = dir.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    if max_dir <= 1e-18 {
        return (0.0, cur_pot);
    }
    if opt.cg_max_step_size > 0.0 && *eps * max_dir > opt.cg_max_step_size {
        *eps = opt.cg_max_step_size / max_dir;
    }
    let mut total_step = 0.0_f64;
    let max_ls = opt.cg_quad_line_srch_max_iter.max(1);

    for _ in 0..max_ls {
        backup.copy_from_slice(state);
        let f0 = cur_pot;
        let h = *eps;

        for i in 0..state.len() {
            state[i] += h * dir[i];
        }
        sync_state_to_graph(graph, state);
        let f1 = find_potential_graph(graph, vi, params, phase, gm_ctx.as_deref_mut());

        for i in 0..state.len() {
            state[i] += h * dir[i];
        }
        sync_state_to_graph(graph, state);
        let f2 = find_potential_graph(graph, vi, params, phase, gm_ctx.as_deref_mut());

        let a = ((f2 - (f1 + f1)) + f0) / (h * (h + h));
        let mut delta = 0.0;
        let mut f3 = f0 + 1.0;
        if a > 0.0 {
            delta = -((f2 - f0) / (h + h) + h * (a + a)) / (a + a);
            if opt.cg_max_step_size > 0.0 {
                let cap = opt.cg_max_step_size / max_dir;
                delta = delta.clamp(-cap, cap);
            }
            if delta != 0.0 {
                for i in 0..state.len() {
                    state[i] += delta * dir[i];
                }
                sync_state_to_graph(graph, state);
                f3 = find_potential_graph(graph, vi, params, phase, gm_ctx.as_deref_mut());
            }
        }

        let mut best_pot = f0;
        let mut best_step = 0.0;
        if f1 < best_pot {
            best_pot = f1;
            best_step = h;
        }
        if f2 < best_pot {
            best_pot = f2;
            best_step = 2.0 * h;
        }
        if f3 < best_pot {
            best_pot = f3;
            best_step = 2.0 * h + delta;
        }

        if best_step == 0.0 {
            state.copy_from_slice(backup);
            sync_state_to_graph(graph, state);
            cur_pot = f0;
            *eps = (h * 0.5).clamp(opt.cg_min_eps, opt.cg_max_eps);
            break;
        }

        // Fast path: move directly to `best_step` and reuse `best_pot` without re-evaluating
        // `find_potential_graph` unless an area inversion actually happened.
        state.copy_from_slice(backup);
        for i in 0..state.len() {
            state[i] += best_step * dir[i];
        }
        sync_state_to_graph(graph, state);

        let mut accepted_step = 0.0;
        let mut accepted_pot = f0;
        if !has_area_inversion_fast(graph, init_areas, area_buf) {
            accepted_step = best_step;
            accepted_pot = best_pot;
        } else {
            // Backtrack only when the winning step inverted a face.
            let mut try_step = best_step * 0.5;
            for _ in 0..4 {
                state.copy_from_slice(backup);
                for i in 0..state.len() {
                    state[i] += try_step * dir[i];
                }
                sync_state_to_graph(graph, state);
                if !has_area_inversion_fast(graph, init_areas, area_buf) {
                    let cand_pot =
                        find_potential_graph(graph, vi, params, phase, gm_ctx.as_deref_mut());
                    if cand_pot <= f0 {
                        accepted_step = try_step;
                        accepted_pot = cand_pot;
                        break;
                    }
                }
                try_step *= 0.5;
            }
        }

        if accepted_step == 0.0 {
            state.copy_from_slice(backup);
            sync_state_to_graph(graph, state);
            cur_pot = f0;
            *eps = (h * 0.5).clamp(opt.cg_min_eps, opt.cg_max_eps);
            break;
        }

        cur_pot = accepted_pot;
        total_step += accepted_step;
        *eps = (h * 0.5).clamp(opt.cg_min_eps, opt.cg_max_eps);
        if f0 == 0.0 || (f0 - cur_pot) / f0 <= opt.cg_quad_line_srch_rel_tol {
            break;
        }
    }

    if opt.cg_use_eps_from_step != 0 {
        *eps = (total_step.abs() * opt.cg_step_fraction).clamp(opt.cg_min_eps, opt.cg_max_eps);
    } else {
        *eps = saved_h;
    }
    (total_step, cur_pot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph_builder::build_vector_graph;
    use kurva_lab_core::{ContourElement, Node, Region};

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
    fn fold_over_guard_detects_inverted_face_area() {
        let mut vi = VectorImage {
            width: 4,
            height: 4,
            nodes: vec![
                make_node(0.0, 0.0, 3),
                make_node(2.0, 0.0, 3),
                make_node(2.0, 2.0, 3),
                make_node(0.0, 2.0, 3),
            ],
            regions: vec![Region {
                id: 0,
                node_indices: vec![0, 1, 2, 3],
                contour_elements: vec![make_ce(-1); 4],
                ..Region::default()
            }],
            ..VectorImage::default()
        };
        let mut graph = build_vector_graph(&vi, &[4]);
        let mut init_areas = vec![0.0; graph.face_loops.len()];
        compute_all_face_areas_fast(&graph, &mut init_areas);
        let mut area_buf = vec![0.0; graph.face_loops.len()];
        assert!(!has_area_inversion_fast(&graph, &init_areas, &mut area_buf));

        // Flip bottom edge past top edge to invert signed area.
        graph.nodes[2].pos.y = -2.0;
        graph.nodes[3].pos.y = -2.0;
        assert!(has_area_inversion_fast(&graph, &init_areas, &mut area_buf));

        // Restore and confirm smoothing runs safely.
        graph.nodes[2].pos.y = 2.0;
        graph.nodes[3].pos.y = 2.0;
        smooth_graph(&mut graph, &mut vi, &ContourSmootherParams::default());
        assert!(!has_area_inversion_fast(&graph, &init_areas, &mut area_buf));
    }

    #[test]
    fn single_pass_face_areas_match_face_signed_area() {
        let vi = VectorImage {
            width: 4,
            height: 2,
            nodes: vec![
                make_node(0.0, 0.0, 3),
                make_node(2.0, 0.0, 3),
                make_node(4.0, 0.0, 3),
                make_node(0.0, 2.0, 3),
                make_node(2.0, 2.0, 3),
                make_node(4.0, 2.0, 3),
            ],
            regions: vec![
                Region {
                    id: 0,
                    node_indices: vec![0, 1, 4, 3],
                    contour_elements: vec![make_ce(-1), make_ce(1), make_ce(-1), make_ce(-1)],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    node_indices: vec![1, 2, 5, 4],
                    contour_elements: vec![make_ce(-1), make_ce(-1), make_ce(-1), make_ce(0)],
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };
        let graph = build_vector_graph(&vi, &[4, 4]);
        let mut fast_areas = vec![0.0; graph.face_loops.len()];
        compute_all_face_areas_fast(&graph, &mut fast_areas);
        for (r, &fa) in fast_areas.iter().enumerate() {
            let ref_a = graph.face_signed_area(r);
            assert!(
                (fa - ref_a).abs() < 1e-12,
                "face {r}: fast={fa} ref={ref_a}"
            );
        }
    }

    #[test]
    fn taubin_preserves_circle_radius_without_shrinking() {
        let n = 24usize;
        let (cx, cy, base_r) = (20.0_f64, 20.0_f64, 10.0_f64);
        let mut nodes = Vec::with_capacity(n);
        for k in 0..n {
            let ang = std::f64::consts::TAU * (k as f64) / (n as f64);
            let jitter = if k % 2 == 0 { 0.45 } else { -0.45 };
            let r = base_r + jitter;
            nodes.push(make_node(cx + r * ang.cos(), cy + r * ang.sin(), 0));
        }
        let mut chain: Vec<kurva_lab_core::NodeId> =
            (0..n as u32).map(kurva_lab_core::NodeId).collect();
        chain.push(kurva_lab_core::NodeId(0));
        let mut graph = VectorGraph {
            width: 40,
            height: 40,
            nodes,
            edges: vec![SharedEdge {
                id: kurva_lab_core::EdgeId(0),
                start_node: kurva_lab_core::NodeId(0),
                end_node: kurva_lab_core::NodeId(0),
                nodes: chain,
                step_lengths: vec![1; n + 1],
                right_face: 0,
                left_face: -1,
                half_edges: [kurva_lab_core::HalfEdgeId(0), kurva_lab_core::HalfEdgeId(1)],
                fitted_segments: Vec::new(),
                is_border: false,
                is_closed_loop: true,
                corner_flags: vec![0; n + 1],
            }],
            face_loops: vec![kurva_lab_core::FaceLoop {
                half_edges: vec![kurva_lab_core::HalfEdgeId(0)],
                is_hole: false,
            }],
            face_pixel_counts: vec![314],
            ..VectorGraph::default()
        };

        let mut init_areas = vec![0.0; 1];
        compute_all_face_areas_fast(&graph, &mut init_areas);
        let mut area_buf = vec![0.0; 1];

        taubin_smooth_graph(
            &mut graph,
            &init_areas,
            &mut area_buf,
            &TaubinParams::default(),
        );

        let radii: Vec<f64> = graph
            .nodes
            .iter()
            .map(|nd| ((nd.pos.x - cx).powi(2) + (nd.pos.y - cy).powi(2)).sqrt())
            .collect();
        let mean_r = radii.iter().sum::<f64>() / n as f64;
        let max_dev = radii
            .iter()
            .map(|r| (r - base_r).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            (mean_r - base_r).abs() / base_r < 0.02,
            "mean radius shrunk too much: {mean_r} vs {base_r}"
        );
        assert!(
            max_dev < 0.35,
            "expected jitter damping below 0.35, got max_dev={max_dev}"
        );
    }

    #[test]
    fn taubin_pins_endpoints_and_corners() {
        let nodes = vec![
            make_node(2.0, 10.0, 3), // endpoint 0
            make_node(5.0, 10.4, 0),
            make_node(8.0, 12.0, 3), // corner at k=2
            make_node(11.0, 10.4, 0),
            make_node(14.0, 10.0, 3), // endpoint 4
        ];
        let mut graph = VectorGraph {
            width: 20,
            height: 20,
            nodes,
            edges: vec![SharedEdge {
                id: kurva_lab_core::EdgeId(0),
                start_node: kurva_lab_core::NodeId(0),
                end_node: kurva_lab_core::NodeId(4),
                nodes: (0..5).map(kurva_lab_core::NodeId).collect(),
                step_lengths: vec![1; 5],
                right_face: 0,
                left_face: 1,
                half_edges: [kurva_lab_core::HalfEdgeId(0), kurva_lab_core::HalfEdgeId(1)],
                fitted_segments: Vec::new(),
                is_border: false,
                is_closed_loop: false,
                corner_flags: vec![1, 0, 1, 0, 1],
            }],
            face_loops: vec![],
            face_pixel_counts: vec![],
            ..VectorGraph::default()
        };

        let init_areas = vec![];
        let mut area_buf = vec![];
        taubin_smooth_graph(
            &mut graph,
            &init_areas,
            &mut area_buf,
            &TaubinParams::default(),
        );

        assert_eq!(graph.nodes[0].pos, graph.nodes[0].init_pos);
        assert_eq!(graph.nodes[2].pos, graph.nodes[2].init_pos);
        assert_eq!(graph.nodes[4].pos, graph.nodes[4].init_pos);
    }
}
