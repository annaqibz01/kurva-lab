//! Curvature/angular prior potential and gradient evaluation on `SharedEdge` chains.

use kurva_lab_core::{Array2, Color4, PixelMap, SharedEdge, Vec2, VectorGraph, VectorImage};
use rayon::prelude::*;

use crate::contour_smoother::{ContourSmootherParams, node_displacement_sq};
use crate::exact_gm::ExactGmEngine;
use crate::graph_builder::sync_positions_to_vector_image;

pub(super) struct GmCtx<'a> {
    pub gm: &'a mut ExactGmEngine,
    pub src: &'a Array2<Color4<u8>>,
    pub seg_map: &'a PixelMap,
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
    // Huber/Charbonnier softening term bounding the derivative at `θ = 0`.
    const CURVATURE_SOFTEN_EPS: f64 = 1e-3;
    let d = ((2.0 - (c + c)) + CURVATURE_SOFTEN_EPS).max(0.0).sqrt();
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
    const CURVATURE_SOFTEN_EPS: f64 = 1e-3;
    let inv_d = 1.0 / ((2.0 - (c + c)) + CURVATURE_SOFTEN_EPS).max(1e-12).sqrt();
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
    tri: (usize, usize, usize),
    gp: [f64; 2],
    gn: [f64; 2],
    scale: f64,
) {
    let (i_prev, i_curr, i_next) = tri;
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

#[inline]
fn edge_weight_and_small(edge: &SharedEdge, graph: &VectorGraph) -> (f64, bool) {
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
    (face_mult, small_face)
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
    let (face_mult, small_face) = edge_weight_and_small(edge, graph);
    let use_quad = small_face || prior_is_quad;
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
            let e = if use_quad {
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
            let e = if use_quad {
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
pub(super) fn find_potential_graph(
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
        const EDGE_CHUNK: usize = 64;
        let partials: Vec<f64> = graph
            .edges
            .par_chunks(EDGE_CHUNK)
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|edge| edge_prior_potential(edge, graph, len_w, prior_is_quad))
                    .sum()
            })
            .collect();
        partials.into_iter().sum()
    } else {
        graph
            .edges
            .iter()
            .map(|edge| edge_prior_potential(edge, graph, len_w, prior_is_quad))
            .sum()
    };
    tot *= wp;

    if params.air_pressure_weight != 0.0 {
        for r in 0..graph.face_loops.len() {
            let px_count = graph.face_pixel_counts.get(r).copied().unwrap_or(8);
            if px_count < 8 {
                let da = graph.face_signed_area(r) - px_count as f64;
                tot += da * da * params.air_pressure_weight * wp;
            }
        }
    }

    tot + eval_measurement_potential(graph, vi, params.measurement_types[phase], gm_ctx)
}

fn eval_measurement_potential(
    graph: &VectorGraph,
    vi: &mut VectorImage,
    mtype: i32,
    gm_ctx: Option<&mut GmCtx<'_>>,
) -> f64 {
    match mtype {
        0 => graph
            .nodes
            .iter()
            .map(|nd| node_displacement_sq(nd.pos.x, nd.pos.y, nd.init_pos.x, nd.init_pos.y))
            .sum(),
        1 => gm_ctx.map_or(0.0, |ctx| {
            sync_positions_to_vector_image(graph, vi);
            ctx.gm.find_potential_exact(vi, ctx.src, Some(ctx.seg_map))
        }),
        2 => graph
            .nodes
            .iter()
            .map(|nd| {
                let r = nd.pos.sub(nd.init_pos).norm();
                if r > 0.7 {
                    let d = r - 0.7;
                    d * d
                } else {
                    0.0
                }
            })
            .sum(),
        _ => 0.0,
    }
}

fn accum_edge_prior_grad(
    edge: &SharedEdge,
    graph: &VectorGraph,
    len_w: f64,
    prior_is_quad: bool,
    grad: &mut [f64],
) {
    let m = edge.nodes.len();
    if m < 3 {
        return;
    }
    let (face_mult, small_face) = edge_weight_and_small(edge, graph);
    let use_quad = small_face || prior_is_quad;

    if edge.is_closed_loop {
        let n = m - 1;
        if n < 3 {
            return;
        }
        for k in 0..n {
            if (edge.corner_flags[k] & 1) != 0 && !small_face {
                continue;
            }
            let kp = if k == 0 { n - 1 } else { k - 1 };
            let kn = (k + 1) % n;
            let tri = (
                edge.nodes[kp].0 as usize,
                edge.nodes[k].0 as usize,
                edge.nodes[kn].0 as usize,
            );
            let (gp, gn) = eval_triplet_grad(
                graph,
                tri,
                edge.step_lengths[k],
                edge.step_lengths[kn],
                use_quad,
                len_w,
            );
            add_triplet_scaled(grad, tri, gp, gn, face_mult);
        }
    } else {
        for k in 1..(m - 1) {
            if (edge.corner_flags[k] & 1) != 0 && !small_face {
                continue;
            }
            let tri = (
                edge.nodes[k - 1].0 as usize,
                edge.nodes[k].0 as usize,
                edge.nodes[k + 1].0 as usize,
            );
            let (gp, gn) = eval_triplet_grad(
                graph,
                tri,
                edge.step_lengths[k],
                edge.step_lengths[k + 1],
                use_quad,
                len_w,
            );
            add_triplet_scaled(grad, tri, gp, gn, face_mult);
        }
    }
}

#[inline]
fn eval_triplet_grad(
    graph: &VectorGraph,
    tri: (usize, usize, usize),
    step0: i32,
    step1: i32,
    use_quad: bool,
    len_w: f64,
) -> ([f64; 2], [f64; 2]) {
    let p0 = graph.nodes[tri.0].pos;
    let p1 = graph.nodes[tri.1].pos;
    let p2 = graph.nodes[tri.2].pos;
    let s0 = step0.max(1) as f64;
    let s1 = step1.max(1) as f64;
    if use_quad {
        quad_prior_grad_pts(p0, p1, p2, s0, s1)
    } else {
        ang_prior_grad_pts(p0, p1, p2, 1.0 / s0, 1.0 / s1, len_w)
    }
}

fn accum_air_pressure_grad(graph: &VectorGraph, air_wp: f64, grad: &mut [f64]) {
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
                    accum_area_edge_grad(
                        graph,
                        edge.nodes[k].0 as usize,
                        edge.nodes[k + 1].0 as usize,
                        alpha,
                        grad,
                    );
                }
            } else {
                for k in (1..m).rev() {
                    accum_area_edge_grad(
                        graph,
                        edge.nodes[k].0 as usize,
                        edge.nodes[k - 1].0 as usize,
                        alpha,
                        grad,
                    );
                }
            }
        }
    }
}

#[inline]
fn accum_area_edge_grad(graph: &VectorGraph, i: usize, j: usize, alpha: f64, grad: &mut [f64]) {
    let pi = graph.nodes[i].pos;
    let pj = graph.nodes[j].pos;
    grad[i * 2] += pj.y * 0.5 * alpha;
    grad[i * 2 + 1] += pj.x * -0.5 * alpha;
    grad[j * 2] += pi.y * -0.5 * alpha;
    grad[j * 2 + 1] += pi.x * 0.5 * alpha;
}

/// Evaluates prior gradient once per unique [`SharedEdge`].
pub(super) fn find_gradient_graph(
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
        accum_edge_prior_grad(edge, graph, len_w, prior_is_quad, grad);
    }
    for g in grad.iter_mut() {
        *g *= wp;
    }
    if params.air_pressure_weight != 0.0 {
        accum_air_pressure_grad(graph, params.air_pressure_weight * wp, grad);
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
