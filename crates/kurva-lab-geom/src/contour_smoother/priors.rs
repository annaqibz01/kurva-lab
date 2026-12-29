//! Prior potential and gradient evaluation for legacy `contour_smoother`.

use kurva_lab_core::VectorImage;

use super::{ContourSmootherParams, GmContext, node_displacement_sq};

fn find_quad_prior_pot(vi: &VectorImage, r: usize, k_prev: usize, k_curr: usize) -> f64 {
    let reg = &vi.regions[r];
    let n = reg.node_indices.len();
    let k_next = (k_curr + 1) % n;
    let p0 = vi.nodes[reg.node_indices[k_prev]].pos;
    let p1 = vi.nodes[reg.node_indices[k_curr]].pos;
    let p2 = vi.nodes[reg.node_indices[k_next]].pos;
    let s0 = reg.contour_elements[k_curr].step_length.max(1) as f64;
    let s1 = reg.contour_elements[k_next].step_length.max(1) as f64;
    let ax = (p2.x - p1.x) / s1 - (p1.x - p0.x) / s0;
    let ay = (p2.y - p1.y) / s1 - (p1.y - p0.y) / s0;
    ay * ay + ax * ax
}

fn find_quad_prior_grad(
    vi: &VectorImage,
    r: usize,
    k_prev: usize,
    k_curr: usize,
) -> ([f64; 2], [f64; 2]) {
    let reg = &vi.regions[r];
    let n = reg.node_indices.len();
    let k_next = (k_curr + 1) % n;
    let p0 = vi.nodes[reg.node_indices[k_prev]].pos;
    let p1 = vi.nodes[reg.node_indices[k_curr]].pos;
    let p2 = vi.nodes[reg.node_indices[k_next]].pos;
    let s0 = reg.contour_elements[k_curr].step_length.max(1) as f64;
    let s1 = reg.contour_elements[k_next].step_length.max(1) as f64;
    let ax = (p2.x - p1.x) / s1 - (p1.x - p0.x) / s0;
    let ay = (p2.y - p1.y) / s1 - (p1.y - p0.y) / s0;
    let tax = ax + ax;
    let tay = ay + ay;
    ([tax / s0, tay / s0], [tax / s1, tay / s1])
}

#[inline]
fn find_ang_prior_pot(vi: &VectorImage, r: usize, k_tri: (usize, usize, usize), len_w: f64) -> f64 {
    let (k_prev, k_curr, k_next) = k_tri;
    let reg = &vi.regions[r];
    let p0 = vi.nodes[reg.node_indices[k_prev]].pos;
    let p1 = vi.nodes[reg.node_indices[k_curr]].pos;
    let p2 = vi.nodes[reg.node_indices[k_next]].pos;
    let inv_s0 = 1.0 / reg.contour_elements[k_curr].step_length.max(1) as f64;
    let inv_s1 = 1.0 / reg.contour_elements[k_next].step_length.max(1) as f64;
    let (ux, uy) = (p1.x - p0.x, p1.y - p0.y);
    let (vx, vy) = (p2.x - p1.x, p2.y - p1.y);
    let l1 = (vy * vy + vx * vx).sqrt();
    let l0 = (uy * uy + ux * ux).sqrt();
    if l0 < 1e-12 || l1 < 1e-12 {
        return 0.0;
    }
    let (inv_l0, inv_l1) = (1.0 / l0, 1.0 / l1);
    let c = (vy * inv_l1) * (uy * inv_l0) + (vx * inv_l1) * (ux * inv_l0);
    // Huber/Charbonnier softening term bounding the derivative at `θ = 0`.
    const CURVATURE_SOFTEN_EPS: f64 = 1e-3;
    let d = ((2.0 - (c + c)) + CURVATURE_SOFTEN_EPS).max(0.0).sqrt();
    let rho = l1 * inv_s1 - l0 * inv_s0;
    d + rho * rho * len_w
}

#[inline]
fn find_ang_prior_grad(
    vi: &VectorImage,
    r: usize,
    k_tri: (usize, usize, usize),
    len_w: f64,
) -> ([f64; 2], [f64; 2]) {
    let (k_prev, k_curr, k_next) = k_tri;
    let reg = &vi.regions[r];
    let p0 = vi.nodes[reg.node_indices[k_prev]].pos;
    let p1 = vi.nodes[reg.node_indices[k_curr]].pos;
    let p2 = vi.nodes[reg.node_indices[k_next]].pos;
    let inv_s0 = 1.0 / reg.contour_elements[k_curr].step_length.max(1) as f64;
    let inv_s1 = 1.0 / reg.contour_elements[k_next].step_length.max(1) as f64;
    let (ux, uy) = (p1.x - p0.x, p1.y - p0.y);
    let (vx, vy) = (p2.x - p1.x, p2.y - p1.y);
    let l0 = (uy * uy + ux * ux).sqrt();
    let l1 = (vy * vy + vx * vx).sqrt();
    if l0 < 1e-12 || l1 < 1e-12 {
        return ([0.0, 0.0], [0.0, 0.0]);
    }
    let (inv_l0, inv_l1) = (1.0 / l0, 1.0 / l1);
    let (uhx, uhy) = (ux * inv_l0, uy * inv_l0);
    let (vhx, vhy) = (vx * inv_l1, vy * inv_l1);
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
    let (t0, t1) = (t * inv_s0, t * inv_s1);
    (
        [uhx * t0 + gpx, uhy * t0 + gpy],
        [vhx * t1 + gnx, vhy * t1 + gny],
    )
}

#[inline]
fn add_triplet(grad: &mut [f64], tri: (usize, usize, usize), gp: [f64; 2], gn: [f64; 2]) {
    let (i_prev, i_curr, i_next) = tri;
    grad[i_prev * 2] += gp[0];
    grad[i_prev * 2 + 1] += gp[1];
    grad[i_curr * 2] = (grad[i_curr * 2] - gp[0]) - gn[0];
    grad[i_curr * 2 + 1] = (grad[i_curr * 2 + 1] - gp[1]) - gn[1];
    grad[i_next * 2] += gn[0];
    grad[i_next * 2 + 1] += gn[1];
}

pub(super) fn find_potential(
    vi: &mut VectorImage,
    seg_px: &[usize],
    params: &ContourSmootherParams,
    phase: usize,
    gm_ctx: Option<&mut GmContext<'_>>,
) -> f64 {
    let wp = params.prior_strengths[phase];
    let len_w = params.length_penalty_weights[phase];
    let aip_over_wp = if wp != 0.0 {
        params.anti_inv_pot_prior_scale / wp
    } else {
        0.0
    };
    let prior_is_quad = params.prior_types[phase] == 0;
    let mut tot = 0.0_f64;

    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n < 3 {
            continue;
        }
        let px_count = seg_px.get(r).copied().unwrap_or(n);
        for k in 0..n {
            let k_prev = if k == 0 { n - 1 } else { k - 1 };
            let k_next = if k + 1 == n { 0 } else { k + 1 };
            let ni = vi.regions[r].node_indices[k];
            if (vi.nodes[ni].flags & 0x10) != 0 {
                tot += find_quad_prior_pot(vi, r, k_prev, k) * aip_over_wp;
            }
            if px_count < 8 {
                tot += find_quad_prior_pot(vi, r, k_prev, k);
            } else if (vi.regions[r].contour_elements[k].flags & 1) == 0 {
                tot += if prior_is_quad {
                    find_quad_prior_pot(vi, r, k_prev, k)
                } else {
                    find_ang_prior_pot(vi, r, (k_prev, k, k_next), len_w)
                };
            }
        }
    }
    tot *= wp;

    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n < 3 {
            continue;
        }
        let px_count = seg_px.get(r).copied().unwrap_or(n);
        if px_count < 8 {
            vi.update_area(r);
            let da = vi.regions[r].area - px_count as f64;
            tot += da * da * params.air_pressure_weight * wp;
        }
    }

    match params.measurement_types[phase] {
        0 => {
            for nd in &vi.nodes {
                tot += node_displacement_sq(nd.pos.x, nd.pos.y, nd.init_pos.x, nd.init_pos.y);
            }
        }
        1 => {
            if let Some(ctx) = gm_ctx {
                tot += ctx.gm.find_potential_exact(vi, ctx.src, Some(ctx.seg_map));
            }
        }
        2 => {
            for nd in &vi.nodes {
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

pub(super) fn find_gradient(
    vi: &mut VectorImage,
    seg_px: &[usize],
    params: &ContourSmootherParams,
    phase: usize,
    grad: &mut [f64],
    gm_ctx: Option<&mut GmContext<'_>>,
) {
    grad.fill(0.0);
    let wp = params.prior_strengths[phase];
    let len_w = params.length_penalty_weights[phase];
    let aip_over_wp = if wp != 0.0 {
        params.anti_inv_pot_prior_scale / wp
    } else {
        0.0
    };
    let prior_is_quad = params.prior_types[phase] == 0;

    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n < 3 {
            continue;
        }
        let px_count = seg_px.get(r).copied().unwrap_or(n);
        for k in 0..n {
            let k_prev = if k == 0 { n - 1 } else { k - 1 };
            let k_next = if k + 1 == n { 0 } else { k + 1 };
            let tri = (
                vi.regions[r].node_indices[k_prev],
                vi.regions[r].node_indices[k],
                vi.regions[r].node_indices[k_next],
            );
            if (vi.nodes[tri.1].flags & 0x10) != 0 {
                let (mut gp, mut gn) = find_quad_prior_grad(vi, r, k_prev, k);
                gp[0] *= aip_over_wp;
                gp[1] *= aip_over_wp;
                gn[0] *= aip_over_wp;
                gn[1] *= aip_over_wp;
                add_triplet(grad, tri, gp, gn);
            }
            if px_count < 8 {
                let (gp, gn) = find_quad_prior_grad(vi, r, k_prev, k);
                add_triplet(grad, tri, gp, gn);
            } else if (vi.regions[r].contour_elements[k].flags & 1) == 0 {
                let (gp, gn) = if prior_is_quad {
                    find_quad_prior_grad(vi, r, k_prev, k)
                } else {
                    find_ang_prior_grad(vi, r, (k_prev, k, k_next), len_w)
                };
                add_triplet(grad, tri, gp, gn);
            }
        }
    }

    for g in grad.iter_mut() {
        *g *= wp;
    }

    let air_wp = params.air_pressure_weight * wp;
    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n < 3 {
            continue;
        }
        let px_count = seg_px.get(r).copied().unwrap_or(n);
        if px_count < 8 {
            vi.update_area(r);
            let alpha = (vi.regions[r].area - px_count as f64) * (air_wp + air_wp);
            for k in 0..n {
                let i = vi.regions[r].node_indices[k];
                let j = vi.regions[r].node_indices[(k + 1) % n];
                let pi = vi.nodes[i].pos;
                let pj = vi.nodes[j].pos;
                grad[i * 2] += pj.y * 0.5 * alpha;
                grad[i * 2 + 1] += pj.x * -0.5 * alpha;
                grad[j * 2] += pi.y * -0.5 * alpha;
                grad[j * 2 + 1] += pi.x * 0.5 * alpha;
            }
        }
    }

    match params.measurement_types[phase] {
        0 => {
            for (i, nd) in vi.nodes.iter().enumerate() {
                let mx = nd.pos.x - nd.init_pos.x;
                let my = nd.pos.y - nd.init_pos.y;
                grad[i * 2 + 1] += my + my;
                grad[i * 2] += mx + mx;
            }
        }
        1 => {
            if let Some(ctx) = gm_ctx {
                ctx.gm
                    .find_gradient_exact(vi, ctx.src, Some(ctx.seg_map), grad);
            }
        }
        2 => {
            for (i, nd) in vi.nodes.iter().enumerate() {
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

    let (w, h) = (vi.width as f64, vi.height as f64);
    for (i, nd) in vi.nodes.iter().enumerate() {
        if nd.init_pos.x <= 0.0 || nd.init_pos.x >= w {
            grad[i * 2] = 0.0;
        }
        if nd.init_pos.y <= 0.0 || nd.init_pos.y >= h {
            grad[i * 2 + 1] = 0.0;
        }
    }
}
