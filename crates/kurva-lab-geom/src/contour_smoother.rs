//! Contour smoothing (Fletcher-Reeves CG + AA GenerativeModel + corner puncturing).
//!
//! Matches `contour_smoother.cpp` from `vector-machine-re`:
//! - `mt == 0` potential order: `my * my + mx * mx`.
//! - `mt == 1` uses `ExactGmEngine` (breadcrumb rasterizer, exact `f32` accumulation).
//! - `dot_gg`: straight sequential summation (no compensated summation).
//! - Exact 21-feature corner-puncturing decision tree (`0x36c985a90`).

use kurva_lab_core::{
    Array2, Color4, OptimizerSettings, Palette, PixelMap, PresetParams, VectorImage, my_prng_vm,
};
use kurva_lab_segment::WeightsFinder;

use crate::exact_gm::ExactGmEngine;

/// Exact sequential dot product `sum(g[i] * g[i])` matching `Optimizer::dotGG()`.
#[inline]
pub fn dot_gg(grad: &[f64]) -> f64 {
    kurva_lab_core::simd::dot_f64_slice(grad, grad)
}

/// Exact `mt == 0` contour-smoothing potential: `my * my + mx * mx`.
#[inline]
pub fn node_displacement_sq(x: f64, y: f64, init_x: f64, init_y: f64) -> f64 {
    let mx = x - init_x;
    let my = y - init_y;
    my * my + mx * mx
}

/// Computes total prior displacement energy across all nodes (`mt == 0` ordering).
pub fn find_displacement_potential(vi: &VectorImage, prior_weight: f64) -> f64 {
    let mut total = 0.0_f64;
    for node in &vi.nodes {
        total += node_displacement_sq(node.pos.x, node.pos.y, node.init_pos.x, node.init_pos.y);
    }
    total * prior_weight
}

/// Exact 21-feature corner puncturing decision tree (`0x36c985a90`).
pub fn is_probably_punctured_node(f: &[f64; 21]) -> bool {
    if f[6] >= 0.611_194 {
        if f[15] < 0.5 {
            return f[6] >= 1.720_02;
        }
        if f[16] >= 0.097_537 {
            return false;
        }
        if f[6] >= 1.424_96 || f[2] < 0.122_841 || f[0] < 0.445_642 {
            return true;
        }
        f[8] < 0.004_640_5
    } else {
        if f[6] < 0.282_594 || f[0] >= 0.322_933 {
            return false;
        }
        if f[0] < 0.028_657_1 || f[6] >= 0.483_023 {
            return true;
        }
        f[2] < 0.002_095_24
    }
}

#[derive(Debug, Clone)]
pub struct ContourSmootherParams {
    pub measurement_types: [i32; 3],
    pub prior_types: [i32; 3],
    pub prior_strengths: [f64; 3],
    pub length_penalty_weights: [f64; 3],
    pub do_puncture_corners: [i32; 3],
    pub is_enabled: [i32; 3],
    pub air_pressure_weight: f64,
    pub perturbation_range: f64,
    pub anti_inv_pot_prior_scale: f64,
    pub phases: [OptimizerSettings; 3],
}

impl Default for ContourSmootherParams {
    fn default() -> Self {
        Self {
            measurement_types: [0, 0, 0],
            prior_types: [3, 3, 3],
            prior_strengths: [1.0, 1.0, 1.0],
            length_penalty_weights: [1.0, 1.0, 1.0],
            do_puncture_corners: [0, 1, 0],
            is_enabled: [1, 1, 1],
            air_pressure_weight: 0.0,
            perturbation_range: 0.0,
            anti_inv_pot_prior_scale: 0.0,
            phases: [
                OptimizerSettings::default(),
                OptimizerSettings::default(),
                OptimizerSettings::default(),
            ],
        }
    }
}

impl ContourSmootherParams {
    pub fn from_preset(p: &PresetParams) -> Self {
        let def = Self::default();
        let mt = p.get_f64_array3("ContourSmoother::measurement_types", [0.0, 0.0, 0.0]);
        let pt = p.get_f64_array3("ContourSmoother::prior_types", [3.0, 3.0, 3.0]);
        let pc = p.get_f64_array3("ContourSmoother::do_puncture_corners", [0.0, 1.0, 0.0]);
        let en = p.get_f64_array3("ContourSmoother::is_enabled", [1.0, 1.0, 1.0]);
        let mut phases = def.phases.clone();
        for (i, opt) in phases.iter_mut().enumerate() {
            let pre = format!("ContourSmoother::phase_{i}");
            opt.cg_line_search_type = p.get_i32(
                &format!("{pre}.cg_line_search_type"),
                opt.cg_line_search_type,
            );
            opt.cg_iter_for_restart = p.get_i32(
                &format!("{pre}.cg_iter_for_restart"),
                opt.cg_iter_for_restart,
            );
            opt.cg_min_iter = p.get_i32(&format!("{pre}.cg_min_iter"), opt.cg_min_iter);
            opt.cg_max_iter = p.get_i32(&format!("{pre}.cg_max_iter"), opt.cg_max_iter);
            opt.cg_knock_out_count_down = p.get_i32(
                &format!("{pre}.cg_knock_out_count_down"),
                opt.cg_knock_out_count_down,
            );
            opt.cg_use_eps_from_step = p.get_i32(
                &format!("{pre}.cg_use_eps_from_step"),
                opt.cg_use_eps_from_step,
            );
            opt.cg_quad_line_srch_max_iter = p.get_i32(
                &format!("{pre}.cg_quad_line_srch_max_iter"),
                opt.cg_quad_line_srch_max_iter,
            );
            opt.cg_min_eps = p.get_f64(&format!("{pre}.cg_min_eps"), opt.cg_min_eps);
            opt.cg_max_eps = p.get_f64(&format!("{pre}.cg_max_eps"), opt.cg_max_eps);
            opt.cg_step_fraction =
                p.get_f64(&format!("{pre}.cg_step_fraction"), opt.cg_step_fraction);
            opt.cg_rel_tol = p.get_f64(&format!("{pre}.cg_rel_tol"), opt.cg_rel_tol);
            opt.cg_abs_tol = p.get_f64(&format!("{pre}.cg_abs_tol"), opt.cg_abs_tol);
            opt.cg_quad_line_srch_rel_tol = p.get_f64(
                &format!("{pre}.cg_quad_line_srch_rel_tol"),
                opt.cg_quad_line_srch_rel_tol,
            );
            opt.cg_max_step_size =
                p.get_f64(&format!("{pre}.cg_max_step_size"), opt.cg_max_step_size);
            opt.cg_num_blind_steps =
                p.get_i32(&format!("{pre}.cg_num_blind_steps"), opt.cg_num_blind_steps);
            opt.cg_num_seeing_steps = p.get_i32(
                &format!("{pre}.cg_num_seeing_steps"),
                opt.cg_num_seeing_steps,
            );
            opt.cg_blind_blend_latest = p.get_f64(
                &format!("{pre}.cg_blind_blend_latest"),
                opt.cg_blind_blend_latest,
            );
        }
        Self {
            measurement_types: [mt[0] as i32, mt[1] as i32, mt[2] as i32],
            prior_types: [pt[0] as i32, pt[1] as i32, pt[2] as i32],
            prior_strengths: p
                .get_f64_array3("ContourSmoother::prior_strengths", def.prior_strengths),
            length_penalty_weights: p.get_f64_array3(
                "ContourSmoother::length_penalty_weights",
                def.length_penalty_weights,
            ),
            do_puncture_corners: [pc[0] as i32, pc[1] as i32, pc[2] as i32],
            is_enabled: [en[0] as i32, en[1] as i32, en[2] as i32],
            air_pressure_weight: p.get_f64("ContourSmoother::air_pressure_weight", 0.0),
            perturbation_range: p.get_f64("ContourSmoother::perturbation_range", 0.0),
            anti_inv_pot_prior_scale: p.get_f64("ContourSmoother::anti_inv_pot_prior_scale", 0.0),
            phases,
        }
    }
}

struct GmContext<'a> {
    gm: &'a mut ExactGmEngine,
    src: &'a Array2<Color4<u8>>,
    seg_map: &'a PixelMap,
}

/// Non-AA contour smoother (no `ExactGmEngine` needed).
pub fn smooth_contours(
    vi: &mut VectorImage,
    seg_pixel_counts: &[usize],
    params: &ContourSmootherParams,
) {
    smooth_inner(vi, seg_pixel_counts, params, None);
}

/// Full AA-capable contour smoother using `WeightsFinder` node init and `ExactGmEngine`.
pub fn smooth_contours_aa(
    vi: &mut VectorImage,
    seg_pixel_counts: &[usize],
    params: &ContourSmootherParams,
    src: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    pal: &Palette,
) {
    initialize_node_positions_aa(vi, src, seg_map, pal, params.perturbation_range);
    let mut gm = ExactGmEngine::new();
    let mut ctx = GmContext {
        gm: &mut gm,
        src,
        seg_map,
    };
    smooth_inner(vi, seg_pixel_counts, params, Some(&mut ctx));
}

fn initialize_node_positions_aa(
    vi: &mut VectorImage,
    src: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    pal: &Palette,
    perturbation_range: f64,
) {
    let w = vi.width as i32;
    let h = vi.height as i32;
    const NB8_X: [i32; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];
    const NB8_Y: [i32; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];
    const INV_255_CS: f32 = 0.003_921_569_f32;
    const C: f64 = std::f64::consts::FRAC_1_SQRT_2;

    let mut wf = WeightsFinder::default();
    for i in 0..vi.nodes.len() {
        let init_pos = vi.nodes[i].init_pos;
        vi.nodes[i].pos = init_pos;
        let ix = init_pos.x.round() as i32;
        let iy = init_pos.y.round() as i32;
        if ix <= 0 || ix >= w || iy <= 0 || iy >= h {
            continue;
        }
        if seg_map.width() == vi.width
            && seg_map.height() == vi.height
            && src.width() == vi.width
            && src.height() == vi.height
            && !pal.is_empty()
            && !vi.regions.is_empty()
        {
            let mut p4 = [-1i32; 4];
            for dy in 0..2_i32 {
                for dx in 0..2_i32 {
                    let px = ix - 1 + dx;
                    let py = iy - 1 + dy;
                    if px >= 0 && px < w && py >= 0 && py < h {
                        let rid = *seg_map.map.get(px as usize, py as usize);
                        if rid >= 0 && (rid as usize) < vi.regions.len() {
                            p4[(dy * 2 + dx) as usize] = vi.regions[rid as usize].palette_idx;
                        }
                    }
                }
            }
            let mut wt = [[0.0_f64; 2]; 2];
            for oy in 0..2_i32 {
                for ox in 0..2_i32 {
                    let px = ix - 1 + ox;
                    let py = iy - 1 + oy;
                    if px < 0 || px >= w || py < 0 || py >= h {
                        continue;
                    }
                    wf.reset();
                    let add_nb = |wf: &mut WeightsFinder, nx: i32, ny: i32| {
                        if nx < 0 || nx >= w || ny < 0 || ny >= h {
                            return;
                        }
                        let rid = *seg_map.map.get(nx as usize, ny as usize);
                        if rid < 0 || (rid as usize) >= vi.regions.len() {
                            return;
                        }
                        let pid = vi.regions[rid as usize].palette_idx;
                        if pid < 0 || (pid as usize) >= pal.len() {
                            return;
                        }
                        wf.add_segment(pid, pal.colors[pid as usize]);
                    };
                    add_nb(&mut wf, px, py);
                    for n in 0..8 {
                        add_nb(&mut wf, px + NB8_X[n], py + NB8_Y[n]);
                    }
                    let uc = *src.get(px as usize, py as usize);
                    let target = Color4::new(
                        uc.d[0] as f32 * INV_255_CS,
                        uc.d[1] as f32 * INV_255_CS,
                        uc.d[2] as f32 * INV_255_CS,
                        uc.d[3] as f32 * INV_255_CS,
                    );
                    wf.solve(target, 0.01);
                    for &want in &p4 {
                        for r in 0..wf.num_segs {
                            if wf.seg_ids[r] == want {
                                if r != 0 {
                                    wt[oy as usize][ox as usize] += wf.weights[r];
                                }
                                break;
                            }
                        }
                    }
                }
            }
            let d0 = ((-C) * (wt[1][0] - wt[0][1]) + (-C) * (wt[0][0] - wt[1][1])) * 0.5;
            let d1 = ((wt[0][0] - wt[1][1]) * (-C) + (wt[1][0] - wt[0][1]) * C) * 0.5;
            vi.nodes[i].pos.x += d0.clamp(-0.333, 0.333);
            vi.nodes[i].pos.y += d1.clamp(-0.333, 0.333);
        }

        if perturbation_range > 0.0 {
            let range = perturbation_range + perturbation_range;
            vi.nodes[i].pos.x += my_prng_vm() * range - perturbation_range;
            vi.nodes[i].pos.y += my_prng_vm() * range - perturbation_range;
        }
    }
}

fn smooth_inner(
    vi: &mut VectorImage,
    seg_pixel_counts: &[usize],
    params: &ContourSmootherParams,
    mut gm_ctx: Option<&mut GmContext<'_>>,
) {
    let n_nodes = vi.nodes.len();
    if n_nodes < 1 {
        return;
    }
    let reset_pos = gm_ctx.is_none();
    let mut state = vec![0.0_f64; n_nodes * 2];
    let mut grad = vec![0.0_f64; n_nodes * 2];
    let mut dir = vec![0.0_f64; n_nodes * 2];
    let mut backup = vec![0.0_f64; n_nodes * 2];
    for (i, nd) in vi.nodes.iter_mut().enumerate() {
        if reset_pos {
            nd.pos = nd.init_pos;
        }
        nd.state_offset = (i * 2) as i32;
        state[i * 2] = nd.pos.x;
        state[i * 2 + 1] = nd.pos.y;
    }

    for phase in 0..3 {
        if params.is_enabled[phase] == 0 {
            continue;
        }
        run_cg_phase(
            vi,
            seg_pixel_counts,
            params,
            phase,
            &mut state,
            &mut grad,
            &mut dir,
            &mut backup,
            gm_ctx.as_deref_mut(),
        );
        if params.do_puncture_corners[phase] != 0 {
            puncture_corners(vi);
        }
    }
}

fn sync_state_to_nodes(vi: &mut VectorImage, state: &mut [f64]) {
    let w = vi.width as f64;
    let h = vi.height as f64;
    for (i, nd) in vi.nodes.iter_mut().enumerate() {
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
fn find_ang_prior_pot(
    vi: &VectorImage,
    r: usize,
    k_prev: usize,
    k_curr: usize,
    k_next: usize,
    len_w: f64,
) -> f64 {
    let reg = &vi.regions[r];
    let nodes = &vi.nodes;
    let indices = &reg.node_indices;
    let p0 = nodes[indices[k_prev]].pos;
    let p1 = nodes[indices[k_curr]].pos;
    let p2 = nodes[indices[k_next]].pos;
    let elems = &reg.contour_elements;
    let inv_s0 = 1.0 / elems[k_curr].step_length.max(1) as f64;
    let inv_s1 = 1.0 / elems[k_next].step_length.max(1) as f64;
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
fn find_ang_prior_grad(
    vi: &VectorImage,
    r: usize,
    k_prev: usize,
    k_curr: usize,
    k_next: usize,
    len_w: f64,
) -> ([f64; 2], [f64; 2]) {
    let reg = &vi.regions[r];
    let nodes = &vi.nodes;
    let indices = &reg.node_indices;
    let p0 = nodes[indices[k_prev]].pos;
    let p1 = nodes[indices[k_curr]].pos;
    let p2 = nodes[indices[k_next]].pos;
    let elems = &reg.contour_elements;
    let inv_s0 = 1.0 / elems[k_curr].step_length.max(1) as f64;
    let inv_s1 = 1.0 / elems[k_next].step_length.max(1) as f64;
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

fn find_potential(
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
    let mut tot = 0.0_f64;

    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n < 3 {
            continue;
        }
        let px_count = seg_px.get(r).copied().unwrap_or(n);
        let prior_is_quad = params.prior_types[phase] == 0;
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
                if prior_is_quad {
                    tot += find_quad_prior_pot(vi, r, k_prev, k);
                } else {
                    tot += find_ang_prior_pot(vi, r, k_prev, k, k_next, len_w);
                }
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

fn find_gradient(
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
            let i_prev = vi.regions[r].node_indices[k_prev];
            let i_curr = vi.regions[r].node_indices[k];
            let i_next = vi.regions[r].node_indices[k_next];

            if (vi.nodes[i_curr].flags & 0x10) != 0 {
                let (mut gp, mut gn) = find_quad_prior_grad(vi, r, k_prev, k);
                gp[0] *= aip_over_wp;
                gp[1] *= aip_over_wp;
                gn[0] *= aip_over_wp;
                gn[1] *= aip_over_wp;
                add_triplet(grad, i_prev, i_curr, i_next, gp, gn);
            }
            if px_count < 8 {
                let (gp, gn) = find_quad_prior_grad(vi, r, k_prev, k);
                add_triplet(grad, i_prev, i_curr, i_next, gp, gn);
            } else if (vi.regions[r].contour_elements[k].flags & 1) == 0 {
                let (gp, gn) = if prior_is_quad {
                    find_quad_prior_grad(vi, r, k_prev, k)
                } else {
                    find_ang_prior_grad(vi, r, k_prev, k, k_next, len_w)
                };
                add_triplet(grad, i_prev, i_curr, i_next, gp, gn);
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

    let w = vi.width as f64;
    let h = vi.height as f64;
    for (i, nd) in vi.nodes.iter().enumerate() {
        if nd.init_pos.x <= 0.0 || nd.init_pos.x >= w {
            grad[i * 2] = 0.0;
        }
        if nd.init_pos.y <= 0.0 || nd.init_pos.y >= h {
            grad[i * 2 + 1] = 0.0;
        }
    }
}

#[inline]
fn add_triplet(
    grad: &mut [f64],
    i_prev: usize,
    i_curr: usize,
    i_next: usize,
    gp: [f64; 2],
    gn: [f64; 2],
) {
    grad[i_prev * 2] += gp[0];
    grad[i_prev * 2 + 1] += gp[1];
    grad[i_curr * 2] = (grad[i_curr * 2] - gp[0]) - gn[0];
    grad[i_curr * 2 + 1] = (grad[i_curr * 2 + 1] - gp[1]) - gn[1];
    grad[i_next * 2] += gn[0];
    grad[i_next * 2 + 1] += gn[1];
}

#[allow(clippy::too_many_arguments)]
fn run_cg_phase(
    vi: &mut VectorImage,
    seg_px: &[usize],
    params: &ContourSmootherParams,
    phase: usize,
    state: &mut [f64],
    grad: &mut [f64],
    dir: &mut [f64],
    backup: &mut [f64],
    mut gm_ctx: Option<&mut GmContext<'_>>,
) {
    let opt = &params.phases[phase];
    let n = state.len();
    if n < 2 {
        return;
    }
    let mut eps = opt.cg_max_eps;
    let mut knock_out = 0i32;

    let mut cur_pot = find_potential(vi, seg_px, params, phase, gm_ctx.as_deref_mut());
    find_gradient(vi, seg_px, params, phase, grad, gm_ctx.as_deref_mut());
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
                cur_pot = blind_seeing_line_search(
                    vi,
                    seg_px,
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
                let (_, pot) = quad_line_search(
                    vi,
                    seg_px,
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

        find_gradient(vi, seg_px, params, phase, grad, gm_ctx.as_deref_mut());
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
fn blind_seeing_line_search(
    vi: &mut VectorImage,
    seg_px: &[usize],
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
    mut gm_ctx: Option<&mut GmContext<'_>>,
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
        sync_state_to_nodes(vi, state);
        cur_pot = find_potential(vi, seg_px, params, phase, gm_ctx.as_deref_mut());
        if cur_pot <= f_old {
            *cg_iter += 1;
            return cur_pot;
        }
        state.copy_from_slice(backup);
        sync_state_to_nodes(vi, state);
        cur_pot = f_old;
        *cg_iter = 0;
    }
    let (prev_step, new_pot) = quad_line_search(
        vi, seg_px, params, phase, opt, state, dir, backup, cur_pot, eps, gm_ctx,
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

#[allow(clippy::too_many_arguments)]
fn quad_line_search(
    vi: &mut VectorImage,
    seg_px: &[usize],
    params: &ContourSmootherParams,
    phase: usize,
    opt: &OptimizerSettings,
    state: &mut [f64],
    dir: &[f64],
    backup: &mut [f64],
    mut cur_pot: f64,
    eps: &mut f64,
    mut gm_ctx: Option<&mut GmContext<'_>>,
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
        sync_state_to_nodes(vi, state);
        let f1 = find_potential(vi, seg_px, params, phase, gm_ctx.as_deref_mut());
        for i in 0..state.len() {
            state[i] += h * dir[i];
        }
        sync_state_to_nodes(vi, state);
        let f2 = find_potential(vi, seg_px, params, phase, gm_ctx.as_deref_mut());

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
                sync_state_to_nodes(vi, state);
                f3 = find_potential(vi, seg_px, params, phase, gm_ctx.as_deref_mut());
            }
        }

        let mut m = f0.min(f1);
        let mut best_idx = if f1 < f0 { 1 } else { 0 };
        if f2 < m {
            m = f2;
            best_idx = 2;
        }
        let step = if f3 < m {
            cur_pot = f3;
            2.0 * h + delta
        } else {
            let st = best_idx as f64 * h;
            state.copy_from_slice(backup);
            if st != 0.0 {
                for i in 0..state.len() {
                    state[i] += st * dir[i];
                }
            }
            sync_state_to_nodes(vi, state);
            cur_pot = find_potential(vi, seg_px, params, phase, gm_ctx.as_deref_mut());
            st
        };
        total_step += step;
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

fn puncture_corners(vi: &mut VectorImage) {
    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n <= 6 {
            continue;
        }
        for k in 0..n {
            let mut wp = [kurva_lab_core::Vec2::new(0.0, 0.0); 7];
            for (m, p) in wp.iter_mut().enumerate() {
                let idx = (k + n + m - 3) % n;
                *p = vi.nodes[vi.regions[r].node_indices[idx]].pos;
            }
            let mut u = [kurva_lab_core::Vec2::new(0.0, 0.0); 6];
            let mut l = [0.0_f64; 6];
            for m in 0..6 {
                let e = wp[m + 1].sub(wp[m]);
                l[m] = e.norm();
                u[m] = if l[m] > 0.0 { e.scale(1.0 / l[m]) } else { e };
            }
            let mut a = [0.0_f64; 5];
            for m in 0..5 {
                a[m] = 2.0 - 2.0 * u[m].dot(u[m + 1]);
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
                vi.regions[r].contour_elements[k].flags |= 0x08;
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
                let nid = vi.regions[r].node_indices[k];
                vi.nodes[nid].node_type = 3;
                vi.regions[r].contour_elements[k].flags |= 0x01;
            }
        }
    }
}
