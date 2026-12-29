//! Contour smoothing (Fletcher-Reeves CG + AA GenerativeModel + corner puncturing).
//!
//! Matches `contour_smoother.cpp` from `vector-machine-re`:
//! - `mt == 0` potential order: `my * my + mx * mx`.
//! - `mt == 1` uses `ExactGmEngine` (breadcrumb rasterizer, exact `f32` accumulation).
//! - `dot_gg`: straight sequential summation (no compensated summation).
//! - Exact 21-feature corner-puncturing decision tree (`0x36c985a90`).

mod aa_init;
mod cg;
mod priors;

use kurva_lab_core::{
    Array2, Color4, OptimizerSettings, Palette, PixelMap, PresetParams, VectorImage,
};

use crate::exact_gm::ExactGmEngine;

use aa_init::{initialize_node_positions_aa, puncture_corners};
use cg::{CgBuffers, CgCtx, run_cg_phase};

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

pub(super) struct GmContext<'a> {
    pub gm: &'a mut ExactGmEngine,
    pub src: &'a Array2<Color4<u8>>,
    pub seg_map: &'a PixelMap,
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

pub(super) fn sync_state_to_nodes(vi: &mut VectorImage, state: &mut [f64]) {
    let (w, h) = (vi.width as f64, vi.height as f64);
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
        let ctx = CgCtx {
            seg_px: seg_pixel_counts,
            params,
            phase,
            opt: &params.phases[phase],
        };
        let mut buf = CgBuffers {
            state: &mut state,
            grad: &mut grad,
            dir: &mut dir,
            backup: &mut backup,
        };
        run_cg_phase(vi, ctx, &mut buf, gm_ctx.as_deref_mut());
        if params.do_puncture_corners[phase] != 0 {
            puncture_corners(vi);
        }
    }
}
