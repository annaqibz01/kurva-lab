//! 5x5 Levenberg-Marquardt solver over `(cp[1], cp[2], tau)`.

use kurva_lab_core::{Vec2, simd};

use crate::geom_util::clamp_radial;

use super::BezierSplatParams;
use super::band::{BandSamples, SplatScratch, project_band_to_cubic};
use super::math::{approx_control_poly_len, smoothstep_alpha, solve_spd_5x5};

#[derive(Clone, Copy)]
pub(super) struct LmCtx<'a> {
    pub init_cp: [Vec2<f64>; 4],
    pub init_tau: f64,
    pub max_iters: usize,
    pub band: &'a BandSamples,
    pub params: &'a BezierSplatParams,
}

#[derive(Clone, Copy)]
pub(super) struct LmOutcome {
    pub cp: [Vec2<f64>; 4],
    pub tau: f64,
    pub init_data_mse: f64,
    pub final_data_mse: f64,
    pub weight_sum: f64,
    pub worst_t: f64,
    pub improved: bool,
}

fn eval_reg_and_add(
    eq: &mut simd::SplatNormalEq5,
    ctx: LmCtx<'_>,
    cp: &[Vec2<f64>; 4],
    tau: f64,
    add_grad: bool,
) {
    let r1x = cp[1].x - ctx.init_cp[1].x;
    let r1y = cp[1].y - ctx.init_cp[1].y;
    let r2x = cp[2].x - ctx.init_cp[2].x;
    let r2y = cp[2].y - ctx.init_cp[2].y;
    let rt = tau - ctx.init_tau;
    let rw = ctx.params.reg_weight;
    let tw = ctx.params.tau_reg_weight;
    eq.energy += rw * (r1x * r1x + r1y * r1y + r2x * r2x + r2y * r2y) + tw * rt * rt;
    if add_grad {
        eq.jtj[0] += rw;
        eq.jtj[5] += rw;
        eq.jtj[9] += rw;
        eq.jtj[12] += rw;
        eq.jtj[14] += tw;
        eq.jtr[0] += rw * r1x;
        eq.jtr[1] += rw * r1y;
        eq.jtr[2] += rw * r2x;
        eq.jtr[3] += rw * r2y;
        eq.jtr[4] += tw * rt;
    }
}

fn compute_data_stats(band: &BandSamples, scratch: &SplatScratch, inv_tau: f32) -> (f64, f64, f64) {
    let mut err_sum = 0.0_f64;
    let mut wt_sum = 0.0_f64;
    let mut worst_e = -1.0_f64;
    let mut worst_t = 0.5_f64;
    for i in 0..band.t_tgt.len() {
        let alpha = smoothstep_alpha(scratch.sd[i], scratch.w_ang[i], inv_tau);
        let r = (alpha - band.t_tgt[i]) as f64;
        let w = band.wt[i] as f64;
        let we = w * r * r;
        err_sum += we;
        wt_sum += w;
        if we > worst_e {
            worst_e = we;
            worst_t = scratch.t_star[i];
        }
    }
    let mse = if wt_sum > 1e-9 { err_sum / wt_sum } else { 0.0 };
    (mse, wt_sum, worst_t)
}

struct LmState {
    cp: [Vec2<f64>; 4],
    tau: f64,
    total_e: f64,
    m: usize,
    mu: f64,
}

fn lm_try_step(
    ctx: LmCtx<'_>,
    eq: &simd::SplatNormalEq5,
    state: &mut LmState,
    scratch: &mut SplatScratch,
) -> Option<f64> {
    const DIAG_IDX: [usize; 5] = [0, 5, 9, 12, 14];
    for _ in 0..3 {
        let mut h = eq.jtj;
        for &di in &DIAG_IDX {
            h[di] += state.mu * h[di].max(1e-4);
        }
        let rhs = [-eq.jtr[0], -eq.jtr[1], -eq.jtr[2], -eq.jtr[3], -eq.jtr[4]];
        let Some(step) = solve_spd_5x5(&h, &rhs) else {
            state.mu *= 10.0;
            continue;
        };
        let cand1 = clamp_radial(
            Vec2::new(state.cp[1].x + step[0], state.cp[1].y + step[1]),
            ctx.init_cp[1],
            ctx.params.max_disp,
        );
        let cand2 = clamp_radial(
            Vec2::new(state.cp[2].x + step[2], state.cp[2].y + step[3]),
            ctx.init_cp[2],
            ctx.params.max_disp,
        );
        let cand_tau = (state.tau + step[4]).clamp(ctx.params.min_tau, ctx.params.max_tau);
        let cand_cp = [state.cp[0], cand1, cand2, state.cp[3]];

        project_band_to_cubic(
            &cand_cp,
            state.m,
            ctx.band,
            ctx.params.band_radius,
            false,
            scratch,
        );
        let mut cand_eq =
            simd::splat_accum_5x5(scratch.soa_view(ctx.band), (1.0 / cand_tau) as f32, false);
        eval_reg_and_add(&mut cand_eq, ctx, &cand_cp, cand_tau, false);

        if cand_eq.energy < state.total_e - 1e-6 {
            let max_step_px = cand1
                .sub(state.cp[1])
                .norm()
                .max(cand2.sub(state.cp[2]).norm());
            state.cp = cand_cp;
            state.tau = cand_tau;
            state.total_e = cand_eq.energy;
            state.mu = (state.mu * 0.3).max(1e-6);
            return Some(max_step_px);
        }
        state.mu *= 4.0;
    }
    None
}

pub(super) fn run_lm_5x5_on_band(ctx: LmCtx<'_>, scratch: &mut SplatScratch) -> LmOutcome {
    let init_tau = ctx.init_tau.clamp(ctx.params.min_tau, ctx.params.max_tau);
    let m = (approx_control_poly_len(&ctx.init_cp).ceil() as usize).clamp(8, 32);

    project_band_to_cubic(
        &ctx.init_cp,
        m,
        ctx.band,
        ctx.params.band_radius,
        true,
        scratch,
    );
    let mut eq = simd::splat_accum_5x5(scratch.soa_view(ctx.band), (1.0 / init_tau) as f32, true);
    let (init_data_mse, weight_sum, _) =
        compute_data_stats(ctx.band, scratch, (1.0 / init_tau) as f32);
    eval_reg_and_add(&mut eq, ctx, &ctx.init_cp, init_tau, true);
    let init_total_e = eq.energy;
    let mut state = LmState {
        cp: ctx.init_cp,
        tau: init_tau,
        total_e: init_total_e,
        m,
        mu: 1e-3,
    };

    for iter in 0..ctx.max_iters {
        let Some(max_step_px) = lm_try_step(ctx, &eq, &mut state, scratch) else {
            break;
        };
        if max_step_px < ctx.params.stop_step_px || iter + 1 >= ctx.max_iters {
            break;
        }
        project_band_to_cubic(
            &state.cp,
            state.m,
            ctx.band,
            ctx.params.band_radius,
            false,
            scratch,
        );
        eq = simd::splat_accum_5x5(scratch.soa_view(ctx.band), (1.0 / state.tau) as f32, true);
        eval_reg_and_add(&mut eq, ctx, &state.cp, state.tau, true);
    }

    let improved = state.total_e < init_total_e - 1e-6;
    let out_cp = if improved { state.cp } else { ctx.init_cp };
    let out_tau = if improved { state.tau } else { ctx.init_tau };
    project_band_to_cubic(
        &out_cp,
        state.m,
        ctx.band,
        ctx.params.band_radius,
        true,
        scratch,
    );
    let (final_data_mse, _, worst_t) =
        compute_data_stats(ctx.band, scratch, (1.0 / out_tau) as f32);

    LmOutcome {
        cp: out_cp,
        tau: out_tau,
        init_data_mse,
        final_data_mse,
        weight_sum,
        worst_t,
        improved,
    }
}
