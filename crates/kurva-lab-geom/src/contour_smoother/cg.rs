//! Conjugate-gradient solver and line search for legacy `contour_smoother`.

use kurva_lab_core::{OptimizerSettings, VectorImage};

use super::priors::{find_gradient, find_potential};
use super::{ContourSmootherParams, GmContext, dot_gg, sync_state_to_nodes};

#[derive(Clone, Copy)]
pub(super) struct CgCtx<'a> {
    pub seg_px: &'a [usize],
    pub params: &'a ContourSmootherParams,
    pub phase: usize,
    pub opt: &'a OptimizerSettings,
}

pub(super) struct CgBuffers<'a> {
    pub state: &'a mut [f64],
    pub grad: &'a mut [f64],
    pub dir: &'a mut [f64],
    pub backup: &'a mut [f64],
}

struct LsState {
    cur_pot: f64,
    eps: f64,
    cg_iter: i32,
    blind_avg_step: f64,
}

pub(super) fn run_cg_phase(
    vi: &mut VectorImage,
    ctx: CgCtx<'_>,
    buf: &mut CgBuffers<'_>,
    mut gm_ctx: Option<&mut GmContext<'_>>,
) {
    let n = buf.state.len();
    if n < 2 {
        return;
    }
    let mut knock_out = 0i32;
    let cur_pot = find_potential(vi, ctx.seg_px, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
    find_gradient(
        vi,
        ctx.seg_px,
        ctx.params,
        ctx.phase,
        buf.grad,
        gm_ctx.as_deref_mut(),
    );
    let mut g_old_sq = 0.0_f64;
    for i in 0..n {
        buf.dir[i] = -buf.grad[i];
        g_old_sq += buf.grad[i] * buf.grad[i];
    }
    let mut track_pot = cur_pot;
    let mut ls = LsState {
        cur_pot,
        eps: ctx.opt.cg_max_eps,
        cg_iter: 0,
        blind_avg_step: 0.0,
    };

    for iter in 0..ctx.opt.cg_max_iter.max(0) {
        let best_pot = track_pot;
        match ctx.opt.cg_line_search_type {
            5 => {
                ls.cur_pot =
                    blind_seeing_line_search(vi, ctx, buf, &mut ls, iter, gm_ctx.as_deref_mut());
            }
            3 | 4 => {}
            _ => {
                let (_, pot) = quad_line_search(vi, ctx, buf, &mut ls, gm_ctx.as_deref_mut());
                ls.cur_pot = pot;
            }
        }

        let delta = best_pot - ls.cur_pot;
        let rel = if best_pot <= 0.0 {
            0.0
        } else {
            delta / best_pot
        };
        let (eff_rel_tol, eff_knock) = if n > 128 {
            (
                ctx.opt.cg_rel_tol.max(1e-4),
                ctx.opt.cg_knock_out_count_down.min(4),
            )
        } else {
            (ctx.opt.cg_rel_tol, ctx.opt.cg_knock_out_count_down)
        };
        if rel < eff_rel_tol || (delta >= 0.0 && delta < ctx.opt.cg_abs_tol) {
            knock_out += 1;
            if knock_out > eff_knock && iter > ctx.opt.cg_min_iter {
                break;
            }
        } else {
            knock_out = 0;
        }

        find_gradient(
            vi,
            ctx.seg_px,
            ctx.params,
            ctx.phase,
            buf.grad,
            gm_ctx.as_deref_mut(),
        );
        let g_new_sq = dot_gg(buf.grad);
        let beta = if g_old_sq.abs() < 1e-30 {
            0.0
        } else {
            g_new_sq / g_old_sq
        };
        for (d, &g) in buf.dir.iter_mut().zip(buf.grad.iter()) {
            *d = beta * *d - g;
        }
        let d_dot_g = kurva_lab_core::simd::dot_f64_slice(buf.dir, buf.grad);
        if d_dot_g >= 0.0
            || (ctx.opt.cg_iter_for_restart > 0 && iter % ctx.opt.cg_iter_for_restart == 0)
        {
            for (d, &g) in buf.dir.iter_mut().zip(buf.grad.iter()) {
                *d = -g;
            }
        }
        g_old_sq = g_new_sq;
        track_pot = best_pot.min(ls.cur_pot);
    }
}

fn blind_seeing_line_search(
    vi: &mut VectorImage,
    ctx: CgCtx<'_>,
    buf: &mut CgBuffers<'_>,
    ls: &mut LsState,
    iter: i32,
    mut gm_ctx: Option<&mut GmContext<'_>>,
) -> f64 {
    let opt = ctx.opt;
    let cycle = (opt.cg_num_blind_steps + opt.cg_num_seeing_steps).max(1);
    let pos = ls.cg_iter % cycle;
    let f_old = ls.cur_pot;
    let max_dir = buf.dir.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    if max_dir <= 1e-18 {
        return ls.cur_pot;
    }
    if pos >= opt.cg_num_seeing_steps && iter > 0 {
        buf.backup.copy_from_slice(buf.state);
        let mut h = ls.blind_avg_step;
        if opt.cg_max_step_size > 0.0 {
            let cap = opt.cg_max_step_size / max_dir;
            h = h.clamp(-cap, cap);
        }
        let step = 0.8 * h;
        for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
            *s += step * d;
        }
        sync_state_to_nodes(vi, buf.state);
        let cand_pot = find_potential(vi, ctx.seg_px, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
        if cand_pot <= f_old {
            ls.cg_iter += 1;
            return cand_pot;
        }
        buf.state.copy_from_slice(buf.backup);
        sync_state_to_nodes(vi, buf.state);
        ls.cur_pot = f_old;
        ls.cg_iter = 0;
    }
    let (prev_step, new_pot) = quad_line_search(vi, ctx, buf, ls, gm_ctx);
    if iter == 0 {
        ls.blind_avg_step = prev_step;
    } else {
        let alpha = opt.cg_blind_blend_latest;
        ls.blind_avg_step = (1.0 - alpha) * ls.blind_avg_step + alpha * prev_step;
    }
    ls.cg_iter += 1;
    new_pot
}

fn quad_line_search(
    vi: &mut VectorImage,
    ctx: CgCtx<'_>,
    buf: &mut CgBuffers<'_>,
    ls: &mut LsState,
    mut gm_ctx: Option<&mut GmContext<'_>>,
) -> (f64, f64) {
    let opt = ctx.opt;
    let saved_h = ls.eps;
    let max_dir = buf.dir.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    if max_dir <= 1e-18 {
        return (0.0, ls.cur_pot);
    }
    if opt.cg_max_step_size > 0.0 && ls.eps * max_dir > opt.cg_max_step_size {
        ls.eps = opt.cg_max_step_size / max_dir;
    }
    let mut total_step = 0.0_f64;
    let mut cur_pot = ls.cur_pot;

    for _ in 0..opt.cg_quad_line_srch_max_iter.max(1) {
        buf.backup.copy_from_slice(buf.state);
        let f0 = cur_pot;
        let h = ls.eps;
        for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
            *s += h * d;
        }
        sync_state_to_nodes(vi, buf.state);
        let f1 = find_potential(vi, ctx.seg_px, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
        for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
            *s += h * d;
        }
        sync_state_to_nodes(vi, buf.state);
        let f2 = find_potential(vi, ctx.seg_px, ctx.params, ctx.phase, gm_ctx.as_deref_mut());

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
                for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
                    *s += delta * d;
                }
                sync_state_to_nodes(vi, buf.state);
                f3 = find_potential(vi, ctx.seg_px, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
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
            buf.state.copy_from_slice(buf.backup);
            if st != 0.0 {
                for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
                    *s += st * d;
                }
            }
            sync_state_to_nodes(vi, buf.state);
            cur_pot = find_potential(vi, ctx.seg_px, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
            st
        };
        total_step += step;
        ls.eps = (h * 0.5).clamp(opt.cg_min_eps, opt.cg_max_eps);
        if f0 == 0.0 || (f0 - cur_pot) / f0 <= opt.cg_quad_line_srch_rel_tol {
            break;
        }
    }

    ls.eps = if opt.cg_use_eps_from_step != 0 {
        (total_step.abs() * opt.cg_step_fraction).clamp(opt.cg_min_eps, opt.cg_max_eps)
    } else {
        saved_h
    };
    (total_step, cur_pot)
}
