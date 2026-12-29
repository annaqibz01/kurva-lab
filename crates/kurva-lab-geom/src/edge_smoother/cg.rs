//! Conjugate-gradient solver and area-inversion-guarded line search.

use kurva_lab_core::{OptimizerSettings, VectorGraph, VectorImage};

use crate::contour_smoother::{ContourSmootherParams, dot_gg};

use super::priors::{GmCtx, find_gradient_graph, find_potential_graph};
use super::{has_area_inversion_fast, sync_state_to_graph};

pub(super) struct CgBuffers<'a> {
    pub init_areas: &'a [f64],
    pub area_buf: &'a mut [f64],
    pub state: &'a mut [f64],
    pub grad: &'a mut [f64],
    pub dir: &'a mut [f64],
    pub backup: &'a mut [f64],
}

#[derive(Clone, Copy)]
pub(super) struct CgPhaseCtx<'a> {
    pub params: &'a ContourSmootherParams,
    pub phase: usize,
    pub opt: &'a OptimizerSettings,
}

struct LineSearchState {
    cur_pot: f64,
    eps: f64,
    cg_iter: i32,
    blind_avg_step: f64,
}

pub(super) fn run_cg_phase_graph(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    ctx: CgPhaseCtx<'_>,
    buf: &mut CgBuffers<'_>,
    mut gm_ctx: Option<&mut GmCtx<'_>>,
) {
    let n = buf.state.len();
    if n < 2 {
        return;
    }
    let mut knock_out = 0i32;
    let cur_pot = find_potential_graph(graph, vi, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
    find_gradient_graph(
        graph,
        vi,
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
    let mut ls = LineSearchState {
        cur_pot,
        eps: ctx.opt.cg_max_eps,
        cg_iter: 0,
        blind_avg_step: 0.0,
    };

    for iter in 0..ctx.opt.cg_max_iter.max(0) {
        let best_pot = track_pot;
        match ctx.opt.cg_line_search_type {
            5 => {
                ls.cur_pot = blind_seeing_line_search_graph(
                    graph,
                    vi,
                    ctx,
                    buf,
                    &mut ls,
                    iter,
                    gm_ctx.as_deref_mut(),
                );
            }
            3 | 4 => {}
            _ => {
                let (_, pot) =
                    guarded_line_search(graph, vi, ctx, buf, &mut ls, gm_ctx.as_deref_mut());
                ls.cur_pot = pot;
            }
        }

        if should_stop_cg(best_pot, ls.cur_pot, n, iter, ctx.opt, &mut knock_out) {
            break;
        }
        find_gradient_graph(
            graph,
            vi,
            ctx.params,
            ctx.phase,
            buf.grad,
            gm_ctx.as_deref_mut(),
        );
        g_old_sq = update_cg_direction(buf.dir, buf.grad, g_old_sq, iter, ctx.opt);
        track_pot = best_pot.min(ls.cur_pot);
    }
}

fn should_stop_cg(
    best_pot: f64,
    cur_pot: f64,
    n: usize,
    iter: i32,
    opt: &OptimizerSettings,
    knock_out: &mut i32,
) -> bool {
    let delta = best_pot - cur_pot;
    let rel = if best_pot <= 0.0 {
        0.0
    } else {
        delta / best_pot
    };
    let (eff_rel_tol, eff_knock, eff_min_iter) = if n > 128 {
        (
            opt.cg_rel_tol.max(1e-4),
            opt.cg_knock_out_count_down.min(4),
            opt.cg_min_iter.min(10),
        )
    } else {
        (opt.cg_rel_tol, opt.cg_knock_out_count_down, opt.cg_min_iter)
    };
    if rel < eff_rel_tol || (delta >= 0.0 && delta < opt.cg_abs_tol) {
        *knock_out += 1;
        *knock_out > eff_knock && iter >= eff_min_iter
    } else {
        *knock_out = 0;
        false
    }
}

fn update_cg_direction(
    dir: &mut [f64],
    grad: &[f64],
    g_old_sq: f64,
    iter: i32,
    opt: &OptimizerSettings,
) -> f64 {
    let g_new_sq = dot_gg(grad);
    let beta = if g_old_sq.abs() < 1e-30 {
        0.0
    } else {
        g_new_sq / g_old_sq
    };
    for (d, &g) in dir.iter_mut().zip(grad.iter()) {
        *d = beta * *d - g;
    }
    let d_dot_g = kurva_lab_core::simd::dot_f64_slice(dir, grad);
    if d_dot_g >= 0.0 || (opt.cg_iter_for_restart > 0 && iter % opt.cg_iter_for_restart == 0) {
        for (d, &g) in dir.iter_mut().zip(grad.iter()) {
            *d = -g;
        }
    }
    g_new_sq
}

fn blind_seeing_line_search_graph(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    ctx: CgPhaseCtx<'_>,
    buf: &mut CgBuffers<'_>,
    ls: &mut LineSearchState,
    iter: i32,
    mut gm_ctx: Option<&mut GmCtx<'_>>,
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
        sync_state_to_graph(graph, buf.state);
        if !has_area_inversion_fast(graph, buf.init_areas, buf.area_buf) {
            let cand_pot =
                find_potential_graph(graph, vi, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
            if cand_pot <= f_old {
                ls.cg_iter += 1;
                return cand_pot;
            }
        }
        buf.state.copy_from_slice(buf.backup);
        sync_state_to_graph(graph, buf.state);
        ls.cur_pot = f_old;
        ls.cg_iter = 0;
    }
    let (prev_step, new_pot) = guarded_line_search(graph, vi, ctx, buf, ls, gm_ctx);
    if iter == 0 {
        ls.blind_avg_step = prev_step;
    } else {
        let alpha = opt.cg_blind_blend_latest;
        ls.blind_avg_step = (1.0 - alpha) * ls.blind_avg_step + alpha * prev_step;
    }
    ls.cg_iter += 1;
    new_pot
}

struct QuadProbe {
    h: f64,
    f0: f64,
    max_dir: f64,
}

fn try_quad_step(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    ctx: CgPhaseCtx<'_>,
    buf: &mut CgBuffers<'_>,
    probe: QuadProbe,
    gm_ctx: &mut Option<&mut GmCtx<'_>>,
) -> (f64, f64, bool) {
    let QuadProbe { h, f0, max_dir } = probe;
    for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
        *s += h * d;
    }
    sync_state_to_graph(graph, buf.state);
    let f1 = find_potential_graph(graph, vi, ctx.params, ctx.phase, gm_ctx.as_deref_mut());

    for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
        *s += h * d;
    }
    sync_state_to_graph(graph, buf.state);
    let f2 = find_potential_graph(graph, vi, ctx.params, ctx.phase, gm_ctx.as_deref_mut());

    let a = ((f2 - (f1 + f1)) + f0) / (h * (h + h));
    let mut delta = 0.0;
    let mut f3 = f0 + 1.0;
    let mut evaluated_f3 = false;
    if a > 0.0 {
        delta = -((f2 - f0) / (h + h) + h * (a + a)) / (a + a);
        if ctx.opt.cg_max_step_size > 0.0 {
            let cap = ctx.opt.cg_max_step_size / max_dir;
            delta = delta.clamp(-cap, cap);
        }
        if delta != 0.0 {
            for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
                *s += delta * d;
            }
            sync_state_to_graph(graph, buf.state);
            f3 = find_potential_graph(graph, vi, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
            evaluated_f3 = true;
        }
    }

    let (mut best_pot, mut best_step, mut state_matches_best) = (f0, 0.0, false);
    if f1 < best_pot {
        best_pot = f1;
        best_step = h;
    }
    if f2 < best_pot {
        best_pot = f2;
        best_step = 2.0 * h;
        state_matches_best = !evaluated_f3;
    }
    if f3 < best_pot {
        best_pot = f3;
        best_step = 2.0 * h + delta;
        state_matches_best = true;
    }
    (best_step, best_pot, state_matches_best)
}

fn backtrack_inversion(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    ctx: CgPhaseCtx<'_>,
    buf: &mut CgBuffers<'_>,
    best_step: f64,
    f0: f64,
    gm_ctx: &mut Option<&mut GmCtx<'_>>,
) -> (f64, f64) {
    let mut try_step = best_step * 0.5;
    for _ in 0..4 {
        buf.state.copy_from_slice(buf.backup);
        for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
            *s += try_step * d;
        }
        sync_state_to_graph(graph, buf.state);
        if !has_area_inversion_fast(graph, buf.init_areas, buf.area_buf) {
            let cand_pot =
                find_potential_graph(graph, vi, ctx.params, ctx.phase, gm_ctx.as_deref_mut());
            if cand_pot <= f0 {
                return (try_step, cand_pot);
            }
        }
        try_step *= 0.5;
    }
    (0.0, f0)
}

/// Quadratic line search with explicit **fold-over / area-inversion guard**.
fn guarded_line_search(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    ctx: CgPhaseCtx<'_>,
    buf: &mut CgBuffers<'_>,
    ls: &mut LineSearchState,
    mut gm_ctx: Option<&mut GmCtx<'_>>,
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
        let (best_step, best_pot, state_matches_best) = try_quad_step(
            graph,
            vi,
            ctx,
            buf,
            QuadProbe { h, f0, max_dir },
            &mut gm_ctx,
        );
        if best_step == 0.0 {
            buf.state.copy_from_slice(buf.backup);
            sync_state_to_graph(graph, buf.state);
            cur_pot = f0;
            ls.eps = (h * 0.5).clamp(opt.cg_min_eps, opt.cg_max_eps);
            break;
        }
        if !state_matches_best {
            buf.state.copy_from_slice(buf.backup);
            for (s, &d) in buf.state.iter_mut().zip(buf.dir.iter()) {
                *s += best_step * d;
            }
            sync_state_to_graph(graph, buf.state);
        }

        let (accepted_step, accepted_pot) =
            if !has_area_inversion_fast(graph, buf.init_areas, buf.area_buf) {
                (best_step, best_pot)
            } else {
                backtrack_inversion(graph, vi, ctx, buf, best_step, f0, &mut gm_ctx)
            };
        if accepted_step == 0.0 {
            buf.state.copy_from_slice(buf.backup);
            sync_state_to_graph(graph, buf.state);
            cur_pot = f0;
            ls.eps = (h * 0.5).clamp(opt.cg_min_eps, opt.cg_max_eps);
            break;
        }
        cur_pot = accepted_pot;
        total_step += accepted_step;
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
