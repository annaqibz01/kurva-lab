//! Top-down corner-to-corner Schneider recursive cubic fitting (`is_aa`)
//! with non-shrinking sample fairing, wide-window tangents, and global `G2`
//! clamped cubic spline fairing (Thomas tridiagonal solver).
//!
//! Splits each unique [`kurva_lab_core::SharedEdge`] at true sharp corners and `Line`
//! primitives, fairs the sampled polyline while pinning outer endpoints, recursively fits
//! the minimum number of G1-continuous cubics within a resolution-proportional error budget,
//! and finally upgrades multi-span smooth runs to exact `C2`/`G2` curvature continuity
//! (falling back cleanly to the `G1` Schneider fit if an overshoot guard triggers).

use kurva_lab_core::{CubicBezier2, EdgePrimitive, NodeId, Vec2, VectorGraph};

use super::BezierSplatParams;
use super::merge_pass::{fit_cubic_tangent_locked, unit_vec};

/// Maximum recursion depth for top-down splitting (up to `2^10 = 1024` spans per sub-chain).
const MAX_SPLIT_DEPTH: usize = 10;

/// Target arc-length spacing (pixels) between consecutive polyline samples.
const SAMPLE_STEP_PX: f64 = 4.0;

/// Minimum samples drawn per original cubic primitive.
const MIN_SAMPLES_PER_CUBIC: usize = 4;

/// Maximum samples drawn per original cubic primitive (bounds memory on huge spans).
const MAX_SAMPLES_PER_CUBIC: usize = 32;

/// Non-shrinking Taubin fairing weights (`1/λ + 1/μ > 0`).
const TAUBIN_LAMBDA: f64 = 0.35;
const TAUBIN_MU: f64 = -0.37;

/// Computes the resolution-proportional geometric error tolerance in pixels.
#[inline]
pub(super) fn adaptive_schneider_tol_px(
    width: usize,
    height: usize,
    params: &BezierSplatParams,
) -> f64 {
    let min_dim = width.min(height) as f64;
    (params.schneider_tol_ratio * min_dim)
        .clamp(params.schneider_min_tol_px, params.schneider_max_tol_px)
}

/// Non-shrinking inverse-chord-weighted Taubin fairing on a polyline with pinned endpoints.
fn fair_samples_taubin(pts: &mut [Vec2<f64>], iters: usize, max_disp: f64) {
    let n = pts.len();
    if n < 4 || iters == 0 || max_disp <= 0.0 {
        return;
    }
    let orig = pts.to_vec();
    let mut next = vec![Vec2::new(0.0, 0.0); n];
    let max_disp_sq = max_disp * max_disp;

    for _ in 0..iters {
        for weight in [TAUBIN_LAMBDA, TAUBIN_MU] {
            next[0] = pts[0];
            next[n - 1] = pts[n - 1];
            for i in 1..(n - 1) {
                let p0 = pts[i - 1];
                let p1 = pts[i];
                let p2 = pts[i + 1];
                let l0 = p1.sub(p0).norm();
                let l1 = p2.sub(p1).norm();
                let (lx, ly) = if l0 + l1 > 1e-9 {
                    let denom = l0 + l1;
                    (
                        (l1 * p0.x + l0 * p2.x) / denom - p1.x,
                        (l1 * p0.y + l0 * p2.y) / denom - p1.y,
                    )
                } else {
                    (0.5 * (p0.x + p2.x) - p1.x, 0.5 * (p0.y + p2.y) - p1.y)
                };
                let mut cand = Vec2::new(p1.x + weight * lx, p1.y + weight * ly);
                let dx = cand.x - orig[i].x;
                let dy = cand.y - orig[i].y;
                let d2 = dx * dx + dy * dy;
                if d2 > max_disp_sq {
                    let s = max_disp / d2.sqrt();
                    cand = Vec2::new(orig[i].x + dx * s, orig[i].y + dy * s);
                }
                next[i] = cand;
            }
            pts.copy_from_slice(&next);
        }
    }
}

/// Estimates a smooth Gaussian-weighted unit tangent at `idx` over `±half_win` samples.
///
/// Suppresses low-frequency local bumps compared to a 2-point central difference.
fn estimate_tangent_wide(pts: &[Vec2<f64>], idx: usize, half_win: usize) -> Option<Vec2<f64>> {
    let n = pts.len();
    if n < 2 || idx >= n {
        return None;
    }
    let w = half_win.max(1);
    let mut sum = Vec2::new(0.0, 0.0);
    let mut total_w = 0.0_f64;

    for k in 1..=w {
        // Gaussian weight σ = 2.0 (falls off smoothly across the window).
        let gw = (-(k as f64 * k as f64) / 8.0).exp();
        if idx >= k {
            let d = pts[idx].sub(pts[idx - k]);
            if let Some(u) = unit_vec(d) {
                sum.x += u.x * gw;
                sum.y += u.y * gw;
                total_w += gw;
            }
        }
        if idx + k < n {
            let d = pts[idx + k].sub(pts[idx]);
            if let Some(u) = unit_vec(d) {
                sum.x += u.x * gw;
                sum.y += u.y * gw;
                total_w += gw;
            }
        }
    }
    if total_w <= 0.0 {
        return None;
    }
    unit_vec(sum)
}

/// Solves a strictly diagonally dominant tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]`
/// in `O(m)` via the Thomas algorithm.
fn solve_tridiagonal(a: &[f64], b: &mut [f64], c: &[f64], d: &mut [f64]) -> bool {
    let m = b.len();
    if m == 0 {
        return true;
    }
    for i in 1..m {
        if b[i - 1].abs() <= 1e-12 || !b[i - 1].is_finite() {
            return false;
        }
        let w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    if b[m - 1].abs() <= 1e-12 || !b[m - 1].is_finite() {
        return false;
    }
    d[m - 1] /= b[m - 1];
    for i in (0..(m - 1)).rev() {
        d[i] = (d[i] - c[i] * d[i + 1]) / b[i];
        if !d[i].is_finite() {
            return false;
        }
    }
    true
}

/// Upgrades a multi-segment smooth `G1` cubic sequence to an exact chord-parameterized
/// clamped `C2`/`G2` cubic spline (continuous position, tangent, AND curvature `κ` across knots).
///
/// Falls back cleanly (leaving `curves` untouched) if any handle or deviation guard triggers.
fn apply_global_g2_spline(
    curves: &mut [CubicBezier2],
    t_start: Vec2<f64>,
    t_end: Vec2<f64>,
    tol_px: f64,
) {
    let m = curves.len();
    if m < 2 {
        return;
    }
    let mut knots: Vec<Vec2<f64>> = Vec::with_capacity(m + 1);
    knots.push(curves[0].cp[0]);
    for c in curves.iter() {
        knots.push(c.cp[3]);
    }

    let mut h: Vec<f64> = Vec::with_capacity(m);
    for k in 0..m {
        let len = knots[k + 1].sub(knots[k]).norm();
        if len <= 1e-6 || !len.is_finite() {
            return;
        }
        h.push(len);
    }

    // Solve for internal derivatives D_1 .. D_{m-1} (clamped D_0 = t_start, D_m = t_end).
    let n_int = m - 1;
    let mut a = vec![0.0_f64; n_int];
    let mut b_x = vec![0.0_f64; n_int];
    let mut c_diag = vec![0.0_f64; n_int];
    let mut rhs_x = vec![0.0_f64; n_int];
    let mut rhs_y = vec![0.0_f64; n_int];

    for idx in 0..n_int {
        let i = idx + 1;
        let h0 = h[i - 1];
        let h1 = h[i];
        let inv0 = 1.0 / h0;
        let inv1 = 1.0 / h1;
        a[idx] = inv0;
        b_x[idx] = 2.0 * (inv0 + inv1);
        c_diag[idx] = inv1;

        let s0 = inv0 * inv0;
        let s1 = inv1 * inv1;
        let dx0 = knots[i].x - knots[i - 1].x;
        let dy0 = knots[i].y - knots[i - 1].y;
        let dx1 = knots[i + 1].x - knots[i].x;
        let dy1 = knots[i + 1].y - knots[i].y;
        rhs_x[idx] = 3.0 * (dx0 * s0 + dx1 * s1);
        rhs_y[idx] = 3.0 * (dy0 * s0 + dy1 * s1);
    }

    // Move clamped outer tangents to the right-hand side.
    rhs_x[0] -= a[0] * t_start.x;
    rhs_y[0] -= a[0] * t_start.y;
    rhs_x[n_int - 1] -= c_diag[n_int - 1] * t_end.x;
    rhs_y[n_int - 1] -= c_diag[n_int - 1] * t_end.y;

    let mut b_y = b_x.clone();
    if !solve_tridiagonal(&a, &mut b_x, &c_diag, &mut rhs_x)
        || !solve_tridiagonal(&a, &mut b_y, &c_diag, &mut rhs_y)
    {
        return;
    }

    let mut derivs: Vec<Vec2<f64>> = Vec::with_capacity(m + 1);
    derivs.push(t_start);
    for idx in 0..n_int {
        derivs.push(Vec2::new(rhs_x[idx], rhs_y[idx]));
    }
    derivs.push(t_end);

    // Build candidate G2 Bezier segments and guard against overshoot.
    let mut cand: Vec<CubicBezier2> = Vec::with_capacity(m);
    let max_dev_sq = (1.5 * tol_px).max(0.5).powi(2);
    for k in 0..m {
        let p0 = knots[k];
        let p3 = knots[k + 1];
        let scale = h[k] / 3.0;
        let cp1 = Vec2::new(p0.x + derivs[k].x * scale, p0.y + derivs[k].y * scale);
        let cp2 = Vec2::new(
            p3.x - derivs[k + 1].x * scale,
            p3.y - derivs[k + 1].y * scale,
        );
        if cp1.sub(p0).norm() > h[k] * 1.5 || p3.sub(cp2).norm() > h[k] * 1.5 {
            return;
        }
        let mut c = CubicBezier2 {
            cp: [p0, cp1, cp2, p3],
            coeffs: [Vec2::new(0.0, 0.0); 4],
        };
        c.get_coefficients();
        // Verify deviation at quarter/mid/three-quarter points stays close to Schneider G1 curve.
        for t in [0.25_f64, 0.5, 0.75] {
            if c.eval(t).sub(curves[k].eval(t)).norm_sq() > max_dev_sq {
                return;
            }
        }
        cand.push(c);
    }

    curves.copy_from_slice(&cand);
}

/// Evaluates the maximum error and its sample index between `pts` and `curve` at `u`.
fn max_error_and_index(pts: &[Vec2<f64>], curve: &CubicBezier2, u: &[f64]) -> (f64, usize) {
    let n = pts.len();
    let mut max_sq = 0.0_f64;
    let mut split_idx = n / 2;
    for i in 1..(n - 1) {
        let q = curve.eval(u[i]);
        let d2 = q.sub(pts[i]).norm_sq();
        if d2 > max_sq {
            max_sq = d2;
            split_idx = i;
        }
    }
    (max_sq.sqrt(), split_idx)
}

/// Fallback single cubic matching endpoint tangents with standard `1/3` chord handles.
fn chord_fallback_cubic(
    p0: Vec2<f64>,
    p3: Vec2<f64>,
    t_start: Vec2<f64>,
    t_end: Vec2<f64>,
) -> CubicBezier2 {
    let h = (p3.sub(p0).norm() / 3.0).max(1e-3);
    let cp1 = Vec2::new(p0.x + t_start.x * h, p0.y + t_start.y * h);
    let cp2 = Vec2::new(p3.x - t_end.x * h, p3.y - t_end.y * h);
    let mut c = CubicBezier2 {
        cp: [p0, cp1, cp2, p3],
        coeffs: [Vec2::new(0.0, 0.0); 4],
    };
    c.get_coefficients();
    c
}

/// Recursively fits `pts` with exact endpoint- & tangent-locked cubics.
///
/// Every internal split shares the exact same wide-window unit tangent `t_mid` between
/// the left and right sub-curves, guaranteeing `G1 = 0.0°` continuity by construction.
fn fit_recursive(
    pts: &[Vec2<f64>],
    t_start: Vec2<f64>,
    t_end: Vec2<f64>,
    tol_px: f64,
    tan_win: usize,
    depth: usize,
    out: &mut Vec<CubicBezier2>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    if n < 4 {
        out.push(chord_fallback_cubic(pts[0], pts[n - 1], t_start, t_end));
        return;
    }

    if let Some((curve, u)) = fit_cubic_tangent_locked(pts, t_start, t_end) {
        let (max_err, split_idx) = max_error_and_index(pts, &curve, &u);
        let can_split = depth < MAX_SPLIT_DEPTH && split_idx >= 2 && split_idx + 2 < n;
        if max_err <= tol_px || !can_split {
            out.push(curve);
            return;
        }
        let t_mid = estimate_tangent_wide(pts, split_idx, tan_win)
            .or_else(|| unit_vec(pts[split_idx + 1].sub(pts[split_idx - 1])))
            .unwrap_or(t_start);
        fit_recursive(
            &pts[..=split_idx],
            t_start,
            t_mid,
            tol_px,
            tan_win,
            depth + 1,
            out,
        );
        fit_recursive(
            &pts[split_idx..],
            t_mid,
            t_end,
            tol_px,
            tan_win,
            depth + 1,
            out,
        );
    } else {
        let mid = n / 2;
        if depth < MAX_SPLIT_DEPTH && mid >= 2 && mid + 2 < n {
            let t_mid = estimate_tangent_wide(pts, mid, tan_win)
                .or_else(|| unit_vec(pts[mid + 1].sub(pts[mid - 1])))
                .unwrap_or(t_start);
            fit_recursive(
                &pts[..=mid],
                t_start,
                t_mid,
                tol_px,
                tan_win,
                depth + 1,
                out,
            );
            fit_recursive(&pts[mid..], t_mid, t_end, tol_px, tan_win, depth + 1, out);
        } else {
            out.push(chord_fallback_cubic(pts[0], pts[n - 1], t_start, t_end));
        }
    }
}

/// Refits a smooth run of cubic primitives into the minimum `G1`/`G2`-continuous sequence.
fn refit_cubic_run(
    run: &[(CubicBezier2, NodeId, NodeId)],
    tol_px: f64,
    params: &BezierSplatParams,
    out_prims: &mut Vec<EdgePrimitive>,
) {
    if run.is_empty() {
        return;
    }
    let start_node = run[0].1;
    let end_node = run[run.len() - 1].2;
    let Some(t_start) = unit_vec(run[0].0.cp[1].sub(run[0].0.cp[0]))
        .or_else(|| unit_vec(run[0].0.cp[3].sub(run[0].0.cp[0])))
    else {
        for (c, s, e) in run {
            out_prims.push(EdgePrimitive::Cubic {
                curve: *c,
                start_node: *s,
                end_node: *e,
            });
        }
        return;
    };
    let last = &run[run.len() - 1].0;
    let Some(t_end) =
        unit_vec(last.cp[3].sub(last.cp[2])).or_else(|| unit_vec(last.cp[3].sub(last.cp[0])))
    else {
        for (c, s, e) in run {
            out_prims.push(EdgePrimitive::Cubic {
                curve: *c,
                start_node: *s,
                end_node: *e,
            });
        }
        return;
    };

    // Sample all cubics in the smooth run at ~1 pt per SAMPLE_STEP_PX.
    let mut pts: Vec<Vec2<f64>> = Vec::with_capacity(run.len() * 8 + 1);
    for (ci, (c, _, _)) in run.iter().enumerate() {
        let chord = c.cp[3].sub(c.cp[0]).norm();
        let steps = ((chord / SAMPLE_STEP_PX).ceil() as usize)
            .clamp(MIN_SAMPLES_PER_CUBIC, MAX_SAMPLES_PER_CUBIC);
        let start_k = usize::from(ci > 0);
        for k in start_k..=steps {
            pts.push(c.eval(k as f64 / steps as f64));
        }
    }

    // Phase 10.1: low-pass non-shrinking fairing suppresses low-frequency ripples before fitting.
    fair_samples_taubin(&mut pts, params.schneider_fair_iters, 0.75 * tol_px);

    let mut fitted = Vec::with_capacity(run.len());
    fit_recursive(
        &pts,
        t_start,
        t_end,
        tol_px,
        params.schneider_tangent_window,
        0,
        &mut fitted,
    );

    // Phase 10.3: upgrade multi-span smooth runs to exact clamped C2/G2 continuity.
    if params.enable_global_g2 && fitted.len() >= 2 {
        apply_global_g2_spline(&mut fitted, t_start, t_end, tol_px);
    }

    for curve in fitted {
        out_prims.push(EdgePrimitive::Cubic {
            curve,
            start_node,
            end_node,
        });
    }
}

/// Top-down corner-to-corner Schneider refitting across every unique [`kurva_lab_core::SharedEdge`].
pub(super) fn refit_corner_to_corner_graph(graph: &mut VectorGraph, params: &BezierSplatParams) {
    if !params.enable_topdown_schneider {
        return;
    }
    let tol_px = adaptive_schneider_tol_px(graph.width, graph.height, params);
    let corner_cos = params.schneider_corner_cos_min;

    for edge in &mut graph.edges {
        if edge.fitted_segments.len() < 2 {
            continue;
        }
        let mut out: Vec<EdgePrimitive> = Vec::with_capacity(edge.fitted_segments.len());
        let mut run: Vec<(CubicBezier2, NodeId, NodeId)> = Vec::new();

        for prim in &edge.fitted_segments {
            match prim {
                EdgePrimitive::Line { .. } => {
                    if !run.is_empty() {
                        refit_cubic_run(&run, tol_px, params, &mut out);
                        run.clear();
                    }
                    out.push(prim.clone());
                }
                EdgePrimitive::Cubic {
                    curve,
                    start_node,
                    end_node,
                } => {
                    if let Some((prev, _, _)) = run.last() {
                        let u1 = unit_vec(prev.cp[3].sub(prev.cp[2]));
                        let u2 = unit_vec(curve.cp[1].sub(curve.cp[0]));
                        let is_corner = match (u1, u2) {
                            (Some(a), Some(b)) => a.dot(b) < corner_cos,
                            _ => true,
                        };
                        if is_corner {
                            refit_cubic_run(&run, tol_px, params, &mut out);
                            run.clear();
                        }
                    }
                    run.push((*curve, *start_node, *end_node));
                }
            }
        }
        if !run.is_empty() {
            refit_cubic_run(&run, tol_px, params, &mut out);
        }
        edge.fitted_segments = out;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{EdgeId, HalfEdgeId, SharedEdge};

    fn make_cubic(cp: [Vec2<f64>; 4]) -> CubicBezier2 {
        let mut c = CubicBezier2 {
            cp,
            coeffs: [Vec2::new(0.0, 0.0); 4],
        };
        c.get_coefficients();
        c
    }

    fn make_graph(w: usize, h: usize, prims: Vec<EdgePrimitive>) -> VectorGraph {
        VectorGraph {
            width: w,
            height: h,
            nodes: Vec::new(),
            edges: vec![SharedEdge {
                id: EdgeId(0),
                start_node: NodeId(0),
                end_node: NodeId(1),
                nodes: vec![NodeId(0), NodeId(1)],
                step_lengths: vec![1, 1],
                right_face: 0,
                left_face: 1,
                half_edges: [HalfEdgeId(0), HalfEdgeId(1)],
                fitted_segments: prims,
                is_border: false,
                is_closed_loop: false,
                corner_flags: Vec::new(),
            }],
            half_edges: Vec::new(),
            face_loops: Vec::new(),
            face_parent: Vec::new(),
            face_children: Vec::new(),
            face_pixel_counts: Vec::new(),
        }
    }

    fn signed_curvature(c: &CubicBezier2, t: f64) -> f64 {
        let d1 = c.eval_d1(t);
        let d2 = c.eval_d2(t);
        let cross = d1.x * d2.y - d1.y * d2.x;
        let denom = d1.norm_sq().powf(1.5).max(1e-12);
        cross / denom
    }

    #[test]
    fn resolution_tolerance_scales_and_clamps() {
        let p = BezierSplatParams::default();
        assert!((adaptive_schneider_tol_px(128, 128, &p) - 0.35).abs() < 1e-9);
        assert!((adaptive_schneider_tol_px(1024, 1024, &p) - 0.4096).abs() < 1e-9);
        assert!((adaptive_schneider_tol_px(2000, 2000, &p) - 0.80).abs() < 1e-9);
        assert!((adaptive_schneider_tol_px(8000, 8000, &p) - 1.00).abs() < 1e-9);
    }

    #[test]
    fn quarter_circle_fits_in_one_cubic_under_tol() {
        let r = 200.0_f64;
        let k = 0.552_284_749_8 * r;
        let arc = make_cubic([
            Vec2::new(r, 0.0),
            Vec2::new(r, k),
            Vec2::new(k, r),
            Vec2::new(0.0, r),
        ]);
        let (a, b, _) = arc.de_casteljau_split(0.5);
        let (a1, a2, _) = a.de_casteljau_split(0.5);
        let (b1, b2, _) = b.de_casteljau_split(0.5);
        let mut g = make_graph(
            2000,
            2000,
            vec![a1, a2, b1, b2]
                .into_iter()
                .map(|curve| EdgePrimitive::Cubic {
                    curve,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                })
                .collect(),
        );
        refit_corner_to_corner_graph(&mut g, &BezierSplatParams::default());
        assert_eq!(g.edges[0].fitted_segments.len(), 1);
    }

    #[test]
    fn sharp_l_corner_preserves_corner_split() {
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(40.0, 0.0),
            Vec2::new(60.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(60.0, 0.0),
            Vec2::new(60.0, 20.0),
            Vec2::new(60.0, 40.0),
            Vec2::new(60.0, 60.0),
        ]);
        let mut g = make_graph(
            2000,
            2000,
            vec![
                EdgePrimitive::Cubic {
                    curve: c1,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                },
                EdgePrimitive::Cubic {
                    curve: c2,
                    start_node: NodeId(1),
                    end_node: NodeId(2),
                },
            ],
        );
        refit_corner_to_corner_graph(&mut g, &BezierSplatParams::default());
        assert_eq!(g.edges[0].fitted_segments.len(), 2);
    }

    #[test]
    fn internal_splits_are_strictly_g1() {
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(30.0, 90.0),
            Vec2::new(60.0, 90.0),
            Vec2::new(90.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(90.0, 0.0),
            Vec2::new(120.0, -90.0),
            Vec2::new(150.0, -90.0),
            Vec2::new(180.0, 0.0),
        ]);
        let mut g = make_graph(
            512,
            512,
            vec![
                EdgePrimitive::Cubic {
                    curve: c1,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                },
                EdgePrimitive::Cubic {
                    curve: c2,
                    start_node: NodeId(1),
                    end_node: NodeId(2),
                },
            ],
        );
        refit_corner_to_corner_graph(&mut g, &BezierSplatParams::default());
        let prims = &g.edges[0].fitted_segments;
        assert!(prims.len() >= 2);
        for pair in prims.windows(2) {
            if let (EdgePrimitive::Cubic { curve: a, .. }, EdgePrimitive::Cubic { curve: b, .. }) =
                (&pair[0], &pair[1])
            {
                let u1 = unit_vec(a.cp[3].sub(a.cp[2])).unwrap();
                let u2 = unit_vec(b.cp[1].sub(b.cp[0])).unwrap();
                let ang = u1.dot(u2).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(ang < 0.01, "expected strict G1 split, got {ang} deg");
            }
        }
    }

    #[test]
    fn taubin_fairing_reduces_ripple_and_pins_endpoints() {
        let mut pts: Vec<Vec2<f64>> = (0..25)
            .map(|i| {
                let x = i as f64 * 4.0;
                let y = if i == 0 || i == 24 {
                    0.0
                } else {
                    0.5 * (i as f64 * std::f64::consts::PI * 0.5).sin()
                };
                Vec2::new(x, y)
            })
            .collect();
        let before_rms = (pts.iter().map(|p| p.y * p.y).sum::<f64>() / pts.len() as f64).sqrt();
        let p0 = pts[0];
        let pn = pts[pts.len() - 1];
        fair_samples_taubin(&mut pts, 6, 0.75);
        let after_rms = (pts.iter().map(|p| p.y * p.y).sum::<f64>() / pts.len() as f64).sqrt();
        assert_eq!(pts[0], p0);
        assert_eq!(pts[pts.len() - 1], pn);
        assert!(
            after_rms <= before_rms * 0.5,
            "expected ripple RMS reduced >= 50%, got {before_rms} -> {after_rms}"
        );
    }

    #[test]
    fn wide_tangent_ignores_single_sample_bump() {
        let mut pts: Vec<Vec2<f64>> = (0..11).map(|i| Vec2::new(i as f64 * 4.0, 0.0)).collect();
        pts[5].y = 1.5; // single localized bump
        let t = estimate_tangent_wide(&pts, 5, 4).unwrap();
        let ang_deg = t.y.abs().atan2(t.x.abs()).to_degrees();
        assert!(ang_deg < 3.0, "expected < 3 deg, got {ang_deg}");
    }

    #[test]
    fn global_g2_spline_matches_curvature_across_knots() {
        let arc = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 35.0),
            Vec2::new(80.0, 35.0),
            Vec2::new(100.0, 0.0),
        ]);
        let (l, r, _) = arc.de_casteljau_split(0.5);
        let (c0, c1, _) = l.de_casteljau_split(0.5);
        let (c2, c3, _) = r.de_casteljau_split(0.5);
        let mut curves = vec![c0, c1, c2, c3];
        let t_start = unit_vec(curves[0].cp[1].sub(curves[0].cp[0])).unwrap();
        let t_end = unit_vec(curves[3].cp[3].sub(curves[3].cp[2])).unwrap();
        apply_global_g2_spline(&mut curves, t_start, t_end, 10.0);
        for pair in curves.windows(2) {
            let k1 = signed_curvature(&pair[0], 1.0);
            let k2 = signed_curvature(&pair[1], 0.0);
            assert!(
                (k1 - k2).abs() < 1e-3,
                "expected G2 curvature match, got {k1} vs {k2}"
            );
        }
    }

    #[test]
    fn global_g2_keeps_outer_endpoints_watertight() {
        let c0 = make_cubic([
            Vec2::new(5.0, 7.0),
            Vec2::new(15.0, 20.0),
            Vec2::new(35.0, 20.0),
            Vec2::new(45.0, 7.0),
        ]);
        let c1 = make_cubic([
            Vec2::new(45.0, 7.0),
            Vec2::new(55.0, -5.0),
            Vec2::new(75.0, -5.0),
            Vec2::new(85.0, 7.0),
        ]);
        let mut curves = vec![c0, c1];
        let t_start = unit_vec(c0.cp[1].sub(c0.cp[0])).unwrap();
        let t_end = unit_vec(c1.cp[3].sub(c1.cp[2])).unwrap();
        apply_global_g2_spline(&mut curves, t_start, t_end, 10.0);
        assert_eq!(curves[0].cp[0], c0.cp[0]);
        assert_eq!(curves[1].cp[3], c1.cp[3]);
    }
}
