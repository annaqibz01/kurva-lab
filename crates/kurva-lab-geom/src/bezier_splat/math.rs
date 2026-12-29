//! Math, spline, and small SPD linear-solver helpers for Bezier Splatting v2.

use kurva_lab_core::{CubicBezier2, Vec2};

/// Compact-support cubic smoothstep matching `simd::splat_accum_5x5`.
#[inline]
pub(super) fn smoothstep_alpha(sd: f32, w_ang: f32, inv_tau: f32) -> f32 {
    let inv_span = 0.5_f32 * inv_tau / w_ang.max(0.25);
    let u = (0.5_f32 + sd * inv_span).clamp(0.0_f32, 1.0_f32);
    u * u * (3.0_f32 - 2.0_f32 * u)
}

#[inline]
pub(super) fn approx_control_poly_len(cp: &[Vec2<f64>; 4]) -> f64 {
    cp[1].sub(cp[0]).norm() + cp[2].sub(cp[1]).norm() + cp[3].sub(cp[2]).norm()
}

#[inline]
pub(super) fn lerp_pt(a: Vec2<f64>, b: Vec2<f64>, t: f64) -> Vec2<f64> {
    Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

#[inline]
pub(super) fn make_line_cubic(p0: Vec2<f64>, p3: Vec2<f64>) -> CubicBezier2 {
    let mut c = CubicBezier2 {
        cp: [
            p0,
            lerp_pt(p0, p3, 1.0 / 3.0),
            lerp_pt(p0, p3, 2.0 / 3.0),
            p3,
        ],
        ..CubicBezier2::default()
    };
    c.get_coefficients();
    c
}

#[inline]
pub(super) fn make_cubic(cp: [Vec2<f64>; 4]) -> CubicBezier2 {
    let mut c = CubicBezier2 {
        cp,
        ..CubicBezier2::default()
    };
    c.get_coefficients();
    c
}

#[inline]
pub(super) fn eval_cubic(cp: &[Vec2<f64>; 4], t: f64) -> Vec2<f64> {
    CubicBezier2 {
        cp: *cp,
        coeffs: [Vec2::default(); 4],
    }
    .eval(t)
}

#[inline]
pub(super) fn eval_cubic_d1(cp: &[Vec2<f64>; 4], t: f64) -> Vec2<f64> {
    CubicBezier2 {
        cp: *cp,
        coeffs: [Vec2::default(); 4],
    }
    .eval_d1(t)
}

#[inline]
pub(super) fn eval_cubic_d2(cp: &[Vec2<f64>; 4], t: f64) -> Vec2<f64> {
    CubicBezier2 {
        cp: *cp,
        coeffs: [Vec2::default(); 4],
    }
    .eval_d2(t)
}

#[inline]
pub(super) fn de_casteljau_split(
    cp: &[Vec2<f64>; 4],
    t: f64,
) -> ([Vec2<f64>; 4], [Vec2<f64>; 4], Vec2<f64>) {
    let (left, right, mid) = CubicBezier2 {
        cp: *cp,
        coeffs: [Vec2::default(); 4],
    }
    .de_casteljau_split(t);
    (left.cp, right.cp, mid)
}

#[inline]
pub(super) fn max_handle_chord_dist(cp: &[Vec2<f64>; 4]) -> f64 {
    let dx = cp[3].x - cp[0].x;
    let dy = cp[3].y - cp[0].y;
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1e-12 {
        return cp[1].sub(cp[0]).norm().max(cp[2].sub(cp[0]).norm());
    }
    let inv = 1.0 / len;
    let d1 = ((cp[1].x - cp[0].x) * dy - (cp[1].y - cp[0].y) * dx).abs() * inv;
    let d2 = ((cp[2].x - cp[0].x) * dy - (cp[2].y - cp[0].y) * dx).abs() * inv;
    d1.max(d2)
}

/// Samples a cubic into `m` polyline segments with unit **right** normals
/// `n_right = (-ty, tx) / |t|` matching screen coordinates (`+x` right, `+y` down),
/// where `right_face` lies on `d > 0` and `left_face` on `d < 0`.
pub(super) fn sample_cubic_polyline(
    cp: &[Vec2<f64>; 4],
    m: usize,
    pts: &mut Vec<Vec2<f64>>,
    normals: &mut Vec<Vec2<f64>>,
) {
    pts.clear();
    normals.clear();
    pts.reserve(m + 1);
    normals.reserve(m);
    let inv_m = 1.0 / m as f64;
    let curve = CubicBezier2 {
        cp: *cp,
        coeffs: [Vec2::default(); 4],
    };
    for j in 0..=m {
        pts.push(curve.eval(j as f64 * inv_m));
    }
    for j in 0..m {
        let tx = pts[j + 1].x - pts[j].x;
        let ty = pts[j + 1].y - pts[j].y;
        let len = (tx * tx + ty * ty).sqrt();
        if len > 1e-9 {
            let inv = 1.0 / len;
            normals.push(Vec2::new(-ty * inv, tx * inv));
        } else {
            normals.push(Vec2::new(0.0, 0.0));
        }
    }
}

#[inline]
pub(super) fn min_dist_sq_to_polyline(px: f64, py: f64, pts: &[Vec2<f64>]) -> f64 {
    let mut best = f64::INFINITY;
    for seg in pts.windows(2) {
        let ax = seg[0].x;
        let ay = seg[0].y;
        let dx = seg[1].x - ax;
        let dy = seg[1].y - ay;
        let len_sq = dx * dx + dy * dy;
        let u = if len_sq > 1e-18 {
            ((px - ax) * dx + (py - ay) * dy) / len_sq
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let ex = px - (ax + u * dx);
        let ey = py - (ay + u * dy);
        let d2 = ex * ex + ey * ey;
        if d2 < best {
            best = d2;
        }
    }
    best
}

/// Solves a symmetric positive-definite `5x5` linear system via Cholesky (`L L^T`).
/// `upper` packs the upper triangle in row-major order (15 entries).
pub(super) fn solve_spd_5x5(upper: &[f64; 15], rhs: &[f64; 5]) -> Option<[f64; 5]> {
    let mut a = [[0.0_f64; 5]; 5];
    let mut idx = 0usize;
    for (r, row) in a.iter_mut().enumerate() {
        for slot in row.iter_mut().skip(r) {
            *slot = upper[idx];
            idx += 1;
        }
    }
    for r in 0..5 {
        for c in 0..r {
            a[r][c] = a[c][r];
        }
    }

    let l = cholesky_5x5(&a)?;
    let y = forward_sub_5x5(&l, rhs);
    back_sub_5x5(&l, &y)
}

fn cholesky_5x5(a: &[[f64; 5]; 5]) -> Option<[[f64; 5]; 5]> {
    let mut l = [[0.0_f64; 5]; 5];
    for i in 0..5 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if sum <= 1e-14 || !sum.is_finite() {
                    return None;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Some(l)
}

fn forward_sub_5x5(l: &[[f64; 5]; 5], rhs: &[f64; 5]) -> [f64; 5] {
    let mut y = [0.0_f64; 5];
    for i in 0..5 {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    y
}

fn back_sub_5x5(l: &[[f64; 5]; 5], y: &[f64; 5]) -> Option<[f64; 5]> {
    let mut x = [0.0_f64; 5];
    for i in (0..5).rev() {
        let mut sum = y[i];
        for k in (i + 1)..5 {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[inline]
pub(super) fn solve_spd_2x2(h00: f64, h01: f64, h11: f64, b0: f64, b1: f64) -> Option<(f64, f64)> {
    let det = h00 * h11 - h01 * h01;
    if det <= 1e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let x0 = (h11 * b0 - h01 * b1) * inv;
    let x1 = (h00 * b1 - h01 * b0) * inv;
    if x0.is_finite() && x1.is_finite() {
        Some((x0, x1))
    } else {
        None
    }
}

/// BIC / Minimum Description Length objective over weighted narrow-band residuals.
/// Lower is better. Guards against degenerate `n_eff <= 1` and non-finite MSE.
#[inline]
pub(super) fn mdl_cost(n_eff: f64, mse: f64, k_params: f64, lambda: f64) -> f64 {
    // Variance floor corresponding to ~0.1 AA coverage quantization/model uncertainty (0.1² = 1e-2).
    const MSE_FLOOR: f64 = 1e-2;
    if n_eff <= 1.0 || !mse.is_finite() {
        return f64::INFINITY;
    }
    n_eff * (mse.max(0.0) + MSE_FLOOR).ln() + lambda * k_params * n_eff.ln()
}

/// Analytic linear pixel-box coverage approximation oriented at edge angle metric `w_ang`.
/// Models a unit `1×1` pixel footprint projected onto the curve normal: `half_w = 0.5 * w_ang`.
#[inline]
pub(super) fn box_filter_alpha(sd: f32, w_ang: f32) -> f32 {
    let half_w = 0.5_f32 * w_ang.max(1.0_f32);
    (0.5_f32 + 0.5_f32 * sd / half_w).clamp(0.0_f32, 1.0_f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdl_cost_rewards_lower_mse_and_penalizes_extra_dof() {
        let same_mse_line = mdl_cost(40.0, 0.04, 0.0, 0.5);
        let same_mse_cubic = mdl_cost(40.0, 0.04, 4.0, 0.5);
        assert!(same_mse_line < same_mse_cubic);

        let better_mse_cubic = mdl_cost(40.0, 0.01, 4.0, 0.5);
        assert!(better_mse_cubic < same_mse_line);

        assert!(mdl_cost(0.5, 0.01, 4.0, 0.5).is_infinite());
        assert!(mdl_cost(40.0, f64::NAN, 4.0, 0.5).is_infinite());
    }

    #[test]
    fn box_filter_alpha_is_centered_monotonic_and_clamped() {
        assert!((box_filter_alpha(0.0, 1.0) - 0.5).abs() < 1e-6);
        assert_eq!(box_filter_alpha(-1.0, 1.0), 0.0);
        assert_eq!(box_filter_alpha(1.0, 1.0), 1.0);
        assert!(box_filter_alpha(0.25, 1.0) > box_filter_alpha(0.0, 1.0));
        assert!(box_filter_alpha(-0.25, 1.0) < box_filter_alpha(0.0, 1.0));
    }
}
