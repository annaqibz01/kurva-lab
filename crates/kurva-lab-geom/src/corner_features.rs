//! Shared `clean_v2` geometric corner feature extractor and first-principles rule (M4).
//!
//! All 14 features are strictly finite, invariant to translation and rotation, and
//! invariant to window reversal (`wp[0..7]` vs `wp[6..=0]`).

use kurva_lab_core::Vec2;

/// Minimum edge length below which a tangent or chord vector is treated as degenerate `(0, 0)`.
const MIN_EDGE_LEN: f64 = 1e-9;

/// Minimum denominator for scale-normalized ratios to prevent division by zero.
const MIN_DENOM: f64 = 1e-6;

/// Frozen `CornerFeaturesV2` schema (14 features) for both open-source rules and future ONNX M4.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CornerFeaturesV2 {
    pub a_center: f64,
    pub a_flank_sum: f64,
    pub a_inner_sum: f64,
    pub a_outer_max: f64,
    pub a_flank_max: f64,
    pub a_flank_min: f64,
    pub a_peak_margin: f64,
    pub is_peak: f64,
    pub chord2_energy: f64,
    pub chord3_energy: f64,
    pub apex_chord_ratio: f64,
    pub same_sign_inner: f64,
    pub len_ratio_center: f64,
    pub log_mean_len: f64,
}

#[inline]
fn unit_vec(v: Vec2<f64>) -> (Vec2<f64>, f64) {
    let len = v.norm();
    if len > MIN_EDGE_LEN && len.is_finite() {
        (v.scale(1.0 / len), len)
    } else {
        (Vec2::new(0.0, 0.0), 0.0)
    }
}

#[inline]
fn turning_energy(u0: Vec2<f64>, u1: Vec2<f64>) -> f64 {
    if u0.norm_sq() == 0.0 || u1.norm_sq() == 0.0 {
        return 0.0;
    }
    (2.0 - 2.0 * u0.dot(u1)).clamp(0.0, 4.0)
}

#[inline]
fn turning_angle(u0: Vec2<f64>, u1: Vec2<f64>) -> f64 {
    if u0.norm_sq() == 0.0 || u1.norm_sq() == 0.0 {
        return 0.0;
    }
    let cross = u0.x * u1.y - u0.y * u1.x;
    let dot = u0.dot(u1);
    cross.atan2(dot)
}

#[inline]
fn sign_nz(x: f64) -> i32 {
    if x > 1e-6 {
        1
    } else if x < -1e-6 {
        -1
    } else {
        0
    }
}

/// Extracts the 14 strictly finite, reversal-symmetric `CornerFeaturesV2` values for `wp[3]`.
pub fn extract_corner_features_v2(wp: &[Vec2<f64>; 7]) -> CornerFeaturesV2 {
    let mut u = [Vec2::new(0.0, 0.0); 6];
    let mut l = [0.0_f64; 6];
    for i in 0..6 {
        let (ui, li) = unit_vec(wp[i + 1].sub(wp[i]));
        u[i] = ui;
        l[i] = li;
    }

    let mut a = [0.0_f64; 5];
    let mut theta = [0.0_f64; 5];
    for i in 0..5 {
        a[i] = turning_energy(u[i], u[i + 1]);
        theta[i] = turning_angle(u[i], u[i + 1]);
    }

    // Canonical flank orientation guarantees exact traversal-reversal symmetry.
    let (ts_in, tc, to_in) = if a[1] <= a[3] {
        (theta[1], theta[2], theta[3])
    } else {
        (-theta[3], -theta[2], -theta[1])
    };

    let a_center = a[2];
    let a_flank_sum = a[0] + a[1] + a[3] + a[4];
    let a_inner_sum = a[1] + a[3];
    let a_outer_max = a[0].max(a[4]);
    let a_flank_max = a[0].max(a[1]).max(a[3]).max(a[4]);
    let a_flank_min = a[0].min(a[1]).min(a[3]).min(a[4]);
    let a_peak_margin = a_center - a_flank_max;
    let is_peak = if a_center >= a_flank_max { 1.0 } else { 0.0 };

    let (u2_in, _) = unit_vec(wp[3].sub(wp[1]));
    let (u2_out, _) = unit_vec(wp[5].sub(wp[3]));
    let chord2_energy = turning_energy(u2_in, u2_out);

    let (u3_in, _) = unit_vec(wp[3].sub(wp[0]));
    let (u3_out, _) = unit_vec(wp[6].sub(wp[3]));
    let chord3_energy = turning_energy(u3_in, u3_out);

    let chord = wp[6].sub(wp[0]);
    let chord_len = chord.norm();
    let apex_chord_ratio = if chord_len > MIN_DENOM {
        let rel = wp[3].sub(wp[0]);
        let perp = (rel.x * chord.y - rel.y * chord.x).abs() / chord_len;
        (perp / chord_len).clamp(0.0, 10.0)
    } else {
        0.0
    };

    let sc = sign_nz(tc);
    let same_sign_inner = if sc != 0 && sign_nz(ts_in) == sc && sign_nz(to_in) == sc {
        1.0
    } else {
        0.0
    };

    let len_ratio_center = l[2].min(l[3]) / l[2].max(l[3]).max(MIN_DENOM);
    let mean_len: f64 = l.iter().sum::<f64>() / 6.0;
    let log_mean_len = (1.0 + mean_len.max(0.0)).ln();

    CornerFeaturesV2 {
        a_center,
        a_flank_sum,
        a_inner_sum,
        a_outer_max,
        a_flank_max,
        a_flank_min,
        a_peak_margin,
        is_peak,
        chord2_energy,
        chord3_energy,
        apex_chord_ratio,
        same_sign_inner,
        len_ratio_center,
        log_mean_len,
    }
}

/// Pure first-principles geometric corner detector (`clean_v2` M4).
///
/// Punctures genuine sharp corners (L-corners, glyph serifs, acute reversals) while rejecting
/// flat edges, gentle arcs, and smooth small circles.
pub fn is_sharp_corner_v2(f: &CornerFeaturesV2) -> bool {
    // 1. Acute reversal or extreme kink (>= ~110° turn: a = 2 - 2 cos(110°) ≈ 2.68).
    if f.a_center >= 2.60 {
        return f.is_peak >= 0.5 || f.a_peak_margin >= -0.35;
    }

    // 2. Reject flat edges and gentle arcs (< ~38° turn: a ≈ 0.42).
    if f.a_center < 0.42 {
        return false;
    }

    // 3. Moderate-to-sharp corner candidate must be a strict local curvature peak.
    if f.is_peak < 0.5 || f.a_peak_margin < 0.12 {
        return false;
    }

    // 4. Reject smooth circular arcs & uniform curves where turning energy spreads across flanks.
    let flank_quiet = f.a_flank_sum < 0.55 && f.a_flank_min < 0.08;
    let sharp_vs_flanks = f.a_center >= 1.8 * f.a_flank_max.max(0.05);

    // 5. Multi-scale chord confirmation at ±2/±3 steps plus triangular apex ratio.
    let chord_confirmed =
        f.chord2_energy >= 0.35 && f.chord3_energy >= 0.25 && f.apex_chord_ratio >= 0.12;

    // 6. Strong right-angle shortcut (e.g. tight glyph serifs with short flanks).
    let strong_right_angle = f.a_center >= 1.25 && f.a_flank_max < 0.45 && f.chord2_energy >= 0.70;

    strong_right_angle || (flank_quiet && sharp_vs_flanks && chord_confirmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform(wp: &[Vec2<f64>; 7], tx: f64, ty: f64, angle: f64) -> [Vec2<f64>; 7] {
        let (s, c) = angle.sin_cos();
        let mut out = [Vec2::new(0.0, 0.0); 7];
        for (dst, &p) in out.iter_mut().zip(wp.iter()) {
            *dst = Vec2::new(p.x * c - p.y * s + tx, p.x * s + p.y * c + ty);
        }
        out
    }

    fn reverse_window(wp: &[Vec2<f64>; 7]) -> [Vec2<f64>; 7] {
        let mut out = [Vec2::new(0.0, 0.0); 7];
        for i in 0..7 {
            out[i] = wp[6 - i];
        }
        out
    }

    #[test]
    fn sharp_right_angle_is_punctured_and_invariant() {
        let l_corner = [
            Vec2::new(-3.0, 0.0),
            Vec2::new(-2.0, 0.0),
            Vec2::new(-1.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(0.0, 3.0),
        ];
        let f0 = extract_corner_features_v2(&l_corner);
        assert!(is_sharp_corner_v2(&f0), "expected 90-deg corner: {f0:?}");

        let f_tr = extract_corner_features_v2(&transform(&l_corner, 12.5, -7.25, 0.73));
        assert!((f0.a_center - f_tr.a_center).abs() < 1e-12);
        assert!((f0.chord2_energy - f_tr.chord2_energy).abs() < 1e-12);
        assert!((f0.apex_chord_ratio - f_tr.apex_chord_ratio).abs() < 1e-12);
        assert_eq!(is_sharp_corner_v2(&f_tr), is_sharp_corner_v2(&f0));

        let f_rev = extract_corner_features_v2(&reverse_window(&l_corner));
        assert!((f0.a_center - f_rev.a_center).abs() < 1e-12);
        assert!((f0.a_flank_sum - f_rev.a_flank_sum).abs() < 1e-12);
        assert!((f0.same_sign_inner - f_rev.same_sign_inner).abs() < 1e-12);
        assert_eq!(is_sharp_corner_v2(&f_rev), is_sharp_corner_v2(&f0));
    }

    #[test]
    fn smooth_circle_arc_and_straight_line_are_rejected() {
        let mut arc = [Vec2::new(0.0, 0.0); 7];
        let r = 12.0;
        for (i, p) in arc.iter_mut().enumerate() {
            let ang = (i as f64) * 0.25;
            *p = Vec2::new(r * ang.cos(), r * ang.sin());
        }
        assert!(!is_sharp_corner_v2(&extract_corner_features_v2(&arc)));

        let line = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(3.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(6.0, 0.0),
        ];
        assert!(!is_sharp_corner_v2(&extract_corner_features_v2(&line)));
    }

    #[test]
    fn degenerate_collapsed_window_is_finite_and_safe() {
        let zero = [Vec2::new(5.0, 5.0); 7];
        let f = extract_corner_features_v2(&zero);
        assert!(f.a_center.is_finite());
        assert!(f.apex_chord_ratio.is_finite());
        assert!(f.len_ratio_center.is_finite());
        assert!(!is_sharp_corner_v2(&f));
    }
}
