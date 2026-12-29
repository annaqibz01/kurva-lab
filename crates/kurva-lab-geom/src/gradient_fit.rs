//! Closed-form perceptual Oklab OLS 2-stop gradient fitting (`--gradients`).
//!
//! Fits optional `<linearGradient>` and `<radialGradient>` fills per region directly against
//! the original raster pixels in `src_img`, accepting a gradient only when it delivers a
//! meaningful perceptual MSE reduction (`>= 30%`) and visible endpoint contrast (`>= 0.025 ΔE`).

use kurva_lab_core::{Array2, Color4, PixelMap, RegionGradient, VectorImage, oklab};

/// Minimum pixel count required before attempting gradient fitting on a region.
const MIN_GRAD_PIXELS: usize = 24;
/// Minimum pixel count required before evaluating a radial gradient candidate.
const MIN_RADIAL_PIXELS: usize = 128;
/// Minimum endpoint perceptual distance (`~1.25 × Oklab JND`).
const MIN_ENDPOINT_DE: f64 = 0.025;
/// Maximum allowed `grad_mse / flat_mse` ratio (require at least 30% MSE drop).
const MAX_MSE_RATIO: f64 = 0.70;
/// Minimum gradient vector length or radius in canvas pixels.
const MIN_GEOM_SPAN_PX: f64 = 1.0;

#[inline]
fn ok_dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

#[inline]
fn ok_to_u8(lab: [f64; 3]) -> Color4<u8> {
    oklab::oklaba_f32_to_bgra_f32([lab[0] as f32, lab[1] as f32, lab[2] as f32, 1.0]).to_u8()
}

#[inline]
fn clamp_ok_srgb(lab: [f64; 3]) -> [f64; 3] {
    [
        lab[0].clamp(0.0, 1.0),
        lab[1].clamp(oklab::OKLAB_A_MIN as f64, oklab::OKLAB_A_MAX as f64),
        lab[2].clamp(oklab::OKLAB_B_MIN as f64, oklab::OKLAB_B_MAX as f64),
    ]
}

/// Computes the dominant unit eigenvector of a symmetric 2×2 positive semi-definite matrix
/// `[[g00, g01], [g01, g11]]`.
fn dominant_eigvec_2x2(g00: f64, g01: f64, g11: f64) -> Option<(f64, f64)> {
    let trace = g00 + g11;
    if trace <= 1e-18 || !trace.is_finite() {
        return None;
    }
    let diff = g00 - g11;
    let disc = (diff * diff + 4.0 * g01 * g01).sqrt();
    let lambda = 0.5 * (trace + disc);
    let (vx, vy) = if g01.abs() > 1e-18 {
        (lambda - g11, g01)
    } else if g00 >= g11 {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let len = (vx * vx + vy * vy).sqrt();
    if len <= 1e-12 || !len.is_finite() {
        return None;
    }
    Some((vx / len, vy / len))
}

/// Minimum 2-stop Oklab MSE before trying a 3-stop piecewise-linear upgrade.
const MIN_2STOP_MSE_FOR_3STOP: f64 = 0.0005;
/// Maximum allowed `mse_3stop / mse_2stop` ratio (require at least 35% further MSE drop).
const MAX_3STOP_MSE_RATIO: f64 = 0.65;
/// Minimum middle-stop Oklab deviation from the 2-stop linear midpoint (`1.0 × JND`).
const MIN_MID_DEVIATION_DE: f64 = 0.020;

type Stop3Tuple = ([f64; 3], [f64; 3], [f64; 3], f64);

/// Solves a 3-stop piecewise-linear hat-basis OLS fit over normalized coordinates `us ∈ [0, 1]`
/// with middle knot `m = t_mid`. Returns `(c0, c_mid, c1, mse)`.
fn fit_3stop_1d(us: &[f64], labs: &[[f32; 3]], t_mid: f64) -> Option<Stop3Tuple> {
    let n = us.len();
    if n < 6 {
        return None;
    }
    let inv_m = 1.0 / t_mid;
    let inv_1m = 1.0 / (1.0 - t_mid);
    let mut gram = [0.0_f64; 9];
    let mut rhs = [[0.0_f64; 3]; 3]; // rhs[channel][basis]

    for i in 0..n {
        let u = us[i];
        let (b0, b1, b2) = if u <= t_mid {
            let t = u * inv_m;
            (1.0 - t, t, 0.0)
        } else {
            let t = (u - t_mid) * inv_1m;
            (0.0, 1.0 - t, t)
        };
        let b = [b0, b1, b2];
        for r in 0..3 {
            for c in 0..3 {
                gram[r * 3 + c] += b[r] * b[c];
            }
        }
        let lab = labs[i];
        for ch in 0..3 {
            let v = lab[ch] as f64;
            rhs[ch][0] += b0 * v;
            rhs[ch][1] += b1 * v;
            rhs[ch][2] += b2 * v;
        }
    }

    fn solve_3x3(m: &[f64; 9], r: &[f64; 3]) -> Option<[f64; 3]> {
        let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]);
        if det.abs() <= 1e-12 || !det.is_finite() {
            return None;
        }
        let inv = 1.0 / det;
        let x0 = (r[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (r[1] * m[8] - m[5] * r[2])
            + m[2] * (r[1] * m[7] - m[4] * r[2]))
            * inv;
        let x1 = (m[0] * (r[1] * m[8] - m[5] * r[2]) - r[0] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * r[2] - r[1] * m[6]))
            * inv;
        let x2 = (m[0] * (m[4] * r[2] - r[1] * m[7]) - m[1] * (m[3] * r[2] - r[1] * m[6])
            + r[0] * (m[3] * m[7] - m[4] * m[6]))
            * inv;
        if x0.is_finite() && x1.is_finite() && x2.is_finite() {
            Some([x0, x1, x2])
        } else {
            None
        }
    }

    let mut c0 = [0.0; 3];
    let mut cm = [0.0; 3];
    let mut c1 = [0.0; 3];
    for ch in 0..3 {
        let sol = solve_3x3(&gram, &rhs[ch])?;
        c0[ch] = sol[0];
        cm[ch] = sol[1];
        c1[ch] = sol[2];
    }
    let c0 = clamp_ok_srgb(c0);
    let cm = clamp_ok_srgb(cm);
    let c1 = clamp_ok_srgb(c1);

    let mut sse = 0.0;
    for i in 0..n {
        let u = us[i];
        let pred = if u <= t_mid {
            let t = u * inv_m;
            [
                c0[0] + t * (cm[0] - c0[0]),
                c0[1] + t * (cm[1] - c0[1]),
                c0[2] + t * (cm[2] - c0[2]),
            ]
        } else {
            let t = (u - t_mid) * inv_1m;
            [
                cm[0] + t * (c1[0] - cm[0]),
                cm[1] + t * (c1[1] - cm[1]),
                cm[2] + t * (c1[2] - cm[2]),
            ]
        };
        let lab = labs[i];
        sse += ok_dist_sq(pred, [lab[0] as f64, lab[1] as f64, lab[2] as f64]);
    }
    Some((c0, cm, c1, sse / n as f64))
}

#[allow(clippy::type_complexity)]
fn try_upgrade_to_3stop(
    us: &[f64],
    labs: &[[f32; 3]],
    mse_2stop: f64,
) -> Option<([f64; 3], (f64, [f64; 3]), [f64; 3], f64)> {
    if mse_2stop <= MIN_2STOP_MSE_FOR_3STOP {
        return None;
    }
    let mut best: Option<(f64, [f64; 3], [f64; 3], [f64; 3], f64)> = None;
    for &t_mid in &[0.25_f64, 0.50_f64, 0.75_f64] {
        let Some((c0, cm, c1, mse)) = fit_3stop_1d(us, labs, t_mid) else {
            continue;
        };
        if best.is_none_or(|b| mse < b.4) {
            best = Some((t_mid, c0, cm, c1, mse));
        }
    }
    let (t_mid, c0, cm, c1, mse_3) = best?;
    if mse_3 > mse_2stop * MAX_3STOP_MSE_RATIO {
        return None;
    }
    let lerp_mid = [
        c0[0] + t_mid * (c1[0] - c0[0]),
        c0[1] + t_mid * (c1[1] - c0[1]),
        c0[2] + t_mid * (c1[2] - c0[2]),
    ];
    if ok_dist_sq(cm, lerp_mid) < MIN_MID_DEVIATION_DE * MIN_MID_DEVIATION_DE {
        return None;
    }
    Some((c0, (t_mid, cm), c1, mse_3))
}

fn fit_linear_candidate(
    xs: &[f32],
    ys: &[f32],
    labs: &[[f32; 3]],
    mean_x: f64,
    mean_y: f64,
    mean_lab: [f64; 3],
) -> Option<(RegionGradient, f64)> {
    let n = xs.len() as f64;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    let mut scx = [0.0; 3];
    let mut scy = [0.0; 3];

    for i in 0..xs.len() {
        let dx = xs[i] as f64 - mean_x;
        let dy = ys[i] as f64 - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        let c = labs[i];
        for ch in 0..3 {
            let dc = c[ch] as f64 - mean_lab[ch];
            scx[ch] += dc * dx;
            scy[ch] += dc * dy;
        }
    }

    let det = sxx * syy - sxy * sxy;
    if det <= 1e-6 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;

    let mut bx = [0.0; 3];
    let mut by = [0.0; 3];
    let mut g00 = 0.0;
    let mut g01 = 0.0;
    let mut g11 = 0.0;
    for ch in 0..3 {
        bx[ch] = (syy * scx[ch] - sxy * scy[ch]) * inv_det;
        by[ch] = (sxx * scy[ch] - sxy * scx[ch]) * inv_det;
        g00 += bx[ch] * bx[ch];
        g01 += bx[ch] * by[ch];
        g11 += by[ch] * by[ch];
    }

    let (ux, uy) = dominant_eigvec_2x2(g00, g01, g11)?;

    // Project pixels onto dominant gradient axis and fit 1D OLS along t.
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut stt = 0.0;
    let mut stc = [0.0; 3];
    for i in 0..xs.len() {
        let t = (xs[i] as f64 - mean_x) * ux + (ys[i] as f64 - mean_y) * uy;
        t_min = t_min.min(t);
        t_max = t_max.max(t);
        stt += t * t;
        let c = labs[i];
        for ch in 0..3 {
            stc[ch] += t * (c[ch] as f64 - mean_lab[ch]);
        }
    }
    if stt <= 1e-6 || !t_min.is_finite() || !t_max.is_finite() {
        return None;
    }
    // Clamp span to ±2σ within actual extent to resist single-pixel edge outliers.
    let sigma_t = (stt / n).sqrt();
    let lo = t_min.max(-2.0 * sigma_t);
    let hi = t_max.min(2.0 * sigma_t);
    let span = hi - lo;
    if span < MIN_GEOM_SPAN_PX || !span.is_finite() {
        return None;
    }

    let slope = [stc[0] / stt, stc[1] / stt, stc[2] / stt];
    let c0_lab = clamp_ok_srgb([
        mean_lab[0] + slope[0] * lo,
        mean_lab[1] + slope[1] * lo,
        mean_lab[2] + slope[2] * lo,
    ]);
    let c1_lab = clamp_ok_srgb([
        mean_lab[0] + slope[0] * hi,
        mean_lab[1] + slope[1] * hi,
        mean_lab[2] + slope[2] * hi,
    ]);

    let mut us = Vec::with_capacity(xs.len());
    let mut sse = 0.0;
    for i in 0..xs.len() {
        let t = (xs[i] as f64 - mean_x) * ux + (ys[i] as f64 - mean_y) * uy;
        let u = ((t - lo) / span).clamp(0.0, 1.0);
        us.push(u);
        let pred = [
            c0_lab[0] + u * (c1_lab[0] - c0_lab[0]),
            c0_lab[1] + u * (c1_lab[1] - c0_lab[1]),
            c0_lab[2] + u * (c1_lab[2] - c0_lab[2]),
        ];
        let c = labs[i];
        sse += ok_dist_sq(pred, [c[0] as f64, c[1] as f64, c[2] as f64]);
    }
    let mse_2 = sse / n;

    // Try adaptive 3-stop upgrade even if a symmetric 3-stop ramp (e.g. dark->bright->dark)
    // made c0 and c1 close in the 2-stop fit.
    if let Some((c0_3, (t_mid, cm_3), c1_3, mse_3)) = try_upgrade_to_3stop(&us, labs, mse_2) {
        let grad = RegionGradient::Linear {
            x1: mean_x + lo * ux,
            y1: mean_y + lo * uy,
            x2: mean_x + hi * ux,
            y2: mean_y + hi * uy,
            c0: ok_to_u8(c0_3),
            mid: Some((t_mid, ok_to_u8(cm_3))),
            c1: ok_to_u8(c1_3),
        };
        return Some((grad, mse_3));
    }

    if ok_dist_sq(c0_lab, c1_lab) < MIN_ENDPOINT_DE * MIN_ENDPOINT_DE {
        return None;
    }

    let grad = RegionGradient::Linear {
        x1: mean_x + lo * ux,
        y1: mean_y + lo * uy,
        x2: mean_x + hi * ux,
        y2: mean_y + hi * uy,
        c0: ok_to_u8(c0_lab),
        mid: None,
        c1: ok_to_u8(c1_lab),
    };
    Some((grad, mse_2))
}

fn fit_radial_candidate(
    xs: &[f32],
    ys: &[f32],
    labs: &[[f32; 3]],
    mean_lab: [f64; 3],
) -> Option<(RegionGradient, f64)> {
    if xs.len() < MIN_RADIAL_PIXELS {
        return None;
    }
    let n = xs.len() as f64;

    // Anchor focal center at perceptual-deviation-weighted centroid.
    let mut w_sum = 0.0;
    let mut cx_acc = 0.0;
    let mut cy_acc = 0.0;
    for i in 0..xs.len() {
        let c = labs[i];
        let w = ok_dist_sq([c[0] as f64, c[1] as f64, c[2] as f64], mean_lab).sqrt();
        w_sum += w;
        cx_acc += w * xs[i] as f64;
        cy_acc += w * ys[i] as f64;
    }
    if w_sum <= 1e-6 {
        return None;
    }
    let cx = cx_acc / w_sum;
    let cy = cy_acc / w_sum;

    // 1D OLS: c(r) = c0 + d * r.
    let mut sum_r = 0.0;
    let mut sum_rr = 0.0;
    let mut max_r = 0.0_f64;
    for i in 0..xs.len() {
        let r = ((xs[i] as f64 - cx).powi(2) + (ys[i] as f64 - cy).powi(2)).sqrt();
        sum_r += r;
        sum_rr += r * r;
        max_r = max_r.max(r);
    }
    let mean_r = sum_r / n;
    let srr = sum_rr - n * mean_r * mean_r;
    if srr <= 1e-6 || max_r < MIN_GEOM_SPAN_PX || !max_r.is_finite() {
        return None;
    }
    // Trim extreme corner radius slightly for smooth visual falloff.
    let std_r = (srr / n).sqrt();
    let r_eff = max_r.min(mean_r + 2.0 * std_r).max(MIN_GEOM_SPAN_PX);

    let mut src = [0.0; 3];
    for i in 0..xs.len() {
        let r = ((xs[i] as f64 - cx).powi(2) + (ys[i] as f64 - cy).powi(2)).sqrt();
        let dr = r - mean_r;
        let c = labs[i];
        for ch in 0..3 {
            src[ch] += dr * (c[ch] as f64 - mean_lab[ch]);
        }
    }
    let slope = [src[0] / srr, src[1] / srr, src[2] / srr];
    let c0_lab = clamp_ok_srgb([
        mean_lab[0] - slope[0] * mean_r,
        mean_lab[1] - slope[1] * mean_r,
        mean_lab[2] - slope[2] * mean_r,
    ]);
    let c1_lab = clamp_ok_srgb([
        c0_lab[0] + slope[0] * r_eff,
        c0_lab[1] + slope[1] * r_eff,
        c0_lab[2] + slope[2] * r_eff,
    ]);

    let mut us = Vec::with_capacity(xs.len());
    let mut sse = 0.0;
    for i in 0..xs.len() {
        let r = ((xs[i] as f64 - cx).powi(2) + (ys[i] as f64 - cy).powi(2)).sqrt();
        let u = (r / r_eff).clamp(0.0, 1.0);
        us.push(u);
        let pred = [
            c0_lab[0] + u * (c1_lab[0] - c0_lab[0]),
            c0_lab[1] + u * (c1_lab[1] - c0_lab[1]),
            c0_lab[2] + u * (c1_lab[2] - c0_lab[2]),
        ];
        let c = labs[i];
        sse += ok_dist_sq(pred, [c[0] as f64, c[1] as f64, c[2] as f64]);
    }
    let mse_2 = sse / n;

    if let Some((c0_3, (t_mid, cm_3), c1_3, mse_3)) = try_upgrade_to_3stop(&us, labs, mse_2) {
        let grad = RegionGradient::Radial {
            cx,
            cy,
            r: r_eff,
            c0: ok_to_u8(c0_3),
            mid: Some((t_mid, ok_to_u8(cm_3))),
            c1: ok_to_u8(c1_3),
        };
        return Some((grad, mse_3));
    }

    if ok_dist_sq(c0_lab, c1_lab) < MIN_ENDPOINT_DE * MIN_ENDPOINT_DE {
        return None;
    }

    let grad = RegionGradient::Radial {
        cx,
        cy,
        r: r_eff,
        c0: ok_to_u8(c0_lab),
        mid: None,
        c1: ok_to_u8(c1_lab),
    };
    Some((grad, mse_2))
}

/// Fits optional 2-stop Oklab linear/radial gradients to each qualifying region in `vi`.
/// Deterministic and strictly read-only on `src_img` and `seg_map`.
pub fn fit_region_gradients(
    vi: &mut VectorImage,
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
) -> (usize, usize) {
    let n_reg = vi.regions.len();
    if n_reg == 0 || src_img.width() == 0 || src_img.height() == 0 {
        return (0, 0);
    }
    let w = src_img.width().min(seg_map.width());
    let h = src_img.height().min(seg_map.height());

    let mut xs: Vec<Vec<f32>> = vec![Vec::new(); n_reg];
    let mut ys: Vec<Vec<f32>> = vec![Vec::new(); n_reg];
    let mut labs: Vec<Vec<[f32; 3]>> = vec![Vec::new(); n_reg];

    for y in 0..h {
        let cy = y as f32 + 0.5;
        for x in 0..w {
            let rid = *seg_map.map.get(x, y);
            if rid < 0 || rid as usize >= n_reg {
                continue;
            }
            let ru = rid as usize;
            if vi.regions[ru].color.d[3] <= 250 {
                continue;
            }
            let px = *src_img.get(x, y);
            let lab = oklab::bgra_u8_to_oklaba_f32(px);
            xs[ru].push(x as f32 + 0.5);
            ys[ru].push(cy);
            labs[ru].push([lab[0], lab[1], lab[2]]);
        }
    }

    let mut n_linear = 0usize;
    let mut n_radial = 0usize;

    for rid in 0..n_reg {
        vi.regions[rid].gradient = None;
        let count = xs[rid].len();
        if count < MIN_GRAD_PIXELS || vi.regions[rid].color.d[3] <= 250 {
            continue;
        }
        let n = count as f64;
        let mut mx = 0.0;
        let mut my = 0.0;
        let mut ml = [0.0; 3];
        for i in 0..count {
            mx += xs[rid][i] as f64;
            my += ys[rid][i] as f64;
            ml[0] += labs[rid][i][0] as f64;
            ml[1] += labs[rid][i][1] as f64;
            ml[2] += labs[rid][i][2] as f64;
        }
        mx /= n;
        my /= n;
        ml[0] /= n;
        ml[1] /= n;
        ml[2] /= n;

        let flat_lab = oklab::bgra_u8_to_oklaba_f32(vi.regions[rid].color);
        let flat_ok = [flat_lab[0] as f64, flat_lab[1] as f64, flat_lab[2] as f64];
        let mut flat_sse = 0.0;
        for c in &labs[rid] {
            flat_sse += ok_dist_sq([c[0] as f64, c[1] as f64, c[2] as f64], flat_ok);
        }
        let flat_mse = flat_sse / n;
        if flat_mse <= 1e-6 {
            continue;
        }

        let lin = fit_linear_candidate(&xs[rid], &ys[rid], &labs[rid], mx, my, ml);
        let rad = fit_radial_candidate(&xs[rid], &ys[rid], &labs[rid], ml);

        let best = match (lin, rad) {
            (Some(l), Some(r)) => Some(if r.1 < l.1 { r } else { l }),
            (Some(l), None) => Some(l),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        };

        if let Some((grad, mse)) = best
            && mse <= flat_mse * MAX_MSE_RATIO
        {
            match grad {
                RegionGradient::Linear { .. } => n_linear += 1,
                RegionGradient::Radial { .. } => n_radial += 1,
            }
            vi.regions[rid].gradient = Some(grad);
        }
    }

    (n_linear, n_radial)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::Region;

    fn make_single_region_vi(
        w: usize,
        h: usize,
        flat_color: Color4<u8>,
    ) -> (VectorImage, PixelMap) {
        let mut seg_map = PixelMap::default();
        seg_map.set_size(w, h);
        seg_map.fill(0);
        let vi = VectorImage {
            width: w,
            height: h,
            regions: vec![Region {
                id: 0,
                color: flat_color,
                ..Region::default()
            }],
            ..VectorImage::default()
        };
        (vi, seg_map)
    }

    #[test]
    fn flat_region_produces_no_gradient() {
        let col = Color4::new(60, 140, 200, 255);
        let img = Array2::from_val(32, 32, col);
        let (mut vi, seg_map) = make_single_region_vi(32, 32, col);
        let (nl, nr) = fit_region_gradients(&mut vi, &img, &seg_map);
        assert_eq!((nl, nr), (0, 0));
        assert!(vi.regions[0].gradient.is_none());
    }

    #[test]
    fn horizontal_linear_gradient_is_detected() {
        let (w, h) = (48, 24);
        let mut img = Array2::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let t = x as f32 / (w - 1) as f32;
                let r = (20.0 + 210.0 * t) as u8;
                let g = (40.0 + 160.0 * t) as u8;
                let b = (180.0 - 120.0 * t) as u8;
                *img.get_mut(x, y) = Color4::new(b, g, r, 255);
            }
        }
        let (mut vi, seg_map) = make_single_region_vi(w, h, Color4::new(120, 120, 125, 255));
        let (nl, nr) = fit_region_gradients(&mut vi, &img, &seg_map);
        assert_eq!(nl + nr, 1);
        assert!(matches!(
            vi.regions[0].gradient,
            Some(RegionGradient::Linear { .. })
        ));
    }

    #[test]
    fn centered_radial_gradient_is_detected() {
        let (w, h) = (48, 48);
        let mut img = Array2::new(w, h);
        let (cx, cy) = (24.0_f32, 24.0_f32);
        for y in 0..h {
            for x in 0..w {
                let r = (((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt()
                    / 24.0)
                    .clamp(0.0, 1.0);
                let v = (245.0 - 190.0 * r) as u8;
                *img.get_mut(x, y) = Color4::new(v, v, v, 255);
            }
        }
        let (mut vi, seg_map) = make_single_region_vi(w, h, Color4::new(120, 120, 120, 255));
        let (nl, nr) = fit_region_gradients(&mut vi, &img, &seg_map);
        assert_eq!(nl, 0);
        assert_eq!(nr, 1);
        assert!(matches!(
            vi.regions[0].gradient,
            Some(RegionGradient::Radial { .. })
        ));
    }

    #[test]
    fn three_stop_linear_gradient_is_detected() {
        let (w, h) = (64, 16);
        let mut img = Array2::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let (r, g, b) = if u <= 0.5 {
                    let t = u * 2.0;
                    (240.0, 20.0 + 220.0 * t, 20.0)
                } else {
                    let t = (u - 0.5) * 2.0;
                    (240.0 - 220.0 * t, 240.0 - 200.0 * t, 20.0 + 220.0 * t)
                };
                *img.get_mut(x, y) = Color4::new(b as u8, g as u8, r as u8, 255);
            }
        }
        let (mut vi, seg_map) = make_single_region_vi(w, h, Color4::new(100, 120, 120, 255));
        let (nl, nr) = fit_region_gradients(&mut vi, &img, &seg_map);
        assert_eq!(nl + nr, 1);
        assert!(matches!(
            vi.regions[0].gradient,
            Some(RegionGradient::Linear { mid: Some(_), .. })
        ));
    }
}
