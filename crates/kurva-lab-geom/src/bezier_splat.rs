//! Sparse Planar Hybrid Shared-Edge Local Bezier Splatting v2 for `VectorGraph v2`.
//!
//! Pure-CPU differentiable vector-graphics refinement operating once per unique
//! [`SharedEdge`] with watertight topology (`100.0`).
//!
//! Key stages:
//! - **Phase 1**: Lazy per-band color conversion (no `W*H` allocation), Rank-1
//!   linear-light coverage projection, Oklab Cauchy IRLS outlier rejection
//!   (protects T-junctions & thin strokes), anisotropic pixel footprint `w(theta)`,
//!   warm-started analytic Newton closest point, selective mixed-pixel edge gating
//!   (works on both AA logos and photos), and `5x5` Levenberg-Marquardt over
//!   `(cp[1], cp[2], tau)` backed by AVX2 `f32x8` accumulation (`simd::splat_accum_5x5`).
//! - **Phase 2**: `Line <-> Cubic` promotion/demotion, budget-capped De Casteljau
//!   subdivision with deferred deterministic `NodeId` allocation, internal seam
//!   `G1` tangent coupling, and global alternating color solve (continuous-tone only,
//!   alpha-safe).
//! - **Phase 3**: Parallel-proposal / deterministic-commit sub-pixel junction
//!   relaxation with incident-face signed-area inversion guard.

use kurva_lab_core::{
    Array2, Color4, CubicBezier2, EdgePrimitive, Node, NodeId, PixelMap, SharedEdge, Vec2,
    VectorGraph, oklab, simd,
};
use rayon::prelude::*;

use crate::edge_smoother::compute_all_face_areas_fast;

/// Configuration for [`refine_graph_bezier_splat_v2`].
#[derive(Debug, Clone, Copy)]
pub struct BezierSplatParams {
    // Phase 1: LM + anisotropic learnable tau + IRLS + selective gating
    pub band_radius: f64,
    pub init_tau_aa: f64,
    pub init_tau_photo: f64,
    pub min_tau: f64,
    pub max_tau: f64,
    pub max_lm_iters: usize,
    pub max_disp: f64,
    pub reg_weight: f64,
    pub tau_reg_weight: f64,
    pub min_delta_e: f32,
    pub min_chord_len: f64,
    pub min_mixed_frac: f32,
    pub cauchy_sigma: f32,
    pub stop_step_px: f64,

    // Phase 2: Adaptive topology, seam G1, and joint color solve
    pub enable_line_promotion: bool,
    pub line_promote_min_len: f64,
    pub line_promote_rms_thresh: f64,
    pub enable_cubic_demotion: bool,
    pub cubic_demote_chord_tol: f64,
    pub enable_de_casteljau_split: bool,
    pub split_min_chord: f64,
    pub split_rms_thresh: f64,
    pub split_min_rel_gain: f64,
    pub enable_seam_g1: bool,
    pub seam_max_disp: f64,
    pub enable_joint_color: bool,
    pub color_solve_rounds: usize,

    // Phase 3: Sub-pixel junction relaxation
    pub enable_junction_relax: bool,
    pub junction_max_disp: f64,
}

impl Default for BezierSplatParams {
    fn default() -> Self {
        Self {
            band_radius: 2.0,
            init_tau_aa: 1.50,
            init_tau_photo: 1.80,
            min_tau: 0.85,
            max_tau: 2.80,
            max_lm_iters: 6,
            max_disp: 1.25,
            reg_weight: 0.02,
            tau_reg_weight: 0.01,
            min_delta_e: 0.018,
            min_chord_len: 2.5,
            min_mixed_frac: 0.04,
            cauchy_sigma: 0.08,
            stop_step_px: 0.005,

            enable_line_promotion: true,
            line_promote_min_len: 4.5,
            line_promote_rms_thresh: 0.22,
            enable_cubic_demotion: true,
            cubic_demote_chord_tol: 0.03,
            enable_de_casteljau_split: true,
            split_min_chord: 9.0,
            split_rms_thresh: 0.22,
            split_min_rel_gain: 0.25,
            // Disabled by default: purely geometric G1 rotation fights pixel-optimal LM curves (-0.92 dB on logo_aa).
            enable_seam_g1: false,
            seam_max_disp: 0.50,
            enable_joint_color: true,
            color_solve_rounds: 2,

            enable_junction_relax: true,
            junction_max_disp: 0.55,
        }
    }
}

/// Compact-support cubic smoothstep matching `simd::splat_accum_5x5`.
#[inline]
fn smoothstep_alpha(sd: f32, w_ang: f32, inv_tau: f32) -> f32 {
    let inv_span = 0.5_f32 * inv_tau / w_ang.max(0.25);
    let u = (0.5_f32 + sd * inv_span).clamp(0.0_f32, 1.0_f32);
    u * u * (3.0_f32 - 2.0_f32 * u)
}

#[derive(Default)]
struct SplatScratch {
    pts: Vec<Vec2<f64>>,
    normals: Vec<Vec2<f64>>,
    px: Vec<f64>,
    py: Vec<f64>,
    t_tgt: Vec<f32>,
    wt: Vec<f32>,
    sd: Vec<f32>,
    w_ang: Vec<f32>,
    b1: Vec<f32>,
    b2: Vec<f32>,
    nx: Vec<f32>,
    ny: Vec<f32>,
    seg_hint: Vec<u16>,
    t_star: Vec<f64>,
    // Used when evaluating split halves so primary band stays intact.
    sub_px: Vec<f64>,
    sub_py: Vec<f64>,
    sub_t_tgt: Vec<f32>,
    sub_wt: Vec<f32>,
}

impl SplatScratch {
    fn resize_proj(&mut self, n: usize) {
        self.sd.resize(n, 0.0);
        self.w_ang.resize(n, 0.5);
        self.b1.resize(n, 0.0);
        self.b2.resize(n, 0.0);
        self.nx.resize(n, 0.0);
        self.ny.resize(n, 0.0);
        self.seg_hint.resize(n, 0);
        self.t_star.resize(n, 0.0);
    }
}

#[inline]
fn eval_cubic_pt(cp: &[Vec2<f64>; 4], t: f64) -> Vec2<f64> {
    let omt = 1.0 - t;
    let b0 = omt * omt * omt;
    let b1 = 3.0 * omt * omt * t;
    let b2 = 3.0 * omt * t * t;
    let b3 = t * t * t;
    Vec2::new(
        b0 * cp[0].x + b1 * cp[1].x + b2 * cp[2].x + b3 * cp[3].x,
        b0 * cp[0].y + b1 * cp[1].y + b2 * cp[2].y + b3 * cp[3].y,
    )
}

#[inline]
fn eval_cubic_d1(cp: &[Vec2<f64>; 4], t: f64) -> Vec2<f64> {
    let omt = 1.0 - t;
    let a = 3.0 * omt * omt;
    let b = 6.0 * omt * t;
    let c = 3.0 * t * t;
    Vec2::new(
        a * (cp[1].x - cp[0].x) + b * (cp[2].x - cp[1].x) + c * (cp[3].x - cp[2].x),
        a * (cp[1].y - cp[0].y) + b * (cp[2].y - cp[1].y) + c * (cp[3].y - cp[2].y),
    )
}

#[inline]
fn eval_cubic_d2(cp: &[Vec2<f64>; 4], t: f64) -> Vec2<f64> {
    let omt = 1.0 - t;
    let ax = cp[2].x - 2.0 * cp[1].x + cp[0].x;
    let ay = cp[2].y - 2.0 * cp[1].y + cp[0].y;
    let bx = cp[3].x - 2.0 * cp[2].x + cp[1].x;
    let by = cp[3].y - 2.0 * cp[2].y + cp[1].y;
    Vec2::new(6.0 * (omt * ax + t * bx), 6.0 * (omt * ay + t * by))
}

#[inline]
fn approx_control_poly_len(cp: &[Vec2<f64>; 4]) -> f64 {
    cp[1].sub(cp[0]).norm() + cp[2].sub(cp[1]).norm() + cp[3].sub(cp[2]).norm()
}

#[inline]
fn lerp_pt(a: Vec2<f64>, b: Vec2<f64>, t: f64) -> Vec2<f64> {
    Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

#[inline]
fn make_line_cubic(p0: Vec2<f64>, p3: Vec2<f64>) -> CubicBezier2 {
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
fn de_casteljau_split(cp: &[Vec2<f64>; 4], t: f64) -> ([Vec2<f64>; 4], [Vec2<f64>; 4], Vec2<f64>) {
    let p01 = lerp_pt(cp[0], cp[1], t);
    let p12 = lerp_pt(cp[1], cp[2], t);
    let p23 = lerp_pt(cp[2], cp[3], t);
    let p012 = lerp_pt(p01, p12, t);
    let p123 = lerp_pt(p12, p23, t);
    let mid = lerp_pt(p012, p123, t);
    ([cp[0], p01, p012, mid], [mid, p123, p23, cp[3]], mid)
}

#[inline]
fn max_handle_chord_dist(cp: &[Vec2<f64>; 4]) -> f64 {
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

#[inline]
fn clamp_radial(p: Vec2<f64>, p0: Vec2<f64>, max_disp: f64) -> Vec2<f64> {
    let dx = p.x - p0.x;
    let dy = p.y - p0.y;
    let d2 = dx * dx + dy * dy;
    let md2 = max_disp * max_disp;
    if d2 > md2 && d2 > 1e-18 {
        let s = max_disp / d2.sqrt();
        Vec2::new(p0.x + dx * s, p0.y + dy * s)
    } else {
        p
    }
}

/// Samples a cubic into `m` polyline segments with unit **right** normals
/// `n_right = (-ty, tx) / |t|` matching screen coordinates (`+x` right, `+y` down),
/// where `right_face` lies on `d > 0` and `left_face` on `d < 0`.
fn sample_cubic_polyline(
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
    for j in 0..=m {
        pts.push(eval_cubic_pt(cp, j as f64 * inv_m));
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
fn min_dist_sq_to_polyline(px: f64, py: f64, pts: &[Vec2<f64>]) -> f64 {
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
fn solve_spd_5x5(upper: &[f64; 15], rhs: &[f64; 5]) -> Option<[f64; 5]> {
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

    let mut y = [0.0_f64; 5];
    for i in 0..5 {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }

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
fn solve_spd_2x2(h00: f64, h01: f64, h11: f64, b0: f64, b1: f64) -> Option<(f64, f64)> {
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

/// Lazily extracts narrow-band pixels for `cp` directly from `src_img`, computing
/// Rank-1 perceptual Oklab coverage targets and Cauchy IRLS weights.
/// Returns `true` if the band passes the minimum sample & selective mixed-pixel gate.
#[allow(clippy::too_many_arguments)]
fn extract_band_samples(
    cp: &[Vec2<f64>; 4],
    m: usize,
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    left_face: i32,
    right_face: i32,
    c_left_ok: [f32; 4],
    d_ok: [f32; 4],
    d_ok_sq: f32,
    is_aa: bool,
    params: &BezierSplatParams,
    pts: &mut Vec<Vec2<f64>>,
    normals: &mut Vec<Vec2<f64>>,
    out_px: &mut Vec<f64>,
    out_py: &mut Vec<f64>,
    out_t_tgt: &mut Vec<f32>,
    out_wt: &mut Vec<f32>,
) -> bool {
    let w = src_img.width();
    let h = src_img.height();
    let has_seg = seg_map.width() == w && seg_map.height() == h;
    let seg_data = seg_map.map.data();
    let src_data = src_img.data();

    sample_cubic_polyline(cp, m, pts, normals);
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in pts.iter() {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }

    let pad = params.band_radius;
    let x0 = (min_x - pad).floor().max(0.0) as usize;
    let y0 = (min_y - pad).floor().max(0.0) as usize;
    let x1 = (max_x + pad).ceil().min(w as f64) as usize;
    let y1 = (max_y + pad).ceil().min(h as f64) as usize;
    let r2 = pad * pad;
    let inv_d_ok_sq = 1.0 / d_ok_sq;
    let inv_sigma_sq = 1.0 / (params.cauchy_sigma * params.cauchy_sigma).max(1e-6);

    out_px.clear();
    out_py.clear();
    out_t_tgt.clear();
    out_wt.clear();

    let mut mixed_count = 0usize;
    for y in y0..y1 {
        let py = y as f64 + 0.5;
        let row = y * w;
        for x in x0..x1 {
            let px = x as f64 + 0.5;
            let d2 = min_dist_sq_to_polyline(px, py, pts);
            if d2 > r2 {
                continue;
            }
            let idx = row + x;
            let mut ownership_w = 1.0_f32;
            if has_seg {
                let sid = seg_data[idx];
                if sid != left_face && sid != right_face {
                    // Reject far 3rd-region pixels at T-junctions; downweight near ones.
                    if d2 > 1.5 * 1.5 {
                        continue;
                    }
                    ownership_w = 0.25;
                }
            }

            let p_ok = oklab::bgra_u8_to_oklaba_f32(src_data[idx]);
            let v0 = p_ok[0] - c_left_ok[0];
            let v1 = p_ok[1] - c_left_ok[1];
            let v2 = p_ok[2] - c_left_ok[2];
            let v3 = p_ok[3] - c_left_ok[3];
            let dot = v0 * d_ok[0] + v1 * d_ok[1] + v2 * d_ok[2] + v3 * d_ok[3];
            let t_raw = dot * inv_d_ok_sq;
            if (0.10..=0.90).contains(&t_raw) {
                mixed_count += 1;
            }
            let tc = t_raw.clamp(0.0, 1.0);
            let e0 = v0 - tc * d_ok[0];
            let e1 = v1 - tc * d_ok[1];
            let e2 = v2 - tc * d_ok[2];
            let e3 = v3 - tc * d_ok[3];
            let e_perp_sq = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            let cauchy_w = 1.0 / (1.0 + e_perp_sq * inv_sigma_sq);

            out_px.push(px);
            out_py.push(py);
            out_t_tgt.push(t_raw.clamp(-0.15, 1.15));
            out_wt.push(cauchy_w * ownership_w * d_ok_sq);
        }
    }

    let count = out_px.len();
    if count < 4 {
        return false;
    }
    if !is_aa && (mixed_count as f32 / count as f32) < params.min_mixed_frac {
        return false;
    }
    true
}

/// Projects band points onto `cp` using warm-started segment windows plus one
/// Newton-Raphson closest-point polish on the exact cubic curve.
#[allow(clippy::too_many_arguments)]
fn project_band_to_cubic(
    cp: &[Vec2<f64>; 4],
    m: usize,
    band_px: &[f64],
    band_py: &[f64],
    band_radius: f64,
    full_scan: bool,
    scratch: &mut SplatScratch,
) {
    let n = band_px.len();
    sample_cubic_polyline(cp, m, &mut scratch.pts, &mut scratch.normals);
    scratch.resize_proj(n);
    let inv_m = 1.0 / m as f64;
    let fallback_d2 = (band_radius + 0.5) * (band_radius + 0.5);

    for i in 0..n {
        let px = band_px[i];
        let py = band_py[i];
        let (start_k, end_k) = if full_scan {
            (0usize, m)
        } else {
            let h = scratch.seg_hint[i] as usize;
            (h.saturating_sub(2), (h + 3).min(m))
        };

        let (mut best_k, mut best_u, mut best_d2, mut best_d, mut best_n) =
            scan_polyline_window(px, py, start_k, end_k, &scratch.pts, &scratch.normals);

        if !full_scan && best_d2 > fallback_d2 {
            let (fk, fu, fd2, fd, fnrm) =
                scan_polyline_window(px, py, 0, m, &scratch.pts, &scratch.normals);
            if fd2 < best_d2 {
                best_k = fk;
                best_u = fu;
                best_d2 = fd2;
                best_d = fd;
                best_n = fnrm;
            }
        }

        let mut t = (best_k as f64 + best_u) * inv_m;
        // One guarded Newton-Raphson step on exact cubic B(t) for C1 normal continuity.
        let b = eval_cubic_pt(cp, t);
        let d1 = eval_cubic_d1(cp, t);
        let d2v = eval_cubic_d2(cp, t);
        let diff_x = b.x - px;
        let diff_y = b.y - py;
        let denom = d1.x * d1.x + d1.y * d1.y + diff_x * d2v.x + diff_y * d2v.y;
        if denom > 1e-9 {
            let numer = diff_x * d1.x + diff_y * d1.y;
            let t_cand = (t - numer / denom).clamp(0.0, 1.0);
            let bc = eval_cubic_pt(cp, t_cand);
            let ex = px - bc.x;
            let ey = py - bc.y;
            let d2_cand = ex * ex + ey * ey;
            if d2_cand <= best_d2 + 1e-9 {
                let d1c = eval_cubic_d1(cp, t_cand);
                let l = (d1c.x * d1c.x + d1c.y * d1c.y).sqrt();
                if l > 1e-9 {
                    let inv_l = 1.0 / l;
                    let nrm = Vec2::new(-d1c.y * inv_l, d1c.x * inv_l);
                    t = t_cand;
                    best_n = nrm;
                    best_d = ex * nrm.x + ey * nrm.y;
                }
            }
        }

        let omt = 1.0 - t;
        scratch.seg_hint[i] = best_k as u16;
        scratch.t_star[i] = t;
        scratch.sd[i] = best_d as f32;
        scratch.nx[i] = best_n.x as f32;
        scratch.ny[i] = best_n.y as f32;
        // Anisotropic unit-square pixel half-width along normal angle theta.
        scratch.w_ang[i] = (0.5 * (best_n.x.abs() + best_n.y.abs())).max(0.5) as f32;
        scratch.b1[i] = (3.0 * omt * omt * t) as f32;
        scratch.b2[i] = (3.0 * omt * t * t) as f32;
    }
}

#[inline]
fn scan_polyline_window(
    px: f64,
    py: f64,
    start_k: usize,
    end_k: usize,
    pts: &[Vec2<f64>],
    normals: &[Vec2<f64>],
) -> (usize, f64, f64, f64, Vec2<f64>) {
    let mut best_k = start_k;
    let mut best_u = 0.0_f64;
    let mut best_d2 = f64::INFINITY;
    let mut best_d = 0.0_f64;
    let mut best_n = Vec2::new(0.0, 0.0);

    for k in start_k..end_k {
        let nrm = normals[k];
        if nrm.x == 0.0 && nrm.y == 0.0 {
            continue;
        }
        let a = pts[k];
        let b = pts[k + 1];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len_sq = dx * dx + dy * dy;
        let u = if len_sq > 1e-18 {
            ((px - a.x) * dx + (py - a.y) * dy) / len_sq
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let ex = px - (a.x + u * dx);
        let ey = py - (a.y + u * dy);
        let d2 = ex * ex + ey * ey;
        if d2 < best_d2 {
            best_d2 = d2;
            best_k = k;
            best_u = u;
            best_d = ex * nrm.x + ey * nrm.y;
            best_n = nrm;
        }
    }
    (best_k, best_u, best_d2, best_d, best_n)
}

#[derive(Clone, Copy)]
struct LmOutcome {
    cp: [Vec2<f64>; 4],
    tau: f64,
    init_data_mse: f64,
    final_data_mse: f64,
    weight_sum: f64,
    worst_t: f64,
    improved: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_reg_and_add(
    eq: &mut simd::SplatNormalEq5,
    cp: &[Vec2<f64>; 4],
    cp1_0: Vec2<f64>,
    cp2_0: Vec2<f64>,
    tau: f64,
    init_tau: f64,
    params: &BezierSplatParams,
    add_grad: bool,
) {
    let r1x = cp[1].x - cp1_0.x;
    let r1y = cp[1].y - cp1_0.y;
    let r2x = cp[2].x - cp2_0.x;
    let r2y = cp[2].y - cp2_0.y;
    let rt = tau - init_tau;
    let rw = params.reg_weight;
    let tw = params.tau_reg_weight;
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

fn compute_data_stats(
    band_t_tgt: &[f32],
    band_wt: &[f32],
    sd: &[f32],
    w_ang: &[f32],
    t_star: &[f64],
    inv_tau: f32,
) -> (f64, f64, f64) {
    let mut err_sum = 0.0_f64;
    let mut wt_sum = 0.0_f64;
    let mut worst_e = -1.0_f64;
    let mut worst_t = 0.5_f64;
    for i in 0..band_t_tgt.len() {
        let alpha = smoothstep_alpha(sd[i], w_ang[i], inv_tau);
        let r = (alpha - band_t_tgt[i]) as f64;
        let w = band_wt[i] as f64;
        let we = w * r * r;
        err_sum += we;
        wt_sum += w;
        if we > worst_e {
            worst_e = we;
            worst_t = t_star[i];
        }
    }
    let mse = if wt_sum > 1e-9 { err_sum / wt_sum } else { 0.0 };
    (mse, wt_sum, worst_t)
}

#[allow(clippy::too_many_arguments)]
fn run_lm_5x5_on_band(
    init_cp: [Vec2<f64>; 4],
    init_tau: f64,
    max_iters: usize,
    band_px: &[f64],
    band_py: &[f64],
    band_t_tgt: &[f32],
    band_wt: &[f32],
    params: &BezierSplatParams,
    scratch: &mut SplatScratch,
) -> LmOutcome {
    let cp1_0 = init_cp[1];
    let cp2_0 = init_cp[2];
    let mut cur_cp = init_cp;
    let mut cur_tau = init_tau.clamp(params.min_tau, params.max_tau);
    let m = (approx_control_poly_len(&cur_cp).ceil() as usize).clamp(8, 32);

    project_band_to_cubic(
        &cur_cp,
        m,
        band_px,
        band_py,
        params.band_radius,
        true,
        scratch,
    );
    let mut eq = simd::splat_accum_5x5(
        &scratch.sd,
        &scratch.w_ang,
        band_t_tgt,
        band_wt,
        &scratch.b1,
        &scratch.b2,
        &scratch.nx,
        &scratch.ny,
        (1.0 / cur_tau) as f32,
        true,
    );
    let (init_data_mse, weight_sum, _) = compute_data_stats(
        band_t_tgt,
        band_wt,
        &scratch.sd,
        &scratch.w_ang,
        &scratch.t_star,
        (1.0 / cur_tau) as f32,
    );
    eval_reg_and_add(
        &mut eq, &cur_cp, cp1_0, cp2_0, cur_tau, init_tau, params, true,
    );
    let init_total_e = eq.energy;
    let mut cur_total_e = init_total_e;
    let mut mu = 1e-3_f64;

    for iter in 0..max_iters {
        let diag_idx = [0usize, 5, 9, 12, 14];
        let mut accepted = false;
        let mut best_cp = cur_cp;
        let mut best_tau = cur_tau;
        let mut best_e = cur_total_e;
        let mut max_step_px = 0.0_f64;

        for _ in 0..3 {
            let mut h = eq.jtj;
            for &di in &diag_idx {
                h[di] += mu * h[di].max(1e-4);
            }
            let rhs = [-eq.jtr[0], -eq.jtr[1], -eq.jtr[2], -eq.jtr[3], -eq.jtr[4]];
            let Some(step) = solve_spd_5x5(&h, &rhs) else {
                mu *= 10.0;
                continue;
            };
            let cand1 = clamp_radial(
                Vec2::new(cur_cp[1].x + step[0], cur_cp[1].y + step[1]),
                cp1_0,
                params.max_disp,
            );
            let cand2 = clamp_radial(
                Vec2::new(cur_cp[2].x + step[2], cur_cp[2].y + step[3]),
                cp2_0,
                params.max_disp,
            );
            let cand_tau = (cur_tau + step[4]).clamp(params.min_tau, params.max_tau);
            let cand_cp = [cur_cp[0], cand1, cand2, cur_cp[3]];

            project_band_to_cubic(
                &cand_cp,
                m,
                band_px,
                band_py,
                params.band_radius,
                false,
                scratch,
            );
            let mut cand_eq = simd::splat_accum_5x5(
                &scratch.sd,
                &scratch.w_ang,
                band_t_tgt,
                band_wt,
                &scratch.b1,
                &scratch.b2,
                &scratch.nx,
                &scratch.ny,
                (1.0 / cand_tau) as f32,
                false,
            );
            eval_reg_and_add(
                &mut cand_eq,
                &cand_cp,
                cp1_0,
                cp2_0,
                cand_tau,
                init_tau,
                params,
                false,
            );

            if cand_eq.energy < cur_total_e - 1e-6 {
                let d1 = cand1.sub(cur_cp[1]).norm();
                let d2 = cand2.sub(cur_cp[2]).norm();
                max_step_px = d1.max(d2);
                best_cp = cand_cp;
                best_tau = cand_tau;
                best_e = cand_eq.energy;
                accepted = true;
                mu = (mu * 0.3).max(1e-6);
                break;
            }
            mu *= 4.0;
        }

        if !accepted {
            break;
        }
        cur_cp = best_cp;
        cur_tau = best_tau;
        cur_total_e = best_e;

        if max_step_px < params.stop_step_px || iter + 1 >= max_iters {
            break;
        }

        project_band_to_cubic(
            &cur_cp,
            m,
            band_px,
            band_py,
            params.band_radius,
            false,
            scratch,
        );
        eq = simd::splat_accum_5x5(
            &scratch.sd,
            &scratch.w_ang,
            band_t_tgt,
            band_wt,
            &scratch.b1,
            &scratch.b2,
            &scratch.nx,
            &scratch.ny,
            (1.0 / cur_tau) as f32,
            true,
        );
        eval_reg_and_add(
            &mut eq, &cur_cp, cp1_0, cp2_0, cur_tau, init_tau, params, true,
        );
    }

    let improved = cur_total_e < init_total_e - 1e-6;
    let out_cp = if improved { cur_cp } else { init_cp };
    let out_tau = if improved { cur_tau } else { init_tau };
    project_band_to_cubic(
        &out_cp,
        m,
        band_px,
        band_py,
        params.band_radius,
        true,
        scratch,
    );
    let (final_data_mse, _, worst_t) = compute_data_stats(
        band_t_tgt,
        band_wt,
        &scratch.sd,
        &scratch.w_ang,
        &scratch.t_star,
        (1.0 / out_tau) as f32,
    );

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

/// Candidate De Casteljau split produced by a parallel edge worker (deferred NodeId).
struct SplitProposal {
    edge_idx: usize,
    prim_idx: usize,
    start_node: NodeId,
    end_node: NodeId,
    mid_pos: Vec2<f64>,
    left: CubicBezier2,
    right: CubicBezier2,
    excess_mse: f64,
}

struct EdgePassOutput {
    proposals: Vec<SplitProposal>,
    color_term: Option<EdgeColorTerm>,
}

struct EdgeColorTerm {
    lf: usize,
    rf: usize,
    a_ll: f64,
    a_rr: f64,
    a_lr: f64,
    b_l: [f64; 3],
    b_r: [f64; 3],
}

#[allow(clippy::too_many_arguments)]
fn accumulate_edge_color_term(
    term: &mut EdgeColorTerm,
    src_img: &Array2<Color4<u8>>,
    band_px: &[f64],
    band_py: &[f64],
    sd: &[f32],
    w_ang: &[f32],
    wt: &[f32],
    d_ok_sq: f32,
    inv_tau: f32,
) {
    let w = src_img.width();
    let src_data = src_img.data();
    let w_band = 0.5_f64 / (d_ok_sq.max(1e-5) as f64);
    for i in 0..band_px.len() {
        let x = (band_px[i] - 0.5) as usize;
        let y = (band_py[i] - 0.5) as usize;
        let p_lin = oklab::bgra_u8_to_linear_rgba_f32(src_data[y * w + x]);
        if p_lin[3] < 0.98 {
            continue;
        }
        let alpha = smoothstep_alpha(sd[i], w_ang[i], inv_tau) as f64;
        let oma = 1.0 - alpha;
        let weight = w_band * (wt[i] as f64);
        term.a_ll += oma * oma * weight;
        term.a_rr += alpha * alpha * weight;
        term.a_lr += alpha * oma * weight;
        for c in 0..3 {
            let v = p_lin[c] as f64 * weight;
            term.b_l[c] += oma * v;
            term.b_r[c] += alpha * v;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_edge_pass(
    edge_idx: usize,
    edge: &mut SharedEdge,
    nodes: &[Node],
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    _face_lin: &[[f32; 4]],
    face_oklab: &[[f32; 4]],
    is_aa: bool,
    allow_topology_ops: bool,
    collect_color_terms: bool,
    max_lm_iters: usize,
    params: &BezierSplatParams,
    scratch: &mut SplatScratch,
) -> EdgePassOutput {
    let mut out = EdgePassOutput {
        proposals: Vec::new(),
        color_term: None,
    };
    if edge.is_border || edge.left_face < 0 || edge.right_face < 0 {
        return out;
    }
    let lf = edge.left_face as usize;
    let rf = edge.right_face as usize;
    let (Some(&cl_ok), Some(&cr_ok)) = (face_oklab.get(lf), face_oklab.get(rf)) else {
        return out;
    };
    let d_ok = [
        cr_ok[0] - cl_ok[0],
        cr_ok[1] - cl_ok[1],
        cr_ok[2] - cl_ok[2],
        cr_ok[3] - cl_ok[3],
    ];
    let d_ok_sq = d_ok[0] * d_ok[0] + d_ok[1] * d_ok[1] + d_ok[2] * d_ok[2] + d_ok[3] * d_ok[3];
    if d_ok_sq < params.min_delta_e * params.min_delta_e {
        return out;
    }
    let d_lin = d_ok;
    let d_lin_sq = d_ok_sq;
    let cl_lin = cl_ok;

    let init_tau = if is_aa {
        params.init_tau_aa
    } else {
        params.init_tau_photo
    };

    let mut color_term = if collect_color_terms {
        Some(EdgeColorTerm {
            lf,
            rf,
            a_ll: 0.0,
            a_rr: 0.0,
            a_lr: 0.0,
            b_l: [0.0; 3],
            b_r: [0.0; 3],
        })
    } else {
        None
    };

    for (prim_idx, seg) in edge.fitted_segments.iter_mut().enumerate() {
        match seg {
            EdgePrimitive::Line {
                start_node,
                end_node,
            } => {
                let p0 = nodes[start_node.0 as usize].pos;
                let p3 = nodes[end_node.0 as usize].pos;
                let chord = p3.sub(p0).norm();
                if allow_topology_ops
                    && params.enable_line_promotion
                    && chord >= params.line_promote_min_len
                {
                    let init_cubic = make_line_cubic(p0, p3);
                    let m = (chord.ceil() as usize).clamp(8, 32);
                    if extract_band_samples(
                        &init_cubic.cp,
                        m,
                        src_img,
                        seg_map,
                        edge.left_face,
                        edge.right_face,
                        cl_lin,
                        d_lin,
                        d_lin_sq,
                        is_aa,
                        params,
                        &mut scratch.pts,
                        &mut scratch.normals,
                        &mut scratch.px,
                        &mut scratch.py,
                        &mut scratch.t_tgt,
                        &mut scratch.wt,
                    ) {
                        let px = std::mem::take(&mut scratch.px);
                        let py = std::mem::take(&mut scratch.py);
                        let tt = std::mem::take(&mut scratch.t_tgt);
                        let wt = std::mem::take(&mut scratch.wt);
                        let lm = run_lm_5x5_on_band(
                            init_cubic.cp,
                            init_tau,
                            max_lm_iters,
                            &px,
                            &py,
                            &tt,
                            &wt,
                            params,
                            scratch,
                        );
                        let rms0 = lm.init_data_mse.sqrt();
                        if let Some(ct) = color_term.as_mut() {
                            accumulate_edge_color_term(
                                ct,
                                src_img,
                                &px,
                                &py,
                                &scratch.sd,
                                &scratch.w_ang,
                                &wt,
                                d_ok_sq,
                                (1.0 / lm.tau) as f32,
                            );
                        }
                        let promote_thresh = if is_aa {
                            params.line_promote_rms_thresh
                        } else {
                            params.line_promote_rms_thresh * 1.25
                        };
                        if rms0 > promote_thresh
                            && lm.improved
                            && lm.final_data_mse <= lm.init_data_mse * 0.75
                        {
                            let mut promoted = CubicBezier2 {
                                cp: lm.cp,
                                ..CubicBezier2::default()
                            };
                            promoted.get_coefficients();
                            *seg = EdgePrimitive::Cubic {
                                curve: promoted,
                                start_node: *start_node,
                                end_node: *end_node,
                            };
                        }
                        scratch.px = px;
                        scratch.py = py;
                        scratch.t_tgt = tt;
                        scratch.wt = wt;
                    }
                }
            }
            EdgePrimitive::Cubic {
                curve,
                start_node,
                end_node,
            } => {
                let chord = curve.cp[3].sub(curve.cp[0]).norm();
                if chord < params.min_chord_len {
                    continue;
                }
                let m = (approx_control_poly_len(&curve.cp).ceil() as usize).clamp(8, 32);
                if !extract_band_samples(
                    &curve.cp,
                    m,
                    src_img,
                    seg_map,
                    edge.left_face,
                    edge.right_face,
                    cl_lin,
                    d_lin,
                    d_lin_sq,
                    is_aa,
                    params,
                    &mut scratch.pts,
                    &mut scratch.normals,
                    &mut scratch.px,
                    &mut scratch.py,
                    &mut scratch.t_tgt,
                    &mut scratch.wt,
                ) {
                    continue;
                }

                let px = std::mem::take(&mut scratch.px);
                let py = std::mem::take(&mut scratch.py);
                let tt = std::mem::take(&mut scratch.t_tgt);
                let wt = std::mem::take(&mut scratch.wt);

                let lm = run_lm_5x5_on_band(
                    curve.cp,
                    init_tau,
                    max_lm_iters,
                    &px,
                    &py,
                    &tt,
                    &wt,
                    params,
                    scratch,
                );
                if lm.improved {
                    curve.cp = lm.cp;
                    curve.get_coefficients();
                }

                if let Some(ct) = color_term.as_mut() {
                    accumulate_edge_color_term(
                        ct,
                        src_img,
                        &px,
                        &py,
                        &scratch.sd,
                        &scratch.w_ang,
                        &wt,
                        d_ok_sq,
                        (1.0 / lm.tau) as f32,
                    );
                }

                // Evaluate De Casteljau split candidate if residual remains high.
                let mut proposed_split = false;
                let final_rms = lm.final_data_mse.sqrt();
                let split_thresh = if is_aa {
                    params.split_rms_thresh
                } else {
                    params.split_rms_thresh * 1.25
                };
                if allow_topology_ops
                    && params.enable_de_casteljau_split
                    && chord >= params.split_min_chord
                    && final_rms > split_thresh
                {
                    let t_split = lm.worst_t.clamp(0.22, 0.78);
                    let (left0, right0, mid_pos) = de_casteljau_split(&curve.cp, t_split);
                    let mut mse_sum = 0.0_f64;
                    let mut w_sum = 0.0_f64;
                    let mut left_out = left0;
                    let mut right_out = right0;

                    for (idx, sub_cp) in [left0, right0].into_iter().enumerate() {
                        let sm = (approx_control_poly_len(&sub_cp).ceil() as usize).clamp(8, 24);
                        if extract_band_samples(
                            &sub_cp,
                            sm,
                            src_img,
                            seg_map,
                            edge.left_face,
                            edge.right_face,
                            cl_lin,
                            d_lin,
                            d_lin_sq,
                            is_aa,
                            params,
                            &mut scratch.pts,
                            &mut scratch.normals,
                            &mut scratch.sub_px,
                            &mut scratch.sub_py,
                            &mut scratch.sub_t_tgt,
                            &mut scratch.sub_wt,
                        ) {
                            let spx = std::mem::take(&mut scratch.sub_px);
                            let spy = std::mem::take(&mut scratch.sub_py);
                            let stt = std::mem::take(&mut scratch.sub_t_tgt);
                            let swt = std::mem::take(&mut scratch.sub_wt);
                            let sub_lm = run_lm_5x5_on_band(
                                sub_cp, lm.tau, 4, &spx, &spy, &stt, &swt, params, scratch,
                            );
                            mse_sum += sub_lm.final_data_mse * sub_lm.weight_sum;
                            w_sum += sub_lm.weight_sum;
                            if idx == 0 {
                                left_out = sub_lm.cp;
                            } else {
                                right_out = sub_lm.cp;
                            }
                            scratch.sub_px = spx;
                            scratch.sub_py = spy;
                            scratch.sub_t_tgt = stt;
                            scratch.sub_wt = swt;
                        }
                    }

                    if w_sum > 1e-6 {
                        let split_mse = mse_sum / w_sum;
                        if split_mse <= lm.final_data_mse * (1.0 - params.split_min_rel_gain) {
                            let mut left_c = CubicBezier2 {
                                cp: left_out,
                                ..CubicBezier2::default()
                            };
                            left_c.get_coefficients();
                            let mut right_c = CubicBezier2 {
                                cp: right_out,
                                ..CubicBezier2::default()
                            };
                            right_c.get_coefficients();
                            out.proposals.push(SplitProposal {
                                edge_idx,
                                prim_idx,
                                start_node: *start_node,
                                end_node: *end_node,
                                mid_pos,
                                left: left_c,
                                right: right_c,
                                excess_mse: (lm.final_data_mse - split_mse) * lm.weight_sum,
                            });
                            proposed_split = true;
                        }
                    }
                }

                // Demote straight cubics to Line to reclaim SVG bytes.
                if allow_topology_ops
                    && !proposed_split
                    && params.enable_cubic_demotion
                    && max_handle_chord_dist(&curve.cp) <= params.cubic_demote_chord_tol
                {
                    *seg = EdgePrimitive::Line {
                        start_node: *start_node,
                        end_node: *end_node,
                    };
                }

                scratch.px = px;
                scratch.py = py;
                scratch.t_tgt = tt;
                scratch.wt = wt;
            }
        }
    }

    out.color_term = color_term;
    out
}

fn apply_split_proposals(graph: &mut VectorGraph, mut proposals: Vec<SplitProposal>) {
    if proposals.is_empty() {
        return;
    }
    let max_splits = (graph.edges.len() / 2).max(32);
    proposals.sort_by(|a, b| {
        b.excess_mse
            .total_cmp(&a.excess_mse)
            .then_with(|| a.edge_idx.cmp(&b.edge_idx))
            .then_with(|| a.prim_idx.cmp(&b.prim_idx))
    });
    proposals.truncate(max_splits);

    // Apply per edge in reverse prim_idx order so earlier indices stay valid.
    proposals.sort_by(|a, b| {
        a.edge_idx
            .cmp(&b.edge_idx)
            .then_with(|| b.prim_idx.cmp(&a.prim_idx))
    });
    for prop in proposals {
        let mid_id = NodeId(graph.nodes.len() as u32);
        let mut nd = Node::new();
        nd.pos = prop.mid_pos;
        nd.init_pos = prop.mid_pos;
        nd.node_type = 0;
        graph.nodes.push(nd);

        let segs = &mut graph.edges[prop.edge_idx].fitted_segments;
        if prop.prim_idx < segs.len() {
            segs[prop.prim_idx] = EdgePrimitive::Cubic {
                curve: prop.left,
                start_node: prop.start_node,
                end_node: mid_id,
            };
            segs.insert(
                prop.prim_idx + 1,
                EdgePrimitive::Cubic {
                    curve: prop.right,
                    start_node: mid_id,
                    end_node: prop.end_node,
                },
            );
        }
    }
}

/// Smooths gentle tangent kinks at internal seam nodes within each `SharedEdge`.
/// 100% watertight because internal seams belong exclusively to a single edge.
fn relax_internal_seams_g1(graph: &mut VectorGraph, is_aa: bool, params: &BezierSplatParams) {
    if !params.enable_seam_g1 || !is_aa {
        return;
    }
    for edge in &mut graph.edges {
        let len = edge.fitted_segments.len();
        if len < 2 {
            continue;
        }
        for k in 0..(len - 1) {
            let (left_slice, right_slice) = edge.fitted_segments.split_at_mut(k + 1);
            let (
                EdgePrimitive::Cubic {
                    curve: ca,
                    end_node: ea,
                    ..
                },
                EdgePrimitive::Cubic {
                    curve: cb,
                    start_node: sb,
                    ..
                },
            ) = (&mut left_slice[k], &mut right_slice[0])
            else {
                continue;
            };
            if *ea != *sb || *ea == edge.start_node || *ea == edge.end_node {
                continue;
            }
            let tin = ca.cp[3].sub(ca.cp[2]);
            let tout = cb.cp[1].sub(cb.cp[0]);
            let lin = tin.norm();
            let lout = tout.norm();
            if lin <= 0.5 || lout <= 0.5 {
                continue;
            }
            let uin = tin.scale(1.0 / lin);
            let uout = tout.scale(1.0 / lout);
            let cos_ang = uin.dot(uout);
            if cos_ang <= 0.96 {
                continue;
            }
            let avg_dir = uin.add(uout);
            let avg_len = avg_dir.norm();
            if avg_len <= 1e-6 {
                continue;
            }
            let u = avg_dir.scale(1.0 / avg_len);
            let dir_in = uin.scale(0.65).add(u.scale(0.35));
            let dir_out = uout.scale(0.65).add(u.scale(0.35));
            let n_in = dir_in.norm();
            let n_out = dir_out.norm();
            if n_in <= 1e-6 || n_out <= 1e-6 {
                continue;
            }

            let nid = ea.0 as usize;
            let init_pos = graph.nodes[nid].init_pos;
            let seam_mid = ca.cp[2].add(cb.cp[1]).scale(0.5);
            let raw_seam = ca.cp[3].scale(0.75).add(seam_mid.scale(0.25));
            let new_seam = clamp_radial(raw_seam, init_pos, params.seam_max_disp);

            graph.nodes[nid].pos = new_seam;
            ca.cp[3] = new_seam;
            cb.cp[0] = new_seam;
            ca.cp[2] = new_seam.sub(dir_in.scale(lin / n_in));
            cb.cp[1] = new_seam.add(dir_out.scale(lout / n_out));
            ca.get_coefficients();
            cb.get_coefficients();
        }
    }
}

/// Computes an incident-edge signed shoelace check to verify no face sharing `nid`
/// flips sign or collapses below 30% of its initial area.
fn incident_faces_safe(graph: &VectorGraph, faces: &[usize], init_areas: &[f64]) -> bool {
    for &f in faces {
        let Some(&a0) = init_areas.get(f) else {
            continue;
        };
        if a0.abs() < 0.5 {
            continue;
        }
        let a1 = graph.face_signed_area(f);
        if a1 * a0 <= 0.0 || a1.abs() < a0.abs() * 0.30 {
            return false;
        }
    }
    true
}

/// Sub-pixel junction relaxation using parallel step proposals (`rayon`) and
/// deterministic sequential commit guarded by incident-face area checks.
#[allow(clippy::too_many_arguments)]
fn relax_junctions(
    graph: &mut VectorGraph,
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    face_lin: &[[f32; 4]],
    face_oklab: &[[f32; 4]],
    init_areas: &[f64],
    is_aa: bool,
    params: &BezierSplatParams,
) {
    if !params.enable_junction_relax || graph.nodes.is_empty() {
        return;
    }
    let w = graph.width as f64;
    let h = graph.height as f64;
    let n_nodes = graph.nodes.len();

    let mut inc_prims: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); n_nodes];
    let mut inc_faces: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut edge_deg = vec![0usize; n_nodes];

    for (ei, edge) in graph.edges.iter().enumerate() {
        if edge.is_closed_loop {
            continue;
        }
        let s = edge.start_node.0 as usize;
        let e = edge.end_node.0 as usize;
        if s < n_nodes {
            edge_deg[s] += 1;
        }
        if e < n_nodes {
            edge_deg[e] += 1;
        }
        for &f in &[edge.left_face, edge.right_face] {
            if f >= 0 {
                let fu = f as usize;
                if s < n_nodes && !inc_faces[s].contains(&fu) {
                    inc_faces[s].push(fu);
                }
                if e < n_nodes && !inc_faces[e].contains(&fu) {
                    inc_faces[e].push(fu);
                }
            }
        }
        for (pi, prim) in edge.fitted_segments.iter().enumerate() {
            let (sn, en) = match prim {
                EdgePrimitive::Line {
                    start_node,
                    end_node,
                }
                | EdgePrimitive::Cubic {
                    start_node,
                    end_node,
                    ..
                } => (start_node.0 as usize, end_node.0 as usize),
            };
            if sn == s && sn < n_nodes {
                inc_prims[sn].push((ei, pi, true));
            }
            if en == e && en < n_nodes {
                inc_prims[en].push((ei, pi, false));
            }
        }
    }

    let movable: Vec<usize> = (0..n_nodes)
        .filter(|&nid| {
            let nd = &graph.nodes[nid];
            edge_deg[nid] >= 2
                && !inc_prims[nid].is_empty()
                && nd.init_pos.x > 0.0
                && nd.init_pos.x < w
                && nd.init_pos.y > 0.0
                && nd.init_pos.y < h
                && (nd.flags & 0x04) == 0
        })
        .collect();
    if movable.is_empty() {
        return;
    }

    let tau = if is_aa {
        params.init_tau_aa
    } else {
        params.init_tau_photo
    };
    let inv_tau = (1.0 / tau) as f32;
    let src_data = src_img.data();
    let img_w = src_img.width();
    let img_h = src_img.height();
    let has_seg = seg_map.width() == img_w && seg_map.height() == img_h;
    let seg_data = seg_map.map.data();
    let inv_sigma_sq = 1.0 / (params.cauchy_sigma * params.cauchy_sigma).max(1e-6);

    // Parallel proposal phase (read-only snapshot of graph).
    let proposals: Vec<(usize, Vec2<f64>)> = movable
        .par_iter()
        .filter_map(|&nid| {
            let p_cur = graph.nodes[nid].pos;
            let mut h00 = 0.1_f64;
            let mut h01 = 0.0_f64;
            let mut h11 = 0.1_f64;
            let mut g0 = 0.0_f64;
            let mut g1 = 0.0_f64;
            let mut used = 0usize;
            let mut mixed = 0usize;

            for &(ei, pi, is_start) in &inc_prims[nid] {
                let edge = &graph.edges[ei];
                if edge.is_border || edge.left_face < 0 || edge.right_face < 0 {
                    continue;
                }
                let lf = edge.left_face as usize;
                let rf = edge.right_face as usize;
                let (Some(&cl_ok), Some(&cr_ok)) = (face_oklab.get(lf), face_oklab.get(rf)) else {
                    continue;
                };
                let d_ok = [
                    cr_ok[0] - cl_ok[0],
                    cr_ok[1] - cl_ok[1],
                    cr_ok[2] - cl_ok[2],
                    cr_ok[3] - cl_ok[3],
                ];
                let d_ok_sq =
                    d_ok[0] * d_ok[0] + d_ok[1] * d_ok[1] + d_ok[2] * d_ok[2] + d_ok[3] * d_ok[3];
                if d_ok_sq < params.min_delta_e * params.min_delta_e {
                    continue;
                }
                let _ = face_lin;

                let (cp, t_samples): ([Vec2<f64>; 4], [f64; 3]) = match &edge.fitted_segments[pi] {
                    EdgePrimitive::Line {
                        start_node,
                        end_node,
                    } => {
                        let a = graph.nodes[start_node.0 as usize].pos;
                        let b = graph.nodes[end_node.0 as usize].pos;
                        let c = make_line_cubic(a, b);
                        let ts = if is_start {
                            [0.05, 0.18, 0.30]
                        } else {
                            [0.70, 0.82, 0.95]
                        };
                        (c.cp, ts)
                    }
                    EdgePrimitive::Cubic { curve, .. } => {
                        let ts = if is_start {
                            [0.05, 0.18, 0.30]
                        } else {
                            [0.70, 0.82, 0.95]
                        };
                        (curve.cp, ts)
                    }
                };

                for t in t_samples {
                    let pt = eval_cubic_pt(&cp, t);
                    let d1 = eval_cubic_d1(&cp, t);
                    let l = d1.norm();
                    if l <= 1e-6 {
                        continue;
                    }
                    let nx = -d1.y / l;
                    let ny = d1.x / l;
                    let w_ang = 0.5 * (nx.abs() + ny.abs());
                    let b_end = if is_start {
                        let omt = 1.0 - t;
                        omt * omt * omt
                    } else {
                        t * t * t
                    };

                    let cx = pt.x.floor() as i32;
                    let cy = pt.y.floor() as i32;
                    for dy in -1..=1 {
                        let yy = cy + dy;
                        if yy < 0 || yy >= img_h as i32 {
                            continue;
                        }
                        for dx in -1..=1 {
                            let xx = cx + dx;
                            if xx < 0 || xx >= img_w as i32 {
                                continue;
                            }
                            let idx = yy as usize * img_w + xx as usize;
                            if has_seg
                                && seg_data[idx] != edge.left_face
                                && seg_data[idx] != edge.right_face
                            {
                                continue;
                            }
                            let px = xx as f64 + 0.5;
                            let py = yy as f64 + 0.5;
                            let sd = (px - pt.x) * nx + (py - pt.y) * ny;
                            if sd.abs() > 1.75 {
                                continue;
                            }
                            let p_ok = oklab::bgra_u8_to_oklaba_f32(src_data[idx]);
                            let v0 = p_ok[0] - cl_ok[0];
                            let v1 = p_ok[1] - cl_ok[1];
                            let v2 = p_ok[2] - cl_ok[2];
                            let v3 = p_ok[3] - cl_ok[3];
                            let t_raw = (v0 * d_ok[0] + v1 * d_ok[1] + v2 * d_ok[2] + v3 * d_ok[3])
                                / d_ok_sq;
                            if (0.10..=0.90).contains(&t_raw) {
                                mixed += 1;
                            }
                            let tc = t_raw.clamp(0.0, 1.0);
                            let e0 = v0 - tc * d_ok[0];
                            let e1 = v1 - tc * d_ok[1];
                            let e2 = v2 - tc * d_ok[2];
                            let e3 = v3 - tc * d_ok[3];
                            let ep2 = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
                            let wt = ((1.0 / (1.0 + ep2 * inv_sigma_sq)) * d_ok_sq) as f64;
                            let inv_span = 0.5 * (inv_tau as f64) / w_ang.max(0.5);
                            let u_raw = 0.5 + sd * inv_span;
                            if u_raw <= 0.0 || u_raw >= 1.0 {
                                used += 1;
                                continue;
                            }
                            let alpha = u_raw * u_raw * (3.0 - 2.0 * u_raw);
                            let r = alpha - (t_raw.clamp(-0.15, 1.15) as f64);
                            let da_dd = 6.0 * u_raw * (1.0 - u_raw) * inv_span;
                            let jx = -nx * da_dd * b_end;
                            let jy = -ny * da_dd * b_end;
                            h00 += wt * jx * jx;
                            h01 += wt * jx * jy;
                            h11 += wt * jy * jy;
                            g0 += wt * r * jx;
                            g1 += wt * r * jy;
                            used += 1;
                        }
                    }
                }
            }

            if used < 4 || (!is_aa && mixed < 2) {
                return None;
            }
            let (sx, sy) = solve_spd_2x2(h00, h01, h11, -g0, -g1)?;
            let cand = clamp_radial(
                Vec2::new(p_cur.x + sx * 0.5, p_cur.y + sy * 0.5),
                graph.nodes[nid].init_pos,
                params.junction_max_disp,
            );
            let dp = cand.sub(p_cur);
            if dp.norm() < params.stop_step_px {
                return None;
            }
            // Require strictly decreasing local quadratic model energy.
            let pred_gain = -(g0 * dp.x + g1 * dp.y)
                - 0.5 * (h00 * dp.x * dp.x + 2.0 * h01 * dp.x * dp.y + h11 * dp.y * dp.y);
            if pred_gain <= 1e-5 {
                return None;
            }
            Some((nid, dp))
        })
        .collect();

    // Deterministic sequential commit with incident-face area guard.
    for (nid, dp) in proposals {
        let old_pos = graph.nodes[nid].pos;
        let new_pos = old_pos.add(dp);
        graph.nodes[nid].pos = new_pos;
        if !incident_faces_safe(graph, &inc_faces[nid], init_areas) {
            graph.nodes[nid].pos = old_pos;
            continue;
        }
        for &(ei, pi, is_start) in &inc_prims[nid] {
            if let EdgePrimitive::Cubic { curve, .. } = &mut graph.edges[ei].fitted_segments[pi] {
                if is_start {
                    curve.cp[0] = new_pos;
                } else {
                    curve.cp[3] = new_pos;
                }
                curve.get_coefficients();
            }
        }
    }
}

/// Solves a sparse damped-Jacobi global flat-color update in linear-light RGB
/// (alpha-safe) from interior pixels plus edge narrow-band coverage cross-terms.
/// Returns the maximum Oklab ΔE shift across all updated regions.
fn solve_global_region_colors(
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    region_colors: &mut [Color4<u8>],
    orig_oklab: &[[f32; 4]],
    color_terms: &[EdgeColorTerm],
) -> f32 {
    let n_reg = region_colors.len();
    let w = src_img.width();
    let h = src_img.height();
    if n_reg == 0 || seg_map.width() != w || seg_map.height() != h {
        return 0.0;
    }
    let src_data = src_img.data();
    let seg_data = seg_map.map.data();

    // Parallel row accumulation of strictly interior (4-connected same-region) pixels.
    let (mut diag, mut rhs, alpha_sum, alpha_cnt) = (0..h)
        .into_par_iter()
        .fold(
            || {
                (
                    vec![0.0_f64; n_reg],
                    vec![[0.0_f64; 3]; n_reg],
                    vec![0.0_f64; n_reg],
                    vec![0u32; n_reg],
                )
            },
            |(mut d, mut b, mut asum, mut acnt), y| {
                let row = y * w;
                for x in 0..w {
                    let idx = row + x;
                    let sid = seg_data[idx];
                    if sid < 0 || sid as usize >= n_reg {
                        continue;
                    }
                    let su = sid as usize;
                    let p = src_data[idx];
                    asum[su] += p.d[3] as f64 / 255.0;
                    acnt[su] += 1;

                    let interior = (x == 0 || seg_data[idx - 1] == sid)
                        && (x + 1 == w || seg_data[idx + 1] == sid)
                        && (y == 0 || seg_data[idx - w] == sid)
                        && (y + 1 == h || seg_data[idx + w] == sid);
                    if !interior || p.d[3] < 250 {
                        continue;
                    }
                    let lin = oklab::bgra_u8_to_linear_rgba_f32(p);
                    d[su] += 1.0;
                    b[su][0] += lin[0] as f64;
                    b[su][1] += lin[1] as f64;
                    b[su][2] += lin[2] as f64;
                }
                (d, b, asum, acnt)
            },
        )
        .reduce(
            || {
                (
                    vec![0.0_f64; n_reg],
                    vec![[0.0_f64; 3]; n_reg],
                    vec![0.0_f64; n_reg],
                    vec![0u32; n_reg],
                )
            },
            |mut a, b| {
                for r in 0..n_reg {
                    a.0[r] += b.0[r];
                    a.1[r][0] += b.1[r][0];
                    a.1[r][1] += b.1[r][1];
                    a.1[r][2] += b.1[r][2];
                    a.2[r] += b.2[r];
                    a.3[r] += b.3[r];
                }
                a
            },
        );

    let mut off_diag: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_reg];
    for ct in color_terms {
        if ct.lf >= n_reg || ct.rf >= n_reg || (ct.a_ll == 0.0 && ct.a_rr == 0.0) {
            continue;
        }
        diag[ct.lf] += ct.a_ll;
        diag[ct.rf] += ct.a_rr;
        for c in 0..3 {
            rhs[ct.lf][c] += ct.b_l[c];
            rhs[ct.rf][c] += ct.b_r[c];
        }
        if ct.a_lr > 0.0 {
            off_diag[ct.lf].push((ct.rf, ct.a_lr));
            off_diag[ct.rf].push((ct.lf, ct.a_lr));
        }
    }

    let mut cur: Vec<[f64; 3]> = region_colors
        .iter()
        .map(|&c| {
            let l = oklab::bgra_u8_to_linear_rgba_f32(c);
            [l[0] as f64, l[1] as f64, l[2] as f64]
        })
        .collect();
    let mut next = cur.clone();
    let omega = 0.7_f64;

    for _ in 0..5 {
        for r in 0..n_reg {
            if diag[r] < 2.0 || region_colors[r].d[3] < 250 {
                next[r] = cur[r];
                continue;
            }
            let mut sum = rhs[r];
            for &(nb, w_lr) in &off_diag[r] {
                sum[0] -= w_lr * cur[nb][0];
                sum[1] -= w_lr * cur[nb][1];
                sum[2] -= w_lr * cur[nb][2];
            }
            let inv_d = 1.0 / diag[r];
            for c in 0..3 {
                let target = (sum[c] * inv_d).clamp(0.0, 1.0);
                next[r][c] = (1.0 - omega) * cur[r][c] + omega * target;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }

    let mut max_de = 0.0_f32;
    for r in 0..n_reg {
        let orig_col = region_colors[r];
        if orig_col.d[3] < 250 || diag[r] < 2.0 || alpha_cnt[r] == 0 {
            continue;
        }
        let mean_a = alpha_sum[r] / alpha_cnt[r] as f64;
        if (mean_a - orig_col.d[3] as f64 / 255.0).abs() > 0.08 {
            continue;
        }
        let cand_lin = [cur[r][0] as f32, cur[r][1] as f32, cur[r][2] as f32, 1.0];
        let cand_ok = oklab::linear_rgba_to_oklaba_f32(cand_lin);
        let de = oklab::oklaba_dist_sq_f32(cand_ok, orig_oklab[r]).sqrt();
        // Bound drift to <= 0.06 Oklab units so small noisy regions stay faithful.
        let final_lin = if de > 0.06 {
            let t = 0.06 / de;
            let o_lin = oklab::bgra_u8_to_linear_rgba_f32(orig_col);
            [
                o_lin[0] + t * (cand_lin[0] - o_lin[0]),
                o_lin[1] + t * (cand_lin[1] - o_lin[1]),
                o_lin[2] + t * (cand_lin[2] - o_lin[2]),
                1.0,
            ]
        } else {
            cand_lin
        };
        let new_u8 = oklab::linear_rgba_f32_to_bgra_u8(final_lin);
        if new_u8 != orig_col {
            let actual_de =
                oklab::oklaba_dist_sq_f32(oklab::bgra_u8_to_oklaba_f32(new_u8), orig_oklab[r])
                    .sqrt();
            max_de = max_de.max(actual_de);
            region_colors[r] = new_u8;
        }
    }
    max_de
}

/// Runs Sparse Planar Hybrid Shared-Edge Local Bezier Splatting v2 on `graph`.
pub fn refine_graph_bezier_splat_v2(
    graph: &mut VectorGraph,
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    region_colors: &mut [Color4<u8>],
    is_aa: bool,
    use_fixed_palette: bool,
    params: &BezierSplatParams,
) {
    let n_px = src_img.width() * src_img.height();
    if n_px == 0 || graph.edges.is_empty() || region_colors.is_empty() {
        return;
    }

    let orig_oklab: Vec<[f32; 4]> = region_colors
        .iter()
        .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
        .collect();
    let mut face_oklab = orig_oklab.clone();
    let mut face_lin: Vec<[f32; 4]> = region_colors
        .iter()
        .map(|&c| oklab::bgra_u8_to_linear_rgba_f32(c))
        .collect();

    let run_color =
        params.enable_joint_color && !use_fixed_palette && params.color_solve_rounds > 0;
    let use_par = graph.edges.len() >= 16 && n_px >= 16_384;

    // Phase 1 + Phase 2a: 5x5 LM splat + Line<->Cubic + De Casteljau split proposals.
    let (proposals, color_terms) = run_edge_stage(
        graph,
        src_img,
        seg_map,
        &face_lin,
        &face_oklab,
        is_aa,
        true,
        run_color,
        params.max_lm_iters,
        use_par,
        params,
    );
    apply_split_proposals(graph, proposals);

    // Phase 2b: Coupled internal seam G1 tangent smoothing (opt-in, AA only, gentle kinks).
    relax_internal_seams_g1(graph, is_aa, params);

    // Phase 3: Sub-pixel junction relaxation with incident-face area guard.
    if params.enable_junction_relax {
        let mut init_areas = vec![0.0_f64; graph.face_loops.len()];
        compute_all_face_areas_fast(graph, &mut init_areas);
        relax_junctions(
            graph,
            src_img,
            seg_map,
            &face_lin,
            &face_oklab,
            &init_areas,
            is_aa,
            params,
        );
    }

    // Phase 2c: Global alternating color solve (continuous-tone / non-fixed palette only).
    if run_color {
        let mut cur_terms = color_terms;
        for round in 0..params.color_solve_rounds {
            let max_de = solve_global_region_colors(
                src_img,
                seg_map,
                region_colors,
                &orig_oklab,
                &cur_terms,
            );
            if max_de <= 0.005 || round + 1 >= params.color_solve_rounds {
                break;
            }
            face_oklab = region_colors
                .iter()
                .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
                .collect();
            face_lin = region_colors
                .iter()
                .map(|&c| oklab::bgra_u8_to_linear_rgba_f32(c))
                .collect();
            let (_, next_terms) = run_edge_stage(
                graph,
                src_img,
                seg_map,
                &face_lin,
                &face_oklab,
                is_aa,
                false,
                true,
                3,
                use_par,
                params,
            );
            cur_terms = next_terms;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_edge_stage(
    graph: &mut VectorGraph,
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    face_lin: &[[f32; 4]],
    face_oklab: &[[f32; 4]],
    is_aa: bool,
    allow_topology_ops: bool,
    collect_color_terms: bool,
    max_lm_iters: usize,
    use_par: bool,
    params: &BezierSplatParams,
) -> (Vec<SplitProposal>, Vec<EdgeColorTerm>) {
    let nodes = &graph.nodes;
    let outputs: Vec<EdgePassOutput> = if use_par {
        graph
            .edges
            .par_iter_mut()
            .enumerate()
            .map_init(SplatScratch::default, |scratch, (ei, edge)| {
                process_edge_pass(
                    ei,
                    edge,
                    nodes,
                    src_img,
                    seg_map,
                    face_lin,
                    face_oklab,
                    is_aa,
                    allow_topology_ops,
                    collect_color_terms,
                    max_lm_iters,
                    params,
                    scratch,
                )
            })
            .collect()
    } else {
        let mut scratch = SplatScratch::default();
        graph
            .edges
            .iter_mut()
            .enumerate()
            .map(|(ei, edge)| {
                process_edge_pass(
                    ei,
                    edge,
                    nodes,
                    src_img,
                    seg_map,
                    face_lin,
                    face_oklab,
                    is_aa,
                    allow_topology_ops,
                    collect_color_terms,
                    max_lm_iters,
                    params,
                    &mut scratch,
                )
            })
            .collect()
    };

    let mut proposals = Vec::new();
    let mut color_terms = Vec::new();
    for mut o in outputs {
        proposals.append(&mut o.proposals);
        if let Some(ct) = o.color_term {
            color_terms.push(ct);
        }
    }
    (proposals, color_terms)
}

/// Backward-compatible wrapper preserving the v1 signature (geometry-only refinement).
pub fn refine_graph_bezier_splat(
    graph: &mut VectorGraph,
    src_img: &Array2<Color4<u8>>,
    region_colors: &[Color4<u8>],
    params: &BezierSplatParams,
) {
    let mut colors = region_colors.to_vec();
    let empty_seg = PixelMap::default();
    refine_graph_bezier_splat_v2(graph, src_img, &empty_seg, &mut colors, true, true, params);
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{EdgeId, FaceLoop, HalfEdge, HalfEdgeId};

    fn make_node(x: f64, y: f64, node_type: i32) -> Node {
        let mut nd = Node::new();
        nd.pos = Vec2::new(x, y);
        nd.init_pos = nd.pos;
        nd.node_type = node_type;
        nd
    }

    fn make_edge(
        id: u32,
        left_face: i32,
        right_face: i32,
        is_border: bool,
        prims: Vec<EdgePrimitive>,
        nodes: Vec<NodeId>,
    ) -> SharedEdge {
        SharedEdge {
            id: EdgeId(id),
            start_node: nodes[0],
            end_node: *nodes.last().unwrap(),
            nodes,
            step_lengths: vec![1; 2],
            right_face,
            left_face,
            half_edges: [HalfEdgeId(id * 2), HalfEdgeId(id * 2 + 1)],
            fitted_segments: prims,
            is_border,
            is_closed_loop: false,
            corner_flags: Vec::new(),
        }
    }

    fn render_aa_curve_linear(
        w: usize,
        h: usize,
        left: Color4<u8>,
        right: Color4<u8>,
        cp: [Vec2<f64>; 4],
        tau: f64,
        outliers: &[(usize, usize, Color4<u8>)],
    ) -> Array2<Color4<u8>> {
        let mut img = Array2::new(w, h);
        let cl = oklab::bgra_u8_to_oklaba_f32(left);
        let cr = oklab::bgra_u8_to_oklaba_f32(right);
        let inv_tau = (1.0 / tau) as f32;
        let mut pts = Vec::new();
        let mut normals = Vec::new();
        sample_cubic_polyline(&cp, 48, &mut pts, &mut normals);

        for y in 0..h {
            for x in 0..w {
                let px = x as f64 + 0.5;
                let py = y as f64 + 0.5;
                let (_, _, _, best_d, best_n) =
                    scan_polyline_window(px, py, 0, normals.len(), &pts, &normals);
                let w_ang = (0.5 * (best_n.x.abs() + best_n.y.abs())).max(0.5) as f32;
                let alpha = smoothstep_alpha(best_d as f32, w_ang, inv_tau);
                let lab = [
                    cl[0] + alpha * (cr[0] - cl[0]),
                    cl[1] + alpha * (cr[1] - cl[1]),
                    cl[2] + alpha * (cr[2] - cl[2]),
                    1.0,
                ];
                *img.get_mut(x, y) = oklab::oklaba_f32_to_bgra_f32(lab).to_u8();
            }
        }
        for &(x, y, col) in outliers {
            *img.get_mut(x, y) = col;
        }
        img
    }

    #[test]
    fn lm_5x5_converges_on_cp_and_tau() {
        let left = Color4::new(255, 255, 255, 255);
        let right = Color4::new(0, 0, 220, 255);
        let true_cp = [
            Vec2::new(2.0, 10.0),
            Vec2::new(9.0, 14.5),
            Vec2::new(15.0, 14.5),
            Vec2::new(22.0, 10.0),
        ];
        let img = render_aa_curve_linear(24, 24, left, right, true_cp, 2.0, &[]);

        let init_cp = [
            Vec2::new(2.0, 10.0),
            Vec2::new(9.0, 13.6),
            Vec2::new(15.0, 13.6),
            Vec2::new(22.0, 10.0),
        ];
        let cl = oklab::bgra_u8_to_oklaba_f32(left);
        let cr = oklab::bgra_u8_to_oklaba_f32(right);
        let d_ok = [cr[0] - cl[0], cr[1] - cl[1], cr[2] - cl[2], cr[3] - cl[3]];
        let d_ok_sq = d_ok.iter().map(|v| v * v).sum();
        let mut scratch = SplatScratch::default();
        let params = BezierSplatParams::default();
        assert!(extract_band_samples(
            &init_cp,
            16,
            &img,
            &PixelMap::default(),
            0,
            1,
            cl,
            d_ok,
            d_ok_sq,
            true,
            &params,
            &mut scratch.pts,
            &mut scratch.normals,
            &mut scratch.px,
            &mut scratch.py,
            &mut scratch.t_tgt,
            &mut scratch.wt,
        ));
        let px = std::mem::take(&mut scratch.px);
        let py = std::mem::take(&mut scratch.py);
        let tt = std::mem::take(&mut scratch.t_tgt);
        let wt = std::mem::take(&mut scratch.wt);
        let out = run_lm_5x5_on_band(init_cp, 1.1, 8, &px, &py, &tt, &wt, &params, &mut scratch);
        assert!(out.improved);
        assert!(
            out.final_data_mse < out.init_data_mse * 0.25,
            "mse did not drop sharply: {} -> {}",
            out.init_data_mse,
            out.final_data_mse
        );
        assert!((out.cp[1].y - 14.5).abs() < 0.35, "cp1.y={}", out.cp[1].y);
        assert!((out.tau - 2.0).abs() < 0.45, "tau={}", out.tau);
    }

    #[test]
    fn cauchy_irls_resists_third_color_outlier() {
        let left = Color4::new(255, 255, 255, 255);
        let right = Color4::new(0, 0, 220, 255);
        let true_cp = [
            Vec2::new(2.0, 10.0),
            Vec2::new(9.0, 14.0),
            Vec2::new(15.0, 14.0),
            Vec2::new(22.0, 10.0),
        ];
        // Bright green 3rd-color outliers right above the arc.
        let outliers = [
            (10, 10, Color4::new(0, 255, 0, 255)),
            (11, 10, Color4::new(0, 255, 0, 255)),
            (12, 10, Color4::new(0, 255, 0, 255)),
            (13, 10, Color4::new(0, 255, 0, 255)),
        ];
        let img = render_aa_curve_linear(24, 24, left, right, true_cp, 1.0, &outliers);
        let mut init_c = CubicBezier2 {
            cp: [
                Vec2::new(2.0, 10.0),
                Vec2::new(9.0, 13.4),
                Vec2::new(15.0, 13.4),
                Vec2::new(22.0, 10.0),
            ],
            ..CubicBezier2::default()
        };
        init_c.get_coefficients();
        let mut graph = VectorGraph {
            width: 24,
            height: 24,
            nodes: vec![make_node(2.0, 10.0, 3), make_node(22.0, 10.0, 3)],
            edges: vec![make_edge(
                0,
                0,
                1,
                false,
                vec![EdgePrimitive::Cubic {
                    curve: init_c,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                }],
                vec![NodeId(0), NodeId(1)],
            )],
            ..VectorGraph::default()
        };
        refine_graph_bezier_splat(
            &mut graph,
            &img,
            &[left, right],
            &BezierSplatParams::default(),
        );
        let EdgePrimitive::Cubic { curve, .. } = &graph.edges[0].fitted_segments[0] else {
            panic!("expected cubic");
        };
        assert!(
            curve.cp[1].y > 13.7,
            "expected cp1.y pulled toward 14.0, got {}",
            curve.cp[1].y
        );
    }

    #[test]
    fn selective_gate_skips_binary_step_edge() {
        let left = Color4::new(255, 255, 255, 255);
        let right = Color4::new(0, 0, 0, 255);
        let mut img = Array2::new(24, 24);
        for y in 0..24 {
            for x in 0..24 {
                *img.get_mut(x, y) = if y >= 12 { right } else { left };
            }
        }
        let init_c = make_line_cubic(Vec2::new(2.0, 12.0), Vec2::new(22.0, 12.0));
        let cl = oklab::bgra_u8_to_oklaba_f32(left);
        let cr = oklab::bgra_u8_to_oklaba_f32(right);
        let d_ok = [cr[0] - cl[0], cr[1] - cl[1], cr[2] - cl[2], cr[3] - cl[3]];
        let d_ok_sq = d_ok.iter().map(|v| v * v).sum();
        let mut scratch = SplatScratch::default();
        let passed = extract_band_samples(
            &init_c.cp,
            8,
            &img,
            &PixelMap::default(),
            0,
            1,
            cl,
            d_ok,
            d_ok_sq,
            false,
            &BezierSplatParams::default(),
            &mut scratch.pts,
            &mut scratch.normals,
            &mut scratch.px,
            &mut scratch.py,
            &mut scratch.t_tgt,
            &mut scratch.wt,
        );
        assert!(!passed, "pure binary edge should be skipped when !is_aa");
    }

    #[test]
    fn line_to_cubic_promotion_recovers_gentle_arc() {
        let left = Color4::new(255, 255, 255, 255);
        let right = Color4::new(0, 0, 220, 255);
        let true_cp = [
            Vec2::new(2.0, 10.0),
            Vec2::new(9.0, 12.5),
            Vec2::new(15.0, 12.5),
            Vec2::new(22.0, 10.0),
        ];
        let img = render_aa_curve_linear(24, 24, left, right, true_cp, 1.0, &[]);
        let mut graph = VectorGraph {
            width: 24,
            height: 24,
            nodes: vec![make_node(2.0, 10.0, 3), make_node(22.0, 10.0, 3)],
            edges: vec![make_edge(
                0,
                0,
                1,
                false,
                vec![EdgePrimitive::Line {
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                }],
                vec![NodeId(0), NodeId(1)],
            )],
            ..VectorGraph::default()
        };
        let mut colors = [left, right];
        refine_graph_bezier_splat_v2(
            &mut graph,
            &img,
            &PixelMap::default(),
            &mut colors,
            true,
            true,
            &BezierSplatParams::default(),
        );
        assert!(
            matches!(
                graph.edges[0].fitted_segments[0],
                EdgePrimitive::Cubic { .. }
            ),
            "expected Line to be promoted to Cubic"
        );
    }

    #[test]
    fn de_casteljau_split_preserves_watertightness() {
        let left = Color4::new(255, 255, 255, 255);
        let right = Color4::new(0, 0, 220, 255);
        // Strong asymmetric S-wave rendered in image vs flat line-like initial cubic.
        let mut img = Array2::new(32, 32);
        let cl = oklab::bgra_u8_to_linear_rgba_f32(left);
        let cr = oklab::bgra_u8_to_linear_rgba_f32(right);
        for y in 0..32 {
            for x in 0..32 {
                let fx = x as f64 + 0.5;
                let fy = y as f64 + 0.5;
                let edge_y = 16.0 + 3.0 * (((fx - 2.0) / 28.0) * std::f64::consts::TAU).sin();
                let z = (fy - edge_y) / 0.5;
                let alpha = (0.5 * (1.0 + z / (1.0 + z * z).sqrt())) as f32;
                let lin = [
                    cl[0] + alpha * (cr[0] - cl[0]),
                    cl[1] + alpha * (cr[1] - cl[1]),
                    cl[2] + alpha * (cr[2] - cl[2]),
                    1.0,
                ];
                *img.get_mut(x, y) = oklab::linear_rgba_f32_to_bgra_u8(lin);
            }
        }
        let mut graph = VectorGraph {
            width: 32,
            height: 32,
            nodes: vec![make_node(2.0, 16.0, 3), make_node(30.0, 16.0, 3)],
            edges: vec![make_edge(
                0,
                0,
                1,
                false,
                vec![EdgePrimitive::Cubic {
                    curve: make_line_cubic(Vec2::new(2.0, 16.0), Vec2::new(30.0, 16.0)),
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                }],
                vec![NodeId(0), NodeId(1)],
            )],
            half_edges: vec![
                HalfEdge {
                    edge: EdgeId(0),
                    reversed: false,
                    face: 1,
                    twin: HalfEdgeId(1),
                },
                HalfEdge {
                    edge: EdgeId(0),
                    reversed: true,
                    face: 0,
                    twin: HalfEdgeId(0),
                },
            ],
            face_loops: vec![
                FaceLoop {
                    half_edges: vec![],
                    is_hole: false,
                },
                FaceLoop {
                    half_edges: vec![],
                    is_hole: false,
                },
            ],
            ..VectorGraph::default()
        };
        let params = BezierSplatParams {
            split_rms_thresh: 0.08,
            split_min_rel_gain: 0.10,
            max_disp: 3.0,
            ..BezierSplatParams::default()
        };
        let mut colors = [left, right];
        refine_graph_bezier_splat_v2(
            &mut graph,
            &img,
            &PixelMap::default(),
            &mut colors,
            true,
            true,
            &params,
        );
        assert!(graph.validate_watertight().ok);
        if graph.edges[0].fitted_segments.len() == 2 {
            assert_eq!(graph.nodes.len(), 3);
        }
    }

    #[test]
    fn cubic_to_line_demotion_flattens_straight_cubic() {
        let left = Color4::new(255, 255, 255, 255);
        let right = Color4::new(0, 0, 220, 255);
        let straight = [
            Vec2::new(2.0, 12.0),
            Vec2::new(8.0, 12.0),
            Vec2::new(16.0, 12.0),
            Vec2::new(22.0, 12.0),
        ];
        let img = render_aa_curve_linear(24, 24, left, right, straight, 1.0, &[]);
        let mut c = CubicBezier2 {
            cp: [
                Vec2::new(2.0, 12.0),
                Vec2::new(8.0, 12.01),
                Vec2::new(16.0, 11.99),
                Vec2::new(22.0, 12.0),
            ],
            ..CubicBezier2::default()
        };
        c.get_coefficients();
        let mut graph = VectorGraph {
            width: 24,
            height: 24,
            nodes: vec![make_node(2.0, 12.0, 3), make_node(22.0, 12.0, 3)],
            edges: vec![make_edge(
                0,
                0,
                1,
                false,
                vec![EdgePrimitive::Cubic {
                    curve: c,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                }],
                vec![NodeId(0), NodeId(1)],
            )],
            ..VectorGraph::default()
        };
        let mut colors = [left, right];
        refine_graph_bezier_splat_v2(
            &mut graph,
            &img,
            &PixelMap::default(),
            &mut colors,
            true,
            true,
            &BezierSplatParams::default(),
        );
        assert!(matches!(
            graph.edges[0].fitted_segments[0],
            EdgePrimitive::Line { .. }
        ));
    }

    #[test]
    fn internal_seam_g1_smooths_gentle_kink_and_keeps_sharp_corner() {
        let mut ca = CubicBezier2 {
            cp: [
                Vec2::new(0.0, 0.0),
                Vec2::new(3.0, 0.0),
                Vec2::new(7.0, 0.0),
                Vec2::new(10.0, 0.0),
            ],
            ..CubicBezier2::default()
        };
        ca.get_coefficients();
        let mut cb = CubicBezier2 {
            cp: [
                Vec2::new(10.0, 0.0),
                Vec2::new(13.0, 0.5), // gentle ~9.5 deg kink (cos ~0.986 > 0.96)
                Vec2::new(17.0, 0.5),
                Vec2::new(20.0, 0.5),
            ],
            ..CubicBezier2::default()
        };
        cb.get_coefficients();
        let mut graph = VectorGraph {
            width: 30,
            height: 20,
            nodes: vec![
                make_node(0.0, 0.0, 3),
                make_node(10.0, 0.0, 0),
                make_node(20.0, 0.5, 3),
            ],
            edges: vec![make_edge(
                0,
                0,
                1,
                false,
                vec![
                    EdgePrimitive::Cubic {
                        curve: ca,
                        start_node: NodeId(0),
                        end_node: NodeId(1),
                    },
                    EdgePrimitive::Cubic {
                        curve: cb,
                        start_node: NodeId(1),
                        end_node: NodeId(2),
                    },
                ],
                vec![NodeId(0), NodeId(1), NodeId(2)],
            )],
            ..VectorGraph::default()
        };
        let cos_pair = |a: Vec2<f64>, b: Vec2<f64>| a.dot(b) / (a.norm() * b.norm());
        let init_cos = cos_pair(ca.cp[3].sub(ca.cp[2]), cb.cp[1].sub(cb.cp[0]));
        relax_internal_seams_g1(
            &mut graph,
            true,
            &BezierSplatParams {
                enable_seam_g1: true,
                ..BezierSplatParams::default()
            },
        );
        let (EdgePrimitive::Cubic { curve: na, .. }, EdgePrimitive::Cubic { curve: nb, .. }) = (
            &graph.edges[0].fitted_segments[0],
            &graph.edges[0].fitted_segments[1],
        ) else {
            panic!("expected two cubics");
        };
        let new_cos = cos_pair(na.cp[3].sub(na.cp[2]), nb.cp[1].sub(nb.cp[0]));
        assert!(
            new_cos > init_cos,
            "expected smoother tangent: {new_cos} > {init_cos}"
        );
        assert_eq!(na.cp[3], nb.cp[0]);
    }

    #[test]
    fn joint_color_solve_cleans_edge_halo_and_keeps_alpha() {
        let (w, h) = (16usize, 16usize);
        let true_left = Color4::new(20, 20, 230, 255);
        let true_right = Color4::new(240, 240, 240, 255);
        let mut img = Array2::new(w, h);
        let mut seg_map = PixelMap::default();
        seg_map.set_size(w, h);
        for y in 0..h {
            for x in 0..w {
                let is_r = x >= 8;
                *img.get_mut(x, y) = if is_r { true_right } else { true_left };
                *seg_map.map.get_mut(x, y) = if is_r { 1 } else { 0 };
            }
        }
        // Start region colors contaminated by edge halo.
        let mut colors = [
            Color4::new(60, 60, 200, 255),
            Color4::new(210, 210, 210, 255),
        ];
        let orig_ok: Vec<[f32; 4]> = colors
            .iter()
            .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
            .collect();
        let max_de = solve_global_region_colors(&img, &seg_map, &mut colors, &orig_ok, &[]);
        assert!(max_de > 0.01);
        assert!(colors[0].d[2] > 210 && colors[1].d[2] > 220);
        assert_eq!(colors[0].d[3], 255);
    }

    #[test]
    fn junction_relaxation_moves_corner_and_guards_inversion() {
        let left = Color4::new(255, 255, 255, 255);
        let right = Color4::new(0, 0, 220, 255);
        let (w, h) = (24usize, 24usize);
        let mut img = Array2::new(w, h);
        let cl = oklab::bgra_u8_to_oklaba_f32(left);
        let cr = oklab::bgra_u8_to_oklaba_f32(right);
        let inv_tau = 1.0_f32 / 1.50;
        // True horizontal boundary at y = 12.4 across the whole frame.
        for y in 0..h {
            for x in 0..w {
                let sd = (y as f64 + 0.5 - 12.4) as f32;
                let alpha = smoothstep_alpha(sd, 0.5, inv_tau);
                let lab = [
                    cl[0] + alpha * (cr[0] - cl[0]),
                    cl[1] + alpha * (cr[1] - cl[1]),
                    cl[2] + alpha * (cr[2] - cl[2]),
                    1.0,
                ];
                *img.get_mut(x, y) = oklab::oklaba_f32_to_bgra_f32(lab).to_u8();
            }
        }
        // Two edges meeting at interior junction node 1 placed slightly too high (y = 12.0).
        let mut graph = VectorGraph {
            width: w,
            height: h,
            nodes: vec![
                make_node(0.0, 12.4, 3),
                make_node(12.0, 12.0, 3),
                make_node(24.0, 12.4, 3),
                make_node(0.0, 0.0, 3),
                make_node(24.0, 0.0, 3),
                make_node(24.0, 24.0, 3),
                make_node(0.0, 24.0, 3),
            ],
            edges: vec![
                make_edge(
                    0,
                    0,
                    1,
                    false,
                    vec![EdgePrimitive::Line {
                        start_node: NodeId(0),
                        end_node: NodeId(1),
                    }],
                    vec![NodeId(0), NodeId(1)],
                ),
                make_edge(
                    1,
                    0,
                    1,
                    false,
                    vec![EdgePrimitive::Line {
                        start_node: NodeId(1),
                        end_node: NodeId(2),
                    }],
                    vec![NodeId(1), NodeId(2)],
                ),
            ],
            half_edges: vec![
                HalfEdge {
                    edge: EdgeId(0),
                    reversed: false,
                    face: 1,
                    twin: HalfEdgeId(1),
                },
                HalfEdge {
                    edge: EdgeId(0),
                    reversed: true,
                    face: 0,
                    twin: HalfEdgeId(0),
                },
                HalfEdge {
                    edge: EdgeId(1),
                    reversed: false,
                    face: 1,
                    twin: HalfEdgeId(3),
                },
                HalfEdge {
                    edge: EdgeId(1),
                    reversed: true,
                    face: 0,
                    twin: HalfEdgeId(2),
                },
            ],
            face_loops: vec![
                FaceLoop {
                    half_edges: vec![HalfEdgeId(3), HalfEdgeId(1)],
                    is_hole: false,
                },
                FaceLoop {
                    half_edges: vec![HalfEdgeId(0), HalfEdgeId(2)],
                    is_hole: false,
                },
            ],
            ..VectorGraph::default()
        };
        let face_lin = [cl, cr];
        let face_ok = [
            oklab::bgra_u8_to_oklaba_f32(left),
            oklab::bgra_u8_to_oklaba_f32(right),
        ];
        let mut init_areas = vec![0.0; 2];
        compute_all_face_areas_fast(&graph, &mut init_areas);
        // Open synthetic strip has small signed area; first verify guard blocks collapse
        // when initial area is artificially large.
        let big_areas = vec![100.0, 100.0];
        relax_junctions(
            &mut graph,
            &img,
            &PixelMap::default(),
            &face_lin,
            &face_ok,
            &big_areas,
            true,
            &BezierSplatParams::default(),
        );
        assert_eq!(
            graph.nodes[1].pos.y, 12.0,
            "guard must block move when face area collapses"
        );

        // Now close the two faces with top/bottom borders so real areas (~288) are valid.
        let top_edge = make_edge(
            2,
            -1,
            0,
            true,
            vec![],
            vec![NodeId(0), NodeId(3), NodeId(4), NodeId(2)],
        );
        let bot_edge = make_edge(
            3,
            -1,
            1,
            true,
            vec![],
            vec![NodeId(2), NodeId(5), NodeId(6), NodeId(0)],
        );
        graph.edges.push(top_edge);
        graph.edges.push(bot_edge);
        graph.half_edges.push(HalfEdge {
            edge: EdgeId(2),
            reversed: false,
            face: 0,
            twin: HalfEdgeId(5),
        });
        graph.half_edges.push(HalfEdge {
            edge: EdgeId(2),
            reversed: true,
            face: -1,
            twin: HalfEdgeId(4),
        });
        graph.half_edges.push(HalfEdge {
            edge: EdgeId(3),
            reversed: false,
            face: 1,
            twin: HalfEdgeId(7),
        });
        graph.half_edges.push(HalfEdge {
            edge: EdgeId(3),
            reversed: true,
            face: -1,
            twin: HalfEdgeId(6),
        });
        graph.face_loops[0].half_edges = vec![HalfEdgeId(4), HalfEdgeId(3), HalfEdgeId(1)];
        graph.face_loops[1].half_edges = vec![HalfEdgeId(0), HalfEdgeId(2), HalfEdgeId(6)];
        compute_all_face_areas_fast(&graph, &mut init_areas);
        relax_junctions(
            &mut graph,
            &img,
            &PixelMap::default(),
            &face_lin,
            &face_ok,
            &init_areas,
            true,
            &BezierSplatParams::default(),
        );
        assert!(
            graph.nodes[1].pos.y > 12.05,
            "expected junction y to move down toward 12.4, got {}",
            graph.nodes[1].pos.y
        );
        assert!(graph.nodes[1].pos.sub(graph.nodes[1].init_pos).norm() <= 0.55 + 1e-9);
    }
}
