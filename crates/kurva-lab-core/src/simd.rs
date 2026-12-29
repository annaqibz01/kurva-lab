//! Safe, runtime-dispatched SIMD primitives for dense 4-channel color and vector reductions.
//!
//! All `unsafe` `std::arch::x86_64` intrinsics are isolated in this module with explicit
//! `// SAFETY:` invariants and backed by portable scalar fallbacks.

use crate::Color4;

const INV_255_GM: f32 = 0.003_921_569_f32;

/// Scalar 4-channel squared Euclidean distance.
#[inline]
pub fn dist_sq_rgba_f32_scalar(a: [f32; 4], b: [f32; 4]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
}

/// 4-channel squared Euclidean distance (`a` and `b` in `[0.0, 1.0]`).
#[inline]
pub fn dist_sq_rgba_f32(a: [f32; 4], b: [f32; 4]) -> f32 {
    dist_sq_rgba_f32_scalar(a, b)
}

/// Scalar nearest center lookup in 4-channel `f32` space.
#[inline]
pub fn nearest_center_f32_scalar(px: [f32; 4], centers: &[[f32; 4]]) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_d = dist_sq_rgba_f32_scalar(px, centers[0]);
    for (j, &cen) in centers.iter().enumerate().skip(1) {
        let d = dist_sq_rgba_f32_scalar(px, cen);
        if d < best_d {
            best_d = d;
            best = j;
        }
    }
    (best, best_d)
}

/// Nearest center lookup using AVX2 (2 centers / 8 lanes per step) when available.
#[inline]
pub fn nearest_center_f32(px: [f32; 4], centers: &[[f32; 4]]) -> (usize, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if centers.len() >= 4 && is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check above guarantees AVX2 support on this CPU.
            return unsafe { nearest_center_f32_avx2(px, centers) };
        }
    }
    nearest_center_f32_scalar(px, centers)
}

/// Scalar dot product of two equal-length `f64` slices.
#[inline]
pub fn dot_f64_slice_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Dot product of two equal-length `f64` slices using AVX2 (4 lanes per step) when available.
#[inline]
pub fn dot_f64_slice(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 16 && is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check above guarantees AVX2 support on this CPU.
            return unsafe { dot_f64_slice_avx2(a, b) };
        }
    }
    dot_f64_slice_scalar(a, b)
}

/// Scalar sum of squared 4-channel errors between rendered `[f32; 4]` and source `u8` BGRA.
#[inline]
pub fn sum_err_sq_rgba_batch_scalar(rendered: &[[f32; 4]], src: &[Color4<u8>]) -> f64 {
    let mut sum = 0.0_f64;
    for (&out, &uc) in rendered.iter().zip(src.iter()) {
        let f0 = out[0] - uc.d[0] as f32 * INV_255_GM;
        let f1 = out[1] - uc.d[1] as f32 * INV_255_GM;
        let f2 = out[2] - uc.d[2] as f32 * INV_255_GM;
        let f3 = out[3] - uc.d[3] as f32 * INV_255_GM;
        sum += (f3 * f3 + f1 * f1 + f0 * f0 + f2 * f2) as f64;
    }
    sum
}

/// Batch sum of squared 4-channel errors using AVX2 when available.
#[inline]
pub fn sum_err_sq_rgba_batch(rendered: &[[f32; 4]], src: &[Color4<u8>]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if rendered.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check above guarantees AVX2 support on this CPU.
            return unsafe { sum_err_sq_rgba_batch_avx2(rendered, src) };
        }
    }
    sum_err_sq_rgba_batch_scalar(rendered, src)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nearest_center_f32_avx2(px: [f32; 4], centers: &[[f32; 4]]) -> (usize, f32) {
    use std::arch::x86_64::*;

    let n = centers.len();
    let mut best = 0usize;
    let mut best_d = dist_sq_rgba_f32_scalar(px, centers[0]);

    // Broadcast [px0, px1, px2, px3, px0, px1, px2, px3] across 256-bit register.
    let vpx = _mm256_set_ps(px[3], px[2], px[1], px[0], px[3], px[2], px[1], px[0]);
    let mut i = 1usize;
    while i + 1 < n {
        // SAFETY: `i + 1 < n` guarantees 8 contiguous f32 values at `centers.as_ptr().add(i)`.
        let vc = unsafe { _mm256_loadu_ps(centers.as_ptr().add(i) as *const f32) };
        let diff = _mm256_sub_ps(vpx, vc);
        let sq = _mm256_mul_ps(diff, diff);
        // Horizontal sum of each 128-bit lane independently.
        let hi = _mm256_permute_ps(sq, 0b10_11_00_01);
        let sum1 = _mm256_add_ps(sq, hi);
        let hi2 = _mm256_permute_ps(sum1, 0b01_00_11_10);
        let sum2 = _mm256_add_ps(sum1, hi2);
        let d0 = _mm_cvtss_f32(_mm256_castps256_ps128(sum2));
        let d1 = _mm_cvtss_f32(_mm256_extractf128_ps(sum2, 1));
        if d0 < best_d {
            best_d = d0;
            best = i;
        }
        if d1 < best_d {
            best_d = d1;
            best = i + 1;
        }
        i += 2;
    }
    while i < n {
        let d = dist_sq_rgba_f32_scalar(px, centers[i]);
        if d < best_d {
            best_d = d;
            best = i;
        }
        i += 1;
    }
    (best, best_d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_f64_slice_avx2(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` guarantees 4 valid `f64` reads from both slices.
        let va = unsafe { _mm256_loadu_pd(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_pd(b.as_ptr().add(i)) };
        acc = _mm256_add_pd(acc, _mm256_mul_pd(va, vb));
        i += 4;
    }
    let mut tmp = [0.0_f64; 4];
    // SAFETY: `tmp` has exact 4 `f64` capacity matching `_mm256_storeu_pd`.
    unsafe { _mm256_storeu_pd(tmp.as_mut_ptr(), acc) };
    let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_err_sq_rgba_batch_avx2(rendered: &[[f32; 4]], src: &[Color4<u8>]) -> f64 {
    use std::arch::x86_64::*;

    let n = rendered.len().min(src.len());
    let inv = _mm256_set1_ps(INV_255_GM);
    let mut sum = 0.0_f64;
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 8 contiguous f32 values at `rendered.as_ptr().add(i)`.
        let vr = unsafe { _mm256_loadu_ps(rendered.as_ptr().add(i) as *const f32) };
        let c0 = src[i].d;
        let c1 = src[i + 1].d;
        let vu = _mm256_set_ps(
            c1[3] as f32,
            c1[2] as f32,
            c1[1] as f32,
            c1[0] as f32,
            c0[3] as f32,
            c0[2] as f32,
            c0[1] as f32,
            c0[0] as f32,
        );
        let diff = _mm256_sub_ps(vr, _mm256_mul_ps(vu, inv));
        let sq = _mm256_mul_ps(diff, diff);
        let mut tmp = [0.0_f32; 8];
        // SAFETY: `tmp` has exact 8 `f32` capacity matching `_mm256_storeu_ps`.
        unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), sq) };
        sum += (tmp[3] + tmp[1] + tmp[0] + tmp[2]) as f64;
        sum += (tmp[7] + tmp[5] + tmp[4] + tmp[6]) as f64;
        i += 2;
    }
    while i < n {
        let out = rendered[i];
        let uc = src[i];
        let f0 = out[0] - uc.d[0] as f32 * INV_255_GM;
        let f1 = out[1] - uc.d[1] as f32 * INV_255_GM;
        let f2 = out[2] - uc.d[2] as f32 * INV_255_GM;
        let f3 = out[3] - uc.d[3] as f32 * INV_255_GM;
        sum += (f3 * f3 + f1 * f1 + f0 * f0 + f2 * f2) as f64;
        i += 1;
    }
    sum
}

/// Accumulated normal equations for a 5-parameter `(cp1.x, cp1.y, cp2.x, cp2.y, tau)` LM step.
#[derive(Debug, Clone, Copy, Default)]
pub struct SplatNormalEq5 {
    pub energy: f64,
    /// Symmetric 5x5 upper triangle in row-major packed order:
    /// `(0,0)=0, (0,1)=1, (0,2)=2, (0,3)=3, (0,4)=4, (1,1)=5, (1,2)=6, (1,3)=7, (1,4)=8,
    /// (2,2)=9, (2,3)=10, (2,4)=11, (3,3)=12, (3,4)=13, (4,4)=14`.
    pub jtj: [f64; 15],
    pub jtr: [f64; 5],
}

/// Read-only Structure-of-Arrays view over narrow-band splat samples.
#[derive(Clone, Copy)]
pub struct SplatSoaView<'a> {
    pub sd: &'a [f32],
    pub w_ang: &'a [f32],
    pub t_tgt: &'a [f32],
    pub wt: &'a [f32],
    pub b1: &'a [f32],
    pub b2: &'a [f32],
    pub nx: &'a [f32],
    pub ny: &'a [f32],
}

impl<'a> SplatSoaView<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        self.sd
            .len()
            .min(self.w_ang.len())
            .min(self.t_tgt.len())
            .min(self.wt.len())
            .min(self.b1.len())
            .min(self.b2.len())
            .min(self.nx.len())
            .min(self.ny.len())
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn truncated(self, n: usize) -> Self {
        Self {
            sd: &self.sd[..n],
            w_ang: &self.w_ang[..n],
            t_tgt: &self.t_tgt[..n],
            wt: &self.wt[..n],
            b1: &self.b1[..n],
            b2: &self.b2[..n],
            nx: &self.nx[..n],
            ny: &self.ny[..n],
        }
    }
}

#[inline]
fn accum_lane_5x5(
    out: &mut SplatNormalEq5,
    view: SplatSoaView<'_>,
    idx: usize,
    inv_tau: f32,
    compute_grad: bool,
) {
    let sd = view.sd[idx];
    let w_ang = view.w_ang[idx];
    let t_tgt = view.t_tgt[idx];
    let wt = view.wt[idx];
    let b1 = view.b1[idx];
    let b2 = view.b2[idx];
    let nx = view.nx[idx];
    let ny = view.ny[idx];

    // Compact-support cubic smoothstep over [-tau * w_ang, +tau * w_ang].
    let inv_span = 0.5_f32 * inv_tau / w_ang.max(0.25);
    let u_raw = 0.5_f32 + sd * inv_span;
    let u = u_raw.clamp(0.0_f32, 1.0_f32);
    let alpha = u * u * (3.0_f32 - 2.0_f32 * u);
    let r = alpha - t_tgt;
    let wf = wt as f64;
    let rf = r as f64;
    out.energy += wf * rf * rf;

    if compute_grad && u_raw > 0.0_f32 && u_raw < 1.0_f32 {
        let dalpha_du = 6.0_f32 * u * (1.0_f32 - u);
        let dalpha_dd = dalpha_du * inv_span;
        let g = [
            (-nx * dalpha_dd * b1) as f64,
            (-ny * dalpha_dd * b1) as f64,
            (-nx * dalpha_dd * b2) as f64,
            (-ny * dalpha_dd * b2) as f64,
            (-dalpha_du * (u - 0.5_f32) * inv_tau) as f64,
        ];
        accum_normal_eq_lane(out, wf, rf, g);
    }
}

#[inline]
fn accum_normal_eq_lane(out: &mut SplatNormalEq5, wf: f64, rf: f64, g: [f64; 5]) {
    let wr = wf * rf;
    let mut k = 0usize;
    for row in 0..5 {
        let wgr = wf * g[row];
        out.jtr[row] += wr * g[row];
        for &gc in &g[row..] {
            out.jtj[k] += wgr * gc;
            k += 1;
        }
    }
}

/// Scalar fallback for [`splat_accum_5x5`].
pub fn splat_accum_5x5_scalar(
    view: SplatSoaView<'_>,
    inv_tau: f32,
    compute_grad: bool,
) -> SplatNormalEq5 {
    let mut out = SplatNormalEq5::default();
    let n = view.len();
    for i in 0..n {
        accum_lane_5x5(&mut out, view, i, inv_tau, compute_grad);
    }
    out
}

/// Evaluates compact-support cubic smoothstep anisotropic soft-SDF energy and
/// (optionally) 5x5 normal equations `J^T J` / `J^T r` over SoA narrow-band samples.
/// Dispatches to AVX2 (`f32x8`) when `view.len() >= 16` and AVX2 is supported.
#[inline]
pub fn splat_accum_5x5(view: SplatSoaView<'_>, inv_tau: f32, compute_grad: bool) -> SplatNormalEq5 {
    #[cfg(target_arch = "x86_64")]
    {
        let n = view.len();
        if n >= 16 && is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check above guarantees AVX2 support on this CPU.
            return unsafe { splat_accum_5x5_avx2(view.truncated(n), inv_tau, compute_grad) };
        }
    }
    splat_accum_5x5_scalar(view, inv_tau, compute_grad)
}

#[cfg(target_arch = "x86_64")]
struct Grad8Input {
    v_u: std::arch::x86_64::__m256,
    v_inv_span: std::arch::x86_64::__m256,
    inv_tau: f32,
    wt_arr: [f32; 8],
    r_arr: [f32; 8],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_8_lanes_energy(wt_arr: &[f32; 8], r_arr: &[f32; 8], out: &mut SplatNormalEq5) {
    for lane in 0..8 {
        let wf = wt_arr[lane] as f64;
        let rf = r_arr[lane] as f64;
        out.energy += wf * rf * rf;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_8_lanes_grad(
    view: SplatSoaView<'_>,
    i: usize,
    inp: Grad8Input,
    out: &mut SplatNormalEq5,
) {
    use std::arch::x86_64::*;

    let v_zero = _mm256_setzero_ps();
    let v_half = _mm256_set1_ps(0.5_f32);
    let v_one = _mm256_set1_ps(1.0_f32);
    let v_six = _mm256_set1_ps(6.0_f32);
    let v_inv_tau = _mm256_set1_ps(inp.inv_tau);

    // SAFETY: caller guarantees `i + 8 <= view.len()` so all 8-lane loads are in bounds.
    let (v_b1, v_b2, v_nx, v_ny) = unsafe {
        (
            _mm256_loadu_ps(view.b1.as_ptr().add(i)),
            _mm256_loadu_ps(view.b2.as_ptr().add(i)),
            _mm256_loadu_ps(view.nx.as_ptr().add(i)),
            _mm256_loadu_ps(view.ny.as_ptr().add(i)),
        )
    };
    // `u * (1 - u)` is identically 0.0 when clamped at 0.0 or 1.0.
    let v_da_du = _mm256_mul_ps(v_six, _mm256_mul_ps(inp.v_u, _mm256_sub_ps(v_one, inp.v_u)));
    let v_da_dd = _mm256_mul_ps(v_da_du, inp.v_inv_span);
    let v_neg_nx = _mm256_sub_ps(v_zero, v_nx);
    let v_neg_ny = _mm256_sub_ps(v_zero, v_ny);
    let v_g0 = _mm256_mul_ps(_mm256_mul_ps(v_neg_nx, v_da_dd), v_b1);
    let v_g1 = _mm256_mul_ps(_mm256_mul_ps(v_neg_ny, v_da_dd), v_b1);
    let v_g2 = _mm256_mul_ps(_mm256_mul_ps(v_neg_nx, v_da_dd), v_b2);
    let v_g3 = _mm256_mul_ps(_mm256_mul_ps(v_neg_ny, v_da_dd), v_b2);
    let v_g4 = _mm256_sub_ps(
        v_zero,
        _mm256_mul_ps(
            _mm256_mul_ps(v_da_du, _mm256_sub_ps(inp.v_u, v_half)),
            v_inv_tau,
        ),
    );

    let (mut g0, mut g1, mut g2, mut g3, mut g4) = (
        [0.0_f32; 8],
        [0.0_f32; 8],
        [0.0_f32; 8],
        [0.0_f32; 8],
        [0.0_f32; 8],
    );
    // SAFETY: arrays hold exact 8 `f32` lanes matching `_mm256_storeu_ps`.
    unsafe {
        _mm256_storeu_ps(g0.as_mut_ptr(), v_g0);
        _mm256_storeu_ps(g1.as_mut_ptr(), v_g1);
        _mm256_storeu_ps(g2.as_mut_ptr(), v_g2);
        _mm256_storeu_ps(g3.as_mut_ptr(), v_g3);
        _mm256_storeu_ps(g4.as_mut_ptr(), v_g4);
    }
    for lane in 0..8 {
        let wf = inp.wt_arr[lane] as f64;
        let rf = inp.r_arr[lane] as f64;
        out.energy += wf * rf * rf;
        let g = [
            g0[lane] as f64,
            g1[lane] as f64,
            g2[lane] as f64,
            g3[lane] as f64,
            g4[lane] as f64,
        ];
        accum_normal_eq_lane(out, wf, rf, g);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn splat_accum_5x5_avx2(
    view: SplatSoaView<'_>,
    inv_tau: f32,
    compute_grad: bool,
) -> SplatNormalEq5 {
    use std::arch::x86_64::*;

    let n = view.sd.len();
    let mut out = SplatNormalEq5::default();
    let v_half_inv_tau = _mm256_set1_ps(0.5_f32 * inv_tau);
    let v_one = _mm256_set1_ps(1.0_f32);
    let v_two = _mm256_set1_ps(2.0_f32);
    let v_three = _mm256_set1_ps(3.0_f32);
    let v_half = _mm256_set1_ps(0.5_f32);
    let v_min_w = _mm256_set1_ps(0.25_f32);
    let v_zero = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 valid `f32` reads in every slice.
        let (v_sd, v_wang, v_ttgt, v_wt) = unsafe {
            (
                _mm256_loadu_ps(view.sd.as_ptr().add(i)),
                _mm256_loadu_ps(view.w_ang.as_ptr().add(i)),
                _mm256_loadu_ps(view.t_tgt.as_ptr().add(i)),
                _mm256_loadu_ps(view.wt.as_ptr().add(i)),
            )
        };
        let v_inv_span = _mm256_div_ps(v_half_inv_tau, _mm256_max_ps(v_wang, v_min_w));
        let v_u_raw = _mm256_add_ps(v_half, _mm256_mul_ps(v_sd, v_inv_span));
        let v_u = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, v_u_raw));
        let v_u2 = _mm256_mul_ps(v_u, v_u);
        let v_alpha = _mm256_mul_ps(v_u2, _mm256_sub_ps(v_three, _mm256_mul_ps(v_two, v_u)));
        let v_r = _mm256_sub_ps(v_alpha, v_ttgt);

        let mut wt_arr = [0.0_f32; 8];
        let mut r_arr = [0.0_f32; 8];
        // SAFETY: arrays hold exact 8 `f32` lanes matching `_mm256_storeu_ps`.
        unsafe {
            _mm256_storeu_ps(wt_arr.as_mut_ptr(), v_wt);
            _mm256_storeu_ps(r_arr.as_mut_ptr(), v_r);
        }

        if compute_grad {
            let inp = Grad8Input {
                v_u,
                v_inv_span,
                inv_tau,
                wt_arr,
                r_arr,
            };
            // SAFETY: AVX2 is enabled on this function and `i + 8 <= n`.
            unsafe {
                accumulate_8_lanes_grad(view, i, inp, &mut out);
            }
        } else {
            // SAFETY: AVX2 is enabled on this function.
            unsafe {
                accumulate_8_lanes_energy(&wt_arr, &r_arr, &mut out);
            }
        }
        i += 8;
    }

    while i < n {
        accum_lane_5x5(&mut out, view, i, inv_tau, compute_grad);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_center_matches_scalar() {
        let centers = [
            [0.1_f32, 0.2, 0.3, 1.0],
            [0.9, 0.1, 0.2, 1.0],
            [0.4, 0.5, 0.6, 1.0],
            [0.2, 0.8, 0.4, 1.0],
            [0.7, 0.7, 0.1, 1.0],
            [0.39, 0.49, 0.59, 1.0],
        ];
        let px = [0.41_f32, 0.48, 0.61, 1.0];
        let (bi, bd) = nearest_center_f32(px, &centers);
        let (si, sd) = nearest_center_f32_scalar(px, &centers);
        assert_eq!(bi, si);
        assert!((bd - sd).abs() < 1e-6);
    }

    #[test]
    fn dot_f64_matches_scalar() {
        let a: Vec<f64> = (0..65).map(|i| i as f64 * 0.125 - 2.0).collect();
        let b: Vec<f64> = (0..65).map(|i| (i as f64 * 0.37).sin()).collect();
        let got = dot_f64_slice(&a, &b);
        let exp = dot_f64_slice_scalar(&a, &b);
        assert!((got - exp).abs() < 1e-11);
    }

    #[test]
    fn sum_err_sq_batch_matches_scalar() {
        let rendered: Vec<[f32; 4]> = (0..67)
            .map(|i| [i as f32 * 0.01, 0.5, 1.0 - i as f32 * 0.01, 1.0])
            .collect();
        let src: Vec<Color4<u8>> = (0..67)
            .map(|i| Color4::new((i * 3) as u8, 128, (255 - i * 3) as u8, 255))
            .collect();
        let got = sum_err_sq_rgba_batch(&rendered, &src);
        let exp = sum_err_sq_rgba_batch_scalar(&rendered, &src);
        assert!((got - exp).abs() < 1e-5);
    }

    #[test]
    fn splat_accum_5x5_matches_scalar() {
        let n = 45usize;
        let sd: Vec<f32> = (0..n).map(|i| (i as f32 - 22.0) * 0.08).collect();
        let w_ang: Vec<f32> = (0..n)
            .map(|i| 0.5 + 0.2 * ((i as f32 * 0.3).sin().abs()))
            .collect();
        let t_tgt: Vec<f32> = (0..n)
            .map(|i| (i as f32 / n as f32).clamp(0.0, 1.0))
            .collect();
        let wt: Vec<f32> = (0..n)
            .map(|i| 0.2 + 0.8 * ((i as f32 * 0.2).cos().abs()))
            .collect();
        let b1: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                3.0 * (1.0 - t) * (1.0 - t) * t
            })
            .collect();
        let b2: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                3.0 * (1.0 - t) * t * t
            })
            .collect();
        let nx: Vec<f32> = (0..n).map(|i| (i as f32 * 0.1).cos()).collect();
        let ny: Vec<f32> = (0..n).map(|i| (i as f32 * 0.1).sin()).collect();

        let view = SplatSoaView {
            sd: &sd,
            w_ang: &w_ang,
            t_tgt: &t_tgt,
            wt: &wt,
            b1: &b1,
            b2: &b2,
            nx: &nx,
            ny: &ny,
        };
        let got = splat_accum_5x5(view, 1.1, true);
        let exp = splat_accum_5x5_scalar(view, 1.1, true);

        assert!(
            (got.energy - exp.energy).abs() < 1e-4,
            "energy: {} vs {}",
            got.energy,
            exp.energy
        );
        for k in 0..5 {
            assert!(
                (got.jtr[k] - exp.jtr[k]).abs() < 1e-4,
                "jtr[{k}]: {} vs {}",
                got.jtr[k],
                exp.jtr[k]
            );
        }
        for k in 0..15 {
            assert!(
                (got.jtj[k] - exp.jtj[k]).abs() < 1e-4,
                "jtj[{k}]: {} vs {}",
                got.jtj[k],
                exp.jtj[k]
            );
        }
        let got_e = splat_accum_5x5(view, 1.1, false);
        assert!((got_e.energy - exp.energy).abs() < 1e-4);
    }
}
