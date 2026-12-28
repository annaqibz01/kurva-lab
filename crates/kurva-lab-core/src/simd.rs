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
}
