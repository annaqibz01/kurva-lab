//! Image loading (premultiplied BGRA), flattening, and 5x5 Gaussian filtering.
//!
//! Matches `preprocessor.cpp` from `vector-machine-re`.

use kurva_lab_core::{Array2, Color4, INV_255_F32};

/// Converts raw straight-alpha BGRA bytes into premultiplied `Color4<u8>` pixels.
pub fn load_from_bgra(bgra: &[u8], w: usize, h: usize) -> Array2<Color4<u8>> {
    let mut img = Array2::new(w, h);
    let data = img.data_mut();
    for (i, px) in data.iter_mut().enumerate() {
        let base = i * 4;
        let b = bgra[base];
        let g = bgra[base + 1];
        let r = bgra[base + 2];
        let a = bgra[base + 3];
        let af = a as f32 * INV_255_F32;
        *px = Color4::new(
            (b as f32 * af + 0.5_f32) as i32 as u8,
            (g as f32 * af + 0.5_f32) as i32 as u8,
            (r as f32 * af + 0.5_f32) as i32 as u8,
            a,
        );
    }
    img
}

/// Flattens a premultiplied BGRA image onto an opaque `bg_color`.
pub fn flatten(src: &Array2<Color4<u8>>, bg_color: Color4<u8>) -> Array2<Color4<u8>> {
    let w = src.width();
    let h = src.height();
    let mut dst = Array2::new(w, h);
    let bgr = [
        bg_color.d[0] as f32 * INV_255_F32,
        bg_color.d[1] as f32 * INV_255_F32,
        bg_color.d[2] as f32 * INV_255_F32,
    ];
    for (out, &p) in dst.data_mut().iter_mut().zip(src.data().iter()) {
        let a = p.d[3] as f32 * INV_255_F32;
        let inv_a = 1.0_f32 - a;
        let c0 = (((p.d[0] as f32 * INV_255_F32 + inv_a * bgr[0]) * 255.0_f32 + 0.5_f32) as i32)
            .clamp(0, 255) as u8;
        let c1 = (((p.d[1] as f32 * INV_255_F32 + inv_a * bgr[1]) * 255.0_f32 + 0.5_f32) as i32)
            .clamp(0, 255) as u8;
        let c2 = (((p.d[2] as f32 * INV_255_F32 + inv_a * bgr[2]) * 255.0_f32 + 0.5_f32) as i32)
            .clamp(0, 255) as u8;
        *out = Color4::new(c0, c1, c2, 255);
    }
    dst
}

/// Returns true if any pixel has alpha `< 250`.
pub fn is_transparent(img: &Array2<Color4<u8>>) -> bool {
    img.data().iter().any(|p| p.d[3] < 250)
}

/// Exact 5x5 Gaussian kernel (`sigma = 0.75`, `2*sigma^2 = 1.125`) matching `setBlurredPixels`.
pub fn apply_gaussian_5x5(src: &Array2<Color4<u8>>) -> Array2<Color4<u8>> {
    let w = src.width();
    let h = src.height();
    let mut dst = Array2::new(w, h);
    let mut k = [[0.0_f64; 5]; 5];
    let mut sum = 0.0_f64;
    for dy in -2..=2_i32 {
        for dx in -2..=2_i32 {
            let v = (-((dx * dx) as f64 / 1.125 + (dy * dy) as f64 / 1.125)).exp();
            k[(dy + 2) as usize][(dx + 2) as usize] = v;
            sum += v;
        }
    }
    for row in &mut k {
        for val in row {
            *val /= sum;
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 4];
            let mut wsum = 0.0_f64;
            for dy in -2..=2_i32 {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                for dx in -2..=2_i32 {
                    let nx = x as i32 + dx;
                    if nx < 0 || nx >= w as i32 {
                        continue;
                    }
                    let kw = k[(dy + 2) as usize][(dx + 2) as usize];
                    let p = *src.get(nx as usize, ny as usize);
                    for c in 0..4 {
                        acc[c] += (kw * (p.d[c] as f64 * INV_255_F32 as f64)) as f32;
                    }
                    wsum += kw;
                }
            }
            let inv = if wsum > 0.0 {
                (1.0 / wsum) as f32
            } else {
                1.0_f32
            };
            let mut out = [0u8; 4];
            for c in 0..4 {
                out[c] = ((acc[c] * inv * 255.0_f32 + 0.5_f32) as i32).clamp(0, 255) as u8;
            }
            *dst.get_mut(x, y) = Color4 { d: out };
        }
    }
    dst
}

/// Edge-preserving 5x5 bilateral pre-filter operating in perceptual Oklab `[L, a, b, alpha]` space.
///
/// Smooths subtle JPEG/compression noise in flat regions while preserving high-contrast edges.
/// Parallelized across rows with `rayon` when `w * h >= 4096`.
pub fn apply_bilateral_oklab_5x5(
    src: &Array2<Color4<u8>>,
    sigma_spatial: f32,
    sigma_range: f32,
) -> Array2<Color4<u8>> {
    use kurva_lab_core::oklab;
    use rayon::prelude::*;

    let w = src.width();
    let h = src.height();
    let n = w * h;
    let mut dst = Array2::new(w, h);
    if w == 0 || h == 0 {
        return dst;
    }

    let inv_2s2 = if sigma_spatial > 0.0 {
        1.0_f32 / (2.0 * sigma_spatial * sigma_spatial)
    } else {
        1.0_f32
    };
    let inv_2r2 = if sigma_range > 0.0 {
        1.0_f32 / (2.0 * sigma_range * sigma_range)
    } else {
        1.0_f32
    };

    let mut spatial = [0.0_f32; 25];
    for dy in -2..=2_i32 {
        for dx in -2..=2_i32 {
            let r2 = (dx * dx + dy * dy) as f32;
            spatial[((dy + 2) * 5 + (dx + 2)) as usize] = (-r2 * inv_2s2).exp();
        }
    }

    let lab_src: Vec<[f32; 4]> = src
        .data()
        .iter()
        .map(|&px| oklab::bgra_u8_to_oklaba_f32(px))
        .collect();

    let process_row = |y: usize, row_out: &mut [Color4<u8>]| {
        let yi = y as i32;
        let hi = h as i32;
        let wi = w as i32;
        for (x, out_px) in row_out.iter_mut().enumerate() {
            let center = lab_src[y * w + x];
            let xi = x as i32;
            let mut acc = [0.0_f32; 4];
            let mut wsum = 0.0_f32;
            for dy in -2..=2_i32 {
                let ny = yi + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                let row_off = ny as usize * w;
                let ky = ((dy + 2) * 5) as usize;
                for dx in -2..=2_i32 {
                    let nx = xi + dx;
                    if nx < 0 || nx >= wi {
                        continue;
                    }
                    let nb = lab_src[row_off + nx as usize];
                    let d2 = oklab::oklaba_dist_sq_f32(center, nb);
                    let wt = spatial[ky + (dx + 2) as usize] * (-d2 * inv_2r2).exp();
                    acc[0] += wt * nb[0];
                    acc[1] += wt * nb[1];
                    acc[2] += wt * nb[2];
                    acc[3] += wt * nb[3];
                    wsum += wt;
                }
            }
            let inv = if wsum > 0.0 { 1.0_f32 / wsum } else { 1.0_f32 };
            *out_px = oklab::oklaba_f32_to_bgra_f32([
                acc[0] * inv,
                acc[1] * inv,
                acc[2] * inv,
                acc[3] * inv,
            ])
            .to_u8();
        }
    };

    if n >= 4096 {
        dst.data_mut()
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row_out)| process_row(y, row_out));
    } else {
        for (y, row_out) in dst.data_mut().chunks_mut(w).enumerate() {
            process_row(y, row_out);
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilateral_oklab_smooths_flat_noise() {
        let (w, h) = (16usize, 16usize);
        let mut img = Array2::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let n = if (x + y) % 2 == 0 { 4i32 } else { -4i32 };
                let v = (128 + n).clamp(0, 255) as u8;
                *img.get_mut(x, y) = Color4::new(v, v, v, 255);
            }
        }
        let out = apply_bilateral_oklab_5x5(&img, 1.2, 0.05);
        let src_spread: i32 = img.data().iter().map(|p| (p.d[0] as i32 - 128).abs()).sum();
        let out_spread: i32 = out.data().iter().map(|p| (p.d[0] as i32 - 128).abs()).sum();
        assert!(
            out_spread < src_spread,
            "expected noise reduction: out_spread={out_spread} >= src_spread={src_spread}"
        );
    }

    #[test]
    fn bilateral_oklab_preserves_sharp_edge() {
        let (w, h) = (16usize, 16usize);
        let mut img = Array2::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = if x < 8 { 0u8 } else { 255u8 };
                *img.get_mut(x, y) = Color4::new(v, v, v, 255);
            }
        }
        let out = apply_bilateral_oklab_5x5(&img, 1.2, 0.035);
        assert!(
            out.get(7, 8).d[0] <= 2,
            "left edge bled: {:?}",
            out.get(7, 8)
        );
        assert!(
            out.get(8, 8).d[0] >= 253,
            "right edge bled: {:?}",
            out.get(8, 8)
        );
    }
}
