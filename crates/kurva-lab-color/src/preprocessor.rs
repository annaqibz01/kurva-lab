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
