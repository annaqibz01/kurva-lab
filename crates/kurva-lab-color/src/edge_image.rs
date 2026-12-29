//! `EdgeImage` and 4D `ColorHistogram` matching `data_structures.cpp`.

use kurva_lab_core::{Array2, Color4, oklab};

/// Target number of interior samples for deterministic MAD Laplacian noise estimation.
const NOISE_SAMPLE_TARGET: usize = 16_384;
/// Normalizer for the 5-point 2D discrete Laplacian `[4, -1, -1, -1, -1]`: `sqrt(16 + 4) = sqrt(20)`.
const LAPLACIAN_NORM: f32 = 4.472_136_f32;
/// Consistency constant relating MAD to standard deviation for a Gaussian distribution.
const MAD_TO_SIGMA: f32 = 1.482_6_f32;
/// Multiplier converting estimated Oklab noise sigma into the Cauchy edge half-weight threshold.
const EDGE_NOISE_SIGMA_MULT: f32 = 2.5_f32;

/// Estimates the perceptual Oklab noise floor (`σ_n`) using the robust median absolute deviation
/// (MAD) of the 4-neighbor high-pass discrete Laplacian on a deterministic interior stride sample.
pub fn estimate_noise_sigma_oklab(src: &Array2<Color4<u8>>) -> f32 {
    let w = src.width();
    let h = src.height();
    if w < 3 || h < 3 {
        return 0.0;
    }
    let inner_w = w - 2;
    let inner_h = h - 2;
    let total_inner = inner_w * inner_h;
    let stride = (total_inner / NOISE_SAMPLE_TARGET).max(1);
    let data = src.data();

    let mut mags = Vec::with_capacity(total_inner.div_ceil(stride));
    let mut idx = 0usize;
    while idx < total_inner {
        let iy = idx / inner_w;
        let ix = idx - iy * inner_w;
        let x = ix + 1;
        let y = iy + 1;
        let row = y * w;
        let c = oklab::bgra_u8_to_oklaba_f32(data[row + x]);
        let n = oklab::bgra_u8_to_oklaba_f32(data[row - w + x]);
        let s = oklab::bgra_u8_to_oklaba_f32(data[row + w + x]);
        let l = oklab::bgra_u8_to_oklaba_f32(data[row + x - 1]);
        let r = oklab::bgra_u8_to_oklaba_f32(data[row + x + 1]);

        let dl = 4.0 * c[0] - (n[0] + s[0] + l[0] + r[0]);
        let da = 4.0 * c[1] - (n[1] + s[1] + l[1] + r[1]);
        let db = 4.0 * c[2] - (n[2] + s[2] + l[2] + r[2]);
        let mag = (dl * dl + da * da + db * db).sqrt() / LAPLACIAN_NORM;
        if mag.is_finite() {
            mags.push(mag);
        }
        idx += stride;
    }

    if mags.is_empty() {
        return 0.0;
    }
    let mid = mags.len() / 2;
    let (_, median, _) = mags.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    (*median * MAD_TO_SIGMA).max(0.0)
}

#[derive(Debug, Clone)]
pub struct EdgeImage {
    pub edge_data: Array2<u8>,
    pub edge_weight_scale: f64,
    pub edge_weight_floor: f64,
    /// Populated only by `update_oklab_adaptive` (`VectorGraphV2`). Empty in `LegacyV1_1`.
    pub adaptive_weights: Vec<f32>,
    /// Last estimated Oklab noise sigma (`σ_n`) from `update_oklab_adaptive`.
    pub noise_sigma: f32,
}

impl Default for EdgeImage {
    fn default() -> Self {
        Self {
            edge_data: Array2::default(),
            edge_weight_scale: 42.0,
            edge_weight_floor: 0.0032,
            adaptive_weights: Vec::new(),
            noise_sigma: 0.0,
        }
    }
}

impl EdgeImage {
    pub fn update(&mut self, src: &Array2<Color4<u8>>) {
        use rayon::prelude::*;

        self.adaptive_weights.clear();
        self.noise_sigma = 0.0;
        let w = src.width();
        let h = src.height();
        if w == 0 || h == 0 {
            return;
        }
        self.edge_data.reset(w, h);
        const SCALE: f32 = 1.0 / 3.464_101_6_f32;
        let data = src.data();
        let out = self.edge_data.data_mut();

        let compute_row = |y: usize, out_row: &mut [u8]| {
            let y1 = if y != 0 { y - 1 } else { (h - 1).min(y + 1) };
            let y2 = if y < h - 1 {
                y + 1
            } else {
                y.saturating_sub(1)
            };
            let row = y * w;
            let row1 = y1 * w;
            let row2 = y2 * w;
            for (x, dst) in out_row.iter_mut().enumerate().take(w) {
                let x1 = if x != 0 { x - 1 } else { (w - 1).min(x + 1) };
                let x2 = if x < w - 1 {
                    x + 1
                } else {
                    x.saturating_sub(1)
                };
                let c = data[row + x].d;
                let cu = [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32];
                let dsq = |p: Color4<u8>| -> f32 {
                    let d0 = cu[0] - p.d[0] as f32;
                    let d1 = cu[1] - p.d[1] as f32;
                    let d2 = cu[2] - p.d[2] as f32;
                    let d3 = cu[3] - p.d[3] as f32;
                    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                };
                let d2 = dsq(data[row1 + x])
                    + dsq(data[row2 + x])
                    + dsq(data[row + x1])
                    + dsq(data[row + x2]);
                *dst = (d2.sqrt() * SCALE).clamp(0.0, 255.0) as u8;
            }
        };

        if w * h >= 32_768 {
            out.par_chunks_mut(w)
                .enumerate()
                .for_each(|(y, out_row)| compute_row(y, out_row));
        } else {
            for (y, out_row) in out.chunks_mut(w).enumerate() {
                compute_row(y, out_row);
            }
        }
    }

    /// Computes noise-adaptive perceptual Oklab Cauchy edge weights (`VectorGraphV2`).
    /// Returns the estimated Oklab noise sigma (`σ_n`) so callers can reuse it for denoising.
    pub fn update_oklab_adaptive(&mut self, src: &Array2<Color4<u8>>) -> f32 {
        use rayon::prelude::*;

        let w = src.width();
        let h = src.height();
        if w == 0 || h == 0 {
            self.adaptive_weights.clear();
            self.noise_sigma = 0.0;
            return 0.0;
        }
        let sigma_n = estimate_noise_sigma_oklab(src);
        self.noise_sigma = sigma_n;
        let denom = (EDGE_NOISE_SIGMA_MULT * sigma_n).max(oklab::OKLAB_JND);
        let inv_denom = 1.0_f32 / denom;
        let floor = self.edge_weight_floor as f32;

        self.edge_data.reset(w, h);
        self.adaptive_weights.resize(w * h, 1.0_f32);
        let data = src.data();
        let oklab_buf: Vec<[f32; 4]> = if w * h >= 32_768 {
            data.par_iter()
                .map(|&px| oklab::bgra_u8_to_oklaba_f32(px))
                .collect()
        } else {
            data.iter()
                .map(|&px| oklab::bgra_u8_to_oklaba_f32(px))
                .collect()
        };
        let out_u8 = self.edge_data.data_mut();
        let out_w = &mut self.adaptive_weights;

        let compute_row = |y: usize, u8_row: &mut [u8], w_row: &mut [f32]| {
            let y1 = if y != 0 { y - 1 } else { (h - 1).min(y + 1) };
            let y2 = if y < h - 1 {
                y + 1
            } else {
                y.saturating_sub(1)
            };
            let row = y * w;
            let row1 = y1 * w;
            let row2 = y2 * w;
            for x in 0..w {
                let x1 = if x != 0 { x - 1 } else { (w - 1).min(x + 1) };
                let x2 = if x < w - 1 {
                    x + 1
                } else {
                    x.saturating_sub(1)
                };
                let c = oklab_buf[row + x];
                let d1 = oklab::oklaba_dist_sq_f32(c, oklab_buf[row1 + x]);
                let d2 = oklab::oklaba_dist_sq_f32(c, oklab_buf[row2 + x]);
                let d3 = oklab::oklaba_dist_sq_f32(c, oklab_buf[row + x1]);
                let d4 = oklab::oklaba_dist_sq_f32(c, oklab_buf[row + x2]);
                let de = d1.max(d2).max(d3).max(d4).sqrt();
                let r = de * inv_denom;
                w_row[x] = (1.0_f32 / (1.0_f32 + r * r)).clamp(floor, 1.0_f32);
                u8_row[x] = (r * 127.5_f32).clamp(0.0_f32, 255.0_f32) as u8;
            }
        };

        if w * h >= 32_768 {
            out_u8
                .par_chunks_mut(w)
                .zip(out_w.par_chunks_mut(w))
                .enumerate()
                .for_each(|(y, (u8_row, w_row))| compute_row(y, u8_row, w_row));
        } else {
            for (y, (u8_row, w_row)) in out_u8.chunks_mut(w).zip(out_w.chunks_mut(w)).enumerate() {
                compute_row(y, u8_row, w_row);
            }
        }
        sigma_n
    }

    #[inline]
    pub fn get_edge_weight(&self, k: usize) -> f64 {
        if !self.adaptive_weights.is_empty() {
            return self
                .adaptive_weights
                .get(k)
                .copied()
                .unwrap_or(self.edge_weight_floor as f32) as f64;
        }
        let Some(&b) = self.edge_data.data().get(k) else {
            return self.edge_weight_floor;
        };
        let w = 1.0 - (b as f64 / 255.0) * self.edge_weight_scale;
        if w < self.edge_weight_floor {
            self.edge_weight_floor
        } else {
            w
        }
    }
}

/// 4D BGRA histogram (8 or 16 bins per channel) matching `ColorHistogram`.
#[derive(Debug, Clone)]
pub struct ColorHistogram {
    pub num_bins: usize,
    bins: Vec<f64>,
    pub total: f64,
}

impl ColorHistogram {
    pub fn new(num_bins: usize) -> Self {
        let b = if num_bins == 8 { 8 } else { 16 };
        Self {
            num_bins: b,
            bins: vec![0.0; b * b * b * b],
            total: 0.0,
        }
    }

    #[inline]
    fn idx(&self, i0: usize, i1: usize, i2: usize, i3: usize) -> usize {
        let b = self.num_bins;
        i0 + i1 * b + i2 * b * b + i3 * b * b * b
    }

    #[inline]
    pub fn add_color(&mut self, c: Color4<u8>, weight: f64) {
        let shift = if self.num_bins == 8 { 5 } else { 4 };
        let idx = self.idx(
            (c.d[0] >> shift) as usize,
            (c.d[1] >> shift) as usize,
            (c.d[2] >> shift) as usize,
            (c.d[3] >> shift) as usize,
        );
        self.bins[idx] += weight;
        self.total += weight;
    }

    pub fn zero_out_color(&mut self, c: Color4<u8>, use26: bool) {
        let shift = if self.num_bins == 8 { 5 } else { 4 };
        let i0 = (c.d[0] >> shift) as i32;
        let i1 = (c.d[1] >> shift) as i32;
        let i2 = (c.d[2] >> shift) as i32;
        let i3 = (c.d[3] >> shift) as i32;
        if !use26 {
            let idx = self.idx(i0 as usize, i1 as usize, i2 as usize, i3 as usize);
            self.total -= self.bins[idx];
            self.bins[idx] = 0.0;
            return;
        }
        let max_b = self.num_bins as i32 - 1;
        for a in (i3 - 1).max(0)..=(i3 + 1).min(max_b) {
            for b in (i2 - 1).max(0)..=(i2 + 1).min(max_b) {
                for g in (i1 - 1).max(0)..=(i1 + 1).min(max_b) {
                    for r in (i0 - 1).max(0)..=(i0 + 1).min(max_b) {
                        let idx = self.idx(r as usize, g as usize, b as usize, a as usize);
                        self.total -= self.bins[idx];
                        self.bins[idx] = 0.0;
                    }
                }
            }
        }
    }

    #[inline]
    pub fn total_weight(&self) -> f64 {
        self.total
    }

    pub fn find_peaks(&self, use_26_connected: bool) -> (Vec<Color4<u8>>, Vec<f64>) {
        self.find_peaks_min_weight(use_26_connected, 2.0)
    }

    pub fn find_peaks_min_weight(
        &self,
        use_26_connected: bool,
        min_weight: f64,
    ) -> (Vec<Color4<u8>>, Vec<f64>) {
        let nb = self.num_bins;
        let shift = if nb == 8 { 5 } else { 4 };
        let half = 1u8 << (shift - 1);
        let mut peaks: Vec<(f64, Color4<u8>)> = Vec::new();

        for i3 in 0..nb {
            for i2 in 0..nb {
                for i1 in 0..nb {
                    for i0 in 0..nb {
                        let w = self.bins[self.idx(i0, i1, i2, i3)];
                        if w < min_weight || w <= 0.0 {
                            continue;
                        }
                        if self.is_local_peak(i0, i1, i2, i3, w, use_26_connected) {
                            let c = Color4::new(
                                ((i0 << shift) as u8).saturating_add(half),
                                ((i1 << shift) as u8).saturating_add(half),
                                ((i2 << shift) as u8).saturating_add(half),
                                ((i3 << shift) as u8).saturating_add(half),
                            );
                            peaks.push((w, c));
                        }
                    }
                }
            }
        }
        peaks.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.pack_le().cmp(&b.1.pack_le()))
        });
        let colors = peaks.iter().map(|p| p.1).collect();
        let weights = peaks.iter().map(|p| p.0).collect();
        (colors, weights)
    }

    fn is_local_peak(
        &self,
        i0: usize,
        i1: usize,
        i2: usize,
        i3: usize,
        w: f64,
        use_26: bool,
    ) -> bool {
        let nb = self.num_bins as i32;
        if !use_26 {
            const OFF: [[i32; 4]; 8] = [
                [1, 0, 0, 0],
                [-1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, -1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1],
                [0, 0, 0, -1],
            ];
            for o in OFF {
                let n0 = i0 as i32 + o[0];
                let n1 = i1 as i32 + o[1];
                let n2 = i2 as i32 + o[2];
                let n3 = i3 as i32 + o[3];
                if n0 < 0
                    || n0 >= nb
                    || n1 < 0
                    || n1 >= nb
                    || n2 < 0
                    || n2 >= nb
                    || n3 < 0
                    || n3 >= nb
                {
                    continue;
                }
                if self.bins[self.idx(n0 as usize, n1 as usize, n2 as usize, n3 as usize)] > w {
                    return false;
                }
            }
            return true;
        }
        for d3 in -1..=1_i32 {
            let n3 = i3 as i32 + d3;
            if n3 < 0 || n3 >= nb {
                continue;
            }
            for d2 in -1..=1_i32 {
                let n2 = i2 as i32 + d2;
                if n2 < 0 || n2 >= nb {
                    continue;
                }
                for d1 in -1..=1_i32 {
                    let n1 = i1 as i32 + d1;
                    if n1 < 0 || n1 >= nb {
                        continue;
                    }
                    for d0 in -1..=1_i32 {
                        let n0 = i0 as i32 + d0;
                        if n0 < 0 || n0 >= nb || (d0 == 0 && d1 == 0 && d2 == 0 && d3 == 0) {
                            continue;
                        }
                        if self.bins[self.idx(n0 as usize, n1 as usize, n2 as usize, n3 as usize)]
                            > w
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_sigma_is_zero_on_flat_image_and_positive_on_noisy_image() {
        let flat = Array2::from_val(32, 32, Color4::new(120, 140, 160, 255));
        assert_eq!(estimate_noise_sigma_oklab(&flat), 0.0);

        let mut noisy = Array2::from_val(32, 32, Color4::new(120, 140, 160, 255));
        for y in 0..32 {
            for x in 0..32 {
                let delta = if (x + y) % 2 == 0 { 12i16 } else { -12i16 };
                let p = noisy.get_mut(x, y);
                p.d[0] = (p.d[0] as i16 + delta).clamp(0, 255) as u8;
                p.d[1] = (p.d[1] as i16 + delta).clamp(0, 255) as u8;
                p.d[2] = (p.d[2] as i16 + delta).clamp(0, 255) as u8;
            }
        }
        let sigma = estimate_noise_sigma_oklab(&noisy);
        assert!(sigma > 0.01, "expected positive noise sigma, got {sigma}");
    }

    #[test]
    fn adaptive_edge_weights_separate_flat_interior_from_hard_edge() {
        let mut img = Array2::from_val(32, 32, Color4::new(0, 0, 0, 255));
        for y in 0..32 {
            for x in 16..32 {
                *img.get_mut(x, y) = Color4::new(255, 255, 255, 255);
            }
        }
        let mut edge = EdgeImage::default();
        let sigma = edge.update_oklab_adaptive(&img);
        assert!(sigma < 0.004, "step edge should stay clean: {sigma}");
        let w_flat = edge.get_edge_weight(img.index_of(4, 16));
        let w_edge = edge.get_edge_weight(img.index_of(15, 16));
        assert!((w_flat - 1.0).abs() < 1e-5, "flat weight={w_flat}");
        assert!(w_edge < 0.01, "hard edge weight={w_edge}");
    }
}
