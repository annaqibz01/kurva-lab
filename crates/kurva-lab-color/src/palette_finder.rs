//! Palette finder (`palette_finder.cpp`) optimized with `f32` preconverted pixels,
//! deterministic parallel `k = 2..=12` sweep, and fast fixed-`k` execution.

use kurva_lab_core::{Array2, Color4, Palette, my_prng_vm, oklab};
use rayon::prelude::*;

use crate::edge_image::{ColorHistogram, EdgeImage};

#[derive(Debug, Clone)]
pub struct PaletteFinder {
    pub cost_per_color: f64,
    pub use_16_hist_bins: bool,
    pub use_26_connected_peaks: bool,
    pub peak_colors: Vec<Color4<u8>>,
    pub peak_weights: Vec<f64>,
    pub candidate_palettes: Vec<Palette>,
    pub candidate_costs: Vec<f64>,
    pub candidate_sse: Vec<f64>,
    pub best_num_colors: usize,
    pub palette_mode_tag: String,
}

impl Default for PaletteFinder {
    fn default() -> Self {
        Self {
            cost_per_color: 0.25,
            use_16_hist_bins: false,
            use_26_connected_peaks: true,
            peak_colors: Vec::new(),
            peak_weights: Vec::new(),
            candidate_palettes: vec![Palette::default(); 13],
            candidate_costs: vec![f64::INFINITY; 13],
            candidate_sse: vec![f64::INFINITY; 13],
            best_num_colors: 2,
            palette_mode_tag: "2".to_string(),
        }
    }
}

/// Exact `PaletteFinder::randomizeColor`: 3 PRNG draws in R, G, B order (indices 2, 1, 0), alpha=1.0.
#[inline]
pub fn randomize_color() -> Color4<f32> {
    let c2 = my_prng_vm() as f32;
    let c1 = my_prng_vm() as f32;
    let c0 = my_prng_vm() as f32;
    Color4::new(c0, c1, c2, 1.0_f32)
}

#[inline]
fn oklab_bin_idx(cf: [f32; 4]) -> usize {
    let bl = (cf[0].clamp(0.0, 0.9999) * 16.0) as usize;
    let ba =
        (((cf[1] - oklab::OKLAB_A_MIN) / oklab::OKLAB_A_SPAN).clamp(0.0, 0.9999) * 16.0) as usize;
    let bb =
        (((cf[2] - oklab::OKLAB_B_MIN) / oklab::OKLAB_B_SPAN).clamp(0.0, 0.9999) * 16.0) as usize;
    (bl << 8) | (ba << 4) | bb
}

/// Deterministic dominant-color seed computed directly in perceptual Oklab `[L, a, b, alpha]`.
fn find_dominant_oklab_seed(
    px: &[[f32; 4]],
    weights: &[f32],
    is_aa: bool,
    step: usize,
) -> [f32; 4] {
    let mut bin_w = vec![0.0_f64; 4096];
    let mut bin_sum = vec![[0.0_f64; 4]; 4096];
    let mut best_bin = 0usize;
    let mut best_w = -1.0_f64;
    let sample_len = px.len().div_ceil(step);
    for si in 0..sample_len {
        let idx = si * step;
        let cf = px[idx];
        let w = if is_aa {
            weights[idx].max(0.0) as f64
        } else {
            1.0_f64
        };
        let bi = oklab_bin_idx(cf);
        bin_w[bi] += w;
        let s = &mut bin_sum[bi];
        s[0] += w * cf[0] as f64;
        s[1] += w * cf[1] as f64;
        s[2] += w * cf[2] as f64;
        s[3] += w * cf[3] as f64;
        if bin_w[bi] > best_w {
            best_w = bin_w[bi];
            best_bin = bi;
        }
    }
    if best_w <= 0.0 {
        return px[0];
    }
    let inv = 1.0 / best_w;
    let s = bin_sum[best_bin];
    [
        (s[0] * inv) as f32,
        (s[1] * inv) as f32,
        (s[2] * inv) as f32,
        (s[3] * inv) as f32,
    ]
}

/// Deterministic farthest-first `k-means++` seeding in Oklab `[L, a, b, alpha]` space.
///
/// Samples up to `8192` evenly spaced pixels so seeding stays O(1 ms) on megapixel images
/// while reliably capturing rare high-contrast accent colors.
fn seed_centers_kmeans_pp(
    k: usize,
    px: &[[f32; 4]],
    weights: &[f32],
    is_aa: bool,
) -> Vec<[f32; 4]> {
    let n = px.len();
    let mut centers = Vec::with_capacity(k);
    if n == 0 || k == 0 {
        return centers;
    }
    let step = (n / 8192).max(1);
    centers.push(find_dominant_oklab_seed(px, weights, is_aa, step));
    if k == 1 {
        return centers;
    }

    let sample_len = n.div_ceil(step);
    let mut min_d2 = vec![f32::MAX; sample_len];

    for _ in 1..k {
        let last = *centers.last().expect("centers non-empty");
        let mut best_score = -1.0_f32;
        let mut best_px = px[0];
        for (si, slot) in min_d2.iter_mut().enumerate() {
            let idx = si * step;
            let cf = px[idx];
            let d2 = oklab::oklaba_dist_sq_f32(cf, last);
            if d2 < *slot {
                *slot = d2;
            }
            let w = if is_aa {
                weights[idx].max(0.0)
            } else {
                1.0_f32
            };
            let score = *slot * w;
            if score > best_score {
                best_score = score;
                best_px = cf;
            }
        }
        centers.push(best_px);
    }
    centers
}

fn preconvert_pixels_and_weights(
    img: &Array2<Color4<u8>>,
    edge: &EdgeImage,
    is_aa: bool,
) -> (Vec<[f32; 4]>, Vec<f32>) {
    let n = img.len();
    let mut px = Vec::with_capacity(n);
    for &c in img.data() {
        px.push(oklab::bgra_u8_to_oklaba_f32(c));
    }
    let weights = if is_aa {
        (0..n).map(|k| edge.get_edge_weight(k) as f32).collect()
    } else {
        Vec::new()
    };
    (px, weights)
}

struct KmeansConfig<'a> {
    k: usize,
    img: &'a Array2<Color4<u8>>,
    px: &'a [[f32; 4]],
    weights: &'a [f32],
    is_aa: bool,
    compute_cost: bool,
    seed: u64,
}

impl PaletteFinder {
    pub fn initialize(&mut self) {
        self.candidate_palettes = vec![Palette::default(); 13];
        self.candidate_costs = vec![f64::INFINITY; 13];
        self.candidate_sse = vec![f64::INFINITY; 13];
        self.peak_colors.clear();
        self.peak_weights.clear();
        self.best_num_colors = 2;
    }

    pub fn find_peaks(&mut self, img: &Array2<Color4<u8>>, edge: &EdgeImage, is_aa: bool) {
        let mut hist = ColorHistogram::new(if self.use_16_hist_bins { 16 } else { 8 });
        for (k, &px) in img.data().iter().enumerate() {
            let w = if is_aa { edge.get_edge_weight(k) } else { 1.0 };
            hist.add_color(px, w);
        }
        let (colors, weights) = hist.find_peaks(self.use_26_connected_peaks);
        self.peak_colors = colors;
        self.peak_weights = weights;
    }

    #[inline]
    pub fn palette_cost(&self, sse: f64, k: usize) -> f64 {
        (sse + 1.0).log10() + (k as f64 - 2.0) * self.cost_per_color
    }

    pub fn run_kmeans(
        &self,
        k: usize,
        img: &Array2<Color4<u8>>,
        edge: &EdgeImage,
        is_aa: bool,
    ) -> (Palette, f64) {
        let (px, weights) = preconvert_pixels_and_weights(img, edge, is_aa);
        self.run_kmeans_preconverted(&KmeansConfig {
            k,
            img,
            px: &px,
            weights: &weights,
            is_aa,
            compute_cost: true,
            seed: 0x9E37_79B9_7F4A_7C15 ^ (k as u64),
        })
    }

    fn run_kmeans_preconverted(&self, cfg: &KmeansConfig<'_>) -> (Palette, f64) {
        let k = cfg.k;
        let img = cfg.img;
        let px = cfg.px;
        let weights = cfg.weights;
        let is_aa = cfg.is_aa;
        let compute_cost = cfg.compute_cost;
        let seed = cfg.seed;
        let mut pal = Palette::default();
        if img.is_empty() || k == 0 {
            return (pal, 0.0);
        }
        let n = px.len();
        let _ = seed;
        let mut centers = seed_centers_kmeans_pp(k, px, weights, is_aa);

        let mut assign = vec![0usize; n];
        let mut sum_c = vec![[0.0_f64; 4]; k];
        let mut sum_w = vec![0.0_f64; k];
        let mut out_sse = 0.0;
        let mut converged = false;

        for iter in 0..10 {
            let final_pass = iter == 9 || converged;
            sum_w.fill(0.0);
            sum_c.fill([0.0; 4]);

            let mut sse = 0.0_f64;
            let mut worst_d = -1.0_f32;
            let mut worst_px = px[0];
            if is_aa {
                for ((&cf, &wf), dst_assign) in px.iter().zip(weights.iter()).zip(assign.iter_mut())
                {
                    let (best, best_d) = kurva_lab_core::simd::nearest_center_f32(cf, &centers);
                    *dst_assign = best;
                    sse += best_d as f64;
                    if best_d > worst_d {
                        worst_d = best_d;
                        worst_px = cf;
                    }
                    let w = wf as f64;
                    let sc = &mut sum_c[best];
                    sc[0] += w * cf[0] as f64;
                    sc[1] += w * cf[1] as f64;
                    sc[2] += w * cf[2] as f64;
                    sc[3] += w * cf[3] as f64;
                    sum_w[best] += w;
                }
            } else {
                for (&cf, dst_assign) in px.iter().zip(assign.iter_mut()) {
                    let (best, best_d) = kurva_lab_core::simd::nearest_center_f32(cf, &centers);
                    *dst_assign = best;
                    sse += best_d as f64;
                    if best_d > worst_d {
                        worst_d = best_d;
                        worst_px = cf;
                    }
                    let sc = &mut sum_c[best];
                    sc[0] += cf[0] as f64;
                    sc[1] += cf[1] as f64;
                    sc[2] += cf[2] as f64;
                    sc[3] += cf[3] as f64;
                    sum_w[best] += 1.0;
                }
            }
            out_sse = sse;
            if final_pass && converged {
                break;
            }

            let mut max_diff = 0.0_f32;
            for i in 0..k {
                let next_c = if sum_w[i] <= 0.0 {
                    worst_px
                } else {
                    let inv = 1.0 / sum_w[i];
                    [
                        (sum_c[i][0] * inv) as f32,
                        (sum_c[i][1] * inv) as f32,
                        (sum_c[i][2] * inv) as f32,
                        (sum_c[i][3] * inv) as f32,
                    ]
                };
                for c in 0..4 {
                    let d = (centers[i][c] - next_c[c]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
                centers[i] = next_c;
            }
            converged = max_diff < 0.004_f32;
        }

        pal.reset(k);
        for i in 0..k {
            if sum_w[i] == 0.0 {
                pal.set_color_f32(i, Color4::new(0.0, 0.0, 0.0, 0.0));
            } else {
                let uc = oklab::oklaba_f32_to_bgra_f32(centers[i]).to_u8();
                pal.set_color_f32(i, uc.to_f32());
            }
        }

        if compute_cost {
            if is_aa {
                out_sse = compute_aa_simplex_cost(img, &assign, &pal);
            } else {
                // Keep candidate_sse / palette_cost on the sRGB scale expected by the classifier.
                let mut srgb_sse = 0.0_f64;
                for (&uc, &a) in img.data().iter().zip(assign.iter()) {
                    srgb_sse += uc.to_f32().dist_sq_f64(pal.colors[a]);
                }
                out_sse = srgb_sse;
            }
        }
        (pal, out_sse)
    }

    pub fn compute_all_palettes(
        &mut self,
        max_colors: usize,
        img: &Array2<Color4<u8>>,
        edge: &EdgeImage,
        is_aa: bool,
    ) {
        let mc = max_colors.clamp(2, 12);
        self.candidate_palettes = vec![Palette::default(); 13];
        self.candidate_costs = vec![f64::INFINITY; 13];
        self.candidate_sse = vec![f64::INFINITY; 13];

        let (px, weights) = preconvert_pixels_and_weights(img, edge, is_aa);
        let results: Vec<(usize, Palette, f64)> = (2..=mc)
            .into_par_iter()
            .map(|k| {
                let seed = 0x9E37_79B9_7F4A_7C15 ^ (k as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let (pal, sse) = self.run_kmeans_preconverted(&KmeansConfig {
                    k,
                    img,
                    px: &px,
                    weights: &weights,
                    is_aa,
                    compute_cost: true,
                    seed,
                });
                (k, pal, sse)
            })
            .collect();

        let mut best_cost = f64::INFINITY;
        self.best_num_colors = 2;
        for (k, pal, sse) in results {
            let cost = self.palette_cost(sse, k);
            self.candidate_palettes[k] = pal;
            self.candidate_sse[k] = (sse + 1.0).log10();
            self.candidate_costs[k] = cost;
            if cost < best_cost {
                best_cost = cost;
                self.best_num_colors = k;
            }
        }
    }

    pub fn compute_palette_features(
        &self,
        img: &Array2<Color4<u8>>,
        edge: &EdgeImage,
        is_aa: bool,
    ) -> [f64; 62] {
        let mut f = [0.0_f64; 62];
        let n = img.len();
        let mut packed: Vec<u32> = img.data().iter().map(|px| px.pack_le()).collect();
        packed.sort_unstable();
        packed.dedup();
        let unique_count = packed.len();

        let mut by_cost = [(f64::INFINITY, -1i32); 13];
        let mut by_err = [(f64::INFINITY, -1i32); 13];
        let mut min_err = f64::INFINITY;
        let mut max_err = f64::NEG_INFINITY;
        for k in 2..=12 {
            by_cost[k] = (self.candidate_costs[k], k as i32);
            by_err[k] = (self.candidate_sse[k], k as i32);
            min_err = min_err.min(self.candidate_sse[k]);
            max_err = max_err.max(self.candidate_sse[k]);
        }
        let denom = max_err - min_err;
        let mut norm_err = [1.0_f64; 13];
        for k in 2..=12 {
            norm_err[k] = if denom != 0.0 {
                (self.candidate_sse[k] - min_err) / denom
            } else {
                0.0
            };
        }

        let cmp = |a: &(f64, i32), b: &(f64, i32)| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        };
        by_cost.sort_by(cmp);
        by_err.sort_by(cmp);

        let mut cost_rank = [-1i32; 13];
        let mut err_rank = [-1i32; 13];
        for r in 0..13 {
            if (2..=12).contains(&by_cost[r].1) {
                cost_rank[by_cost[r].1 as usize] = r as i32;
            }
            if (2..=12).contains(&by_err[r].1) {
                err_rank[by_err[r].1 as usize] = r as i32;
            }
        }

        f[0] = unique_count as f64;
        f[1] = n as f64;
        for i in 0..4 {
            f[2 + i] = by_cost[i].1 as f64;
            f[6 + i] = by_err[i].1 as f64;
            f[10 + i] = by_err[i].0;
        }
        for k in 2..=12 {
            f[14 + (k - 2)] = cost_rank[k] as f64;
            f[25 + (k - 2)] = err_rank[k] as f64;
            f[38 + (k - 2)] = norm_err[k];
        }
        f[36] = self.peak_colors.len() as f64;
        f[37] = self
            .peak_weights
            .iter()
            .copied()
            .reduce(f64::min)
            .unwrap_or(0.0);
        f[49] = min_err;
        f[50] = max_err;

        let (px, weights) = preconvert_pixels_and_weights(img, edge, is_aa);
        for k in 2..=12 {
            let pal = &self.candidate_palettes[k];
            if pal.is_empty() {
                continue;
            }
            let mut cnt = vec![0.0_f64; pal.len()];
            let pcols: Vec<[f32; 4]> = pal
                .colors
                .iter()
                .map(|&c| oklab::bgra_f32_to_oklaba_f32(c))
                .collect();
            for (p, &cf) in px.iter().enumerate() {
                let (best, _) = kurva_lab_core::simd::nearest_center_f32(cf, &pcols);
                cnt[best] += if is_aa { weights[p] as f64 } else { 1.0 };
            }
            f[51 + (k - 2)] = cnt.into_iter().reduce(f64::min).unwrap_or(0.0);
        }
        f
    }

    pub fn execute(
        &mut self,
        use_fixed: bool,
        fixed_num_colors: usize,
        img: &Array2<Color4<u8>>,
        edge: &EdgeImage,
        is_aa: bool,
    ) -> Palette {
        self.initialize();
        self.find_peaks(img, edge, is_aa);
        if use_fixed && fixed_num_colors >= 1 {
            // Post-v1.1 fast path: compute only the requested fixed palette directly.
            let (px, weights) = preconvert_pixels_and_weights(img, edge, is_aa);
            let seed = 0x9E37_79B9_7F4A_7C15 ^ (fixed_num_colors as u64);
            let (custom, _) = self.run_kmeans_preconverted(&KmeansConfig {
                k: fixed_num_colors,
                img,
                px: &px,
                weights: &weights,
                is_aa,
                compute_cost: false,
                seed,
            });
            self.best_num_colors = fixed_num_colors;
            custom
        } else {
            self.compute_all_palettes(12, img, edge, is_aa);
            let f = self.compute_palette_features(img, edge, is_aa);
            let tag = crate::classifier::classify_palette_mode(&f);
            self.palette_mode_tag = tag.to_string();
            let chosen = if tag == "13" {
                self.best_num_colors
            } else {
                tag.parse::<usize>().unwrap_or(2).clamp(2, 12)
            };
            self.best_num_colors = chosen;
            self.candidate_palettes[chosen].clone()
        }
    }
}

fn compute_aa_simplex_cost(img: &Array2<Color4<u8>>, assign: &[usize], pal: &Palette) -> f64 {
    let w = img.width();
    let h = img.height();
    let mut bnd = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let id = assign[x + y * w];
            let mut is_bnd = false;
            'outer: for dy in -1..=1_i32 {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                for dx in -1..=1_i32 {
                    let nx = x as i32 + dx;
                    if nx < 0 || nx >= w as i32 {
                        continue;
                    }
                    if assign[nx as usize + ny as usize * w] != id {
                        is_bnd = true;
                        break 'outer;
                    }
                }
            }
            bnd[x + y * w] = is_bnd;
        }
    }

    let mut total_err = 0.0;
    let mut n_cols = [Color4::new(0.0_f32, 0.0, 0.0, 0.0); 10];
    let mut n_ids = [0usize; 10];
    for y in 0..h {
        for x in 0..w {
            let p = x + y * w;
            let cf = img.data()[p].to_f32();
            if !bnd[p] {
                total_err += cf.dist_sq_f64(pal.colors[assign[p]]);
                continue;
            }
            let mut m = 0usize;
            n_ids[m] = assign[p];
            n_cols[m] = pal.colors[assign[p]];
            m += 1;
            for dy in -1..=1_i32 {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                for dx in -1..=1_i32 {
                    let nx = x as i32 + dx;
                    if nx < 0 || nx >= w as i32 {
                        continue;
                    }
                    let nid = assign[nx as usize + ny as usize * w];
                    if !n_ids[..m].contains(&nid) && m < 10 {
                        n_ids[m] = nid;
                        n_cols[m] = pal.colors[nid];
                        m += 1;
                    }
                }
            }
            total_err += if m <= 1 {
                cf.dist_sq_f64(n_cols[0])
            } else if m == 2 {
                segment_proj_err(cf, n_cols[0], n_cols[1])
            } else {
                simplex_proj_err(cf, &n_cols[..m])
            };
        }
    }
    total_err
}

fn segment_proj_err(cf: Color4<f32>, c0: Color4<f32>, c1: Color4<f32>) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for c in 0..4 {
        let d = c1.d[c] as f64 - c0.d[c] as f64;
        num += (cf.d[c] as f64 - c0.d[c] as f64) * d;
        den += d * d;
    }
    let t = if den > 1e-12 {
        (num / den).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut err = 0.0;
    for c in 0..4 {
        let pred = c0.d[c] as f64 + t * (c1.d[c] as f64 - c0.d[c] as f64);
        let diff = cf.d[c] as f64 - pred;
        err += diff * diff;
    }
    err
}

fn simplex_proj_err(cf: Color4<f32>, cols: &[Color4<f32>]) -> f64 {
    let m = cols.len();
    let mut wgt = [0.0_f64; 10];
    wgt[0] = 1.0;
    let mut tmp = [0.0_f64; 10];
    let mut max_l = 0.0_f64;
    for col in cols {
        let s: f64 = (0..4).map(|c| (col.d[c] as f64).powi(2)).sum();
        max_l = max_l.max(s);
    }
    let step = 1.0 / (2.0 * (0.5_f64).max(max_l * m as f64));
    for _ in 0..30 {
        let mut resid = [0.0_f64; 4];
        for c in 0..4 {
            let pred: f64 = (0..m).map(|i| wgt[i] * cols[i].d[c] as f64).sum();
            resid[c] = pred - cf.d[c] as f64;
        }
        for i in 0..m {
            let g: f64 = (0..4).map(|c| resid[c] * cols[i].d[c] as f64).sum();
            tmp[i] = wgt[i] - step * 2.0 * g;
        }
        let mut sorted = tmp;
        sorted[..m].sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let mut cssv = 0.0;
        let mut theta = 0.0;
        for (i, &sv) in sorted[..m].iter().enumerate() {
            cssv += sv;
            let t = (cssv - 1.0) / (i + 1) as f64;
            if sv - t > 0.0 {
                theta = t;
            }
        }
        for i in 0..m {
            wgt[i] = (tmp[i] - theta).max(0.0);
        }
    }
    let mut err = 0.0;
    for c in 0..4 {
        let pred: f64 = (0..m).map(|i| wgt[i] * cols[i].d[c] as f64).sum();
        let diff = cf.d[c] as f64 - pred;
        err += diff * diff;
    }
    err
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_pp_captures_rare_accent_color() {
        let mut px = Vec::with_capacity(100);
        let bg = oklab::bgra_u8_to_oklaba_f32(Color4::new(240, 240, 240, 255));
        let bg2 = oklab::bgra_u8_to_oklaba_f32(Color4::new(235, 235, 235, 255));
        let accent = oklab::bgra_u8_to_oklaba_f32(Color4::new(0, 0, 255, 255)); // bright red rare pixel
        for i in 0..100 {
            if i == 50 {
                px.push(accent);
            } else if i % 2 == 0 {
                px.push(bg);
            } else {
                px.push(bg2);
            }
        }
        let centers = seed_centers_kmeans_pp(2, &px, &[], false);
        assert_eq!(centers.len(), 2);
        assert!(
            oklab::oklaba_dist_sq_f32(centers[1], accent) < 1e-6,
            "expected second seed to pick rare red accent"
        );
    }

    #[test]
    fn kmeans_pp_seeds_dominant_oklab_peak_first() {
        let outlier = oklab::bgra_u8_to_oklaba_f32(Color4::new(0, 0, 255, 255));
        let dominant = oklab::bgra_u8_to_oklaba_f32(Color4::new(30, 120, 40, 255));
        let mut px = vec![outlier];
        px.extend(std::iter::repeat_n(dominant, 99));
        let centers = seed_centers_kmeans_pp(2, &px, &[], false);
        assert_eq!(centers.len(), 2);
        assert!(
            oklab::oklaba_dist_sq_f32(centers[0], dominant) < 1e-6,
            "expected dominant Oklab bin to be chosen as first seed"
        );
        assert!(
            oklab::oklaba_dist_sq_f32(centers[1], outlier) < 1e-6,
            "expected outlier to be chosen as second seed"
        );
    }
}
