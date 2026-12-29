//! Pixel-level connected-component segmentation and exact Ward merging (`segmenters.cpp`).

mod init;
mod rag;
mod state;

#[cfg(test)]
mod tests;

use kurva_lab_core::{Array2, Color4, PixelSegmentation, oklab};

pub use init::{init_pixel_segmentation, init_pixel_segmentation_quadtree};
use rag::run_rag_merge;
use state::ExactSegState;

/// Empirical variance scale factor mapping sRGB `[0, 1]^4` thresholds onto Oklab `[L, a, b, alpha]`.
pub(super) const OKLAB_VAR_SCALE: f64 = 5.0;

pub(super) fn preconvert_image_colors(img: &Array2<Color4<u8>>) -> Vec<[f32; 4]> {
    let data = img.data();
    if data.len() >= 65_536 {
        use rayon::prelude::*;
        data.par_iter()
            .map(|&px| oklab::bgra_u8_to_oklaba_f32(px))
            .collect()
    } else {
        data.iter()
            .map(|&px| oklab::bgra_u8_to_oklaba_f32(px))
            .collect()
    }
}

/// Configuration parameters for `PixelSegmenter` loaded from `EP_*.txt`.
#[derive(Debug, Clone)]
pub struct PixelSegmenterParams {
    pub max_iterations: usize,
    pub lambda_pre: f64,
    pub lambda_initial: f64,
    pub lambda_final: f64,
    pub min_num_pixels: usize,
    pub num_iter_btwn_renum: usize,
    pub rise_fraction: f64,
    pub size_penalty_weight: f64,
    pub size_penalty_power: f64,
    pub use_over_seg_diag_extr: bool,
}

impl Default for PixelSegmenterParams {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            lambda_pre: 0.001,
            lambda_initial: 0.001,
            lambda_final: 0.05,
            min_num_pixels: 4,
            num_iter_btwn_renum: 10,
            rise_fraction: 0.5,
            size_penalty_weight: 0.0,
            size_penalty_power: 1.0,
            use_over_seg_diag_extr: true,
        }
    }
}

#[derive(Clone, Copy)]
struct PairConfig {
    cur_lam: f32,
    lam_fin: f32,
    min_px: usize,
    spw: f32,
    spp: f32,
}

fn consider_pair(
    st: &mut ExactSegState,
    colors: &[[f32; 4]],
    k_pair: (usize, usize),
    s_pair: (usize, usize),
    cfg: PairConfig,
) -> bool {
    let (k1, k2) = k_pair;
    let (s1, s2) = s_pair;
    let m = compute_merge_metric(
        st.cnt[s1], st.sum[s1], st.cnt[s2], st.sum[s2], cfg.spw, cfg.spp,
    );
    if m < cfg.cur_lam
        || (cfg.cur_lam == cfg.lam_fin && (st.cnt[s1] < cfg.min_px || st.cnt[s2] < cfg.min_px))
    {
        st.merge_segments(s1, s2);
        return true;
    }
    let inv2 = 1.0_f32 / st.cnt[s2] as f32;
    let inv1 = 1.0_f32 / st.cnt[s1] as f32;
    let p1 = colors[k1];
    let (mut d12, mut d11) = (0.0_f32, 0.0_f32);
    for c in 0..4 {
        let a = p1[c] - st.sum[s2][c] * inv2;
        let b = p1[c] - inv1 * st.sum[s1][c];
        d12 += a * a;
        d11 += b * b;
    }
    if d12 < d11 {
        st.swap_pixel(colors, k1, s1, s2);
        return true;
    }
    let p2 = colors[k2];
    let (mut d21, mut d22) = (0.0_f32, 0.0_f32);
    for c in 0..4 {
        let a = p2[c] - inv1 * st.sum[s1][c];
        let b = p2[c] - st.sum[s2][c] * inv2;
        d21 += a * a;
        d22 += b * b;
    }
    if d21 < d22 {
        st.swap_pixel(colors, k2, s2, s1);
        return true;
    }
    false
}

/// Runs Ward region merging and boundary pixel swapping in perceptual Oklab space.
pub fn run_over_segmentation(
    pseg: &mut PixelSegmentation,
    img: &Array2<Color4<u8>>,
    params: &PixelSegmenterParams,
    is_aa: bool,
) {
    if img.is_empty() || params.max_iterations == 0 {
        return;
    }
    let colors = preconvert_image_colors(img);
    let mut st = ExactSegState::from_segmentation(pseg);
    st.update_statistics(&colors);

    let lam_scale = 1.0 / OKLAB_VAR_SCALE as f32;
    let lam_init = params.lambda_initial as f32 * lam_scale;
    let lam_fin = params.lambda_final as f32 * lam_scale;
    let mut cur_lam = lam_init;
    let lam_mult = if lam_init > 0.0 && lam_fin > lam_init {
        ((lam_fin / lam_init) as f64).ln()
            / (params.max_iterations as f64 * params.rise_fraction.max(1e-6))
    } else {
        0.0
    }
    .exp() as f32;
    let spw = params.size_penalty_weight as f32 * lam_scale;
    let spp = params.size_penalty_power as f32;
    let step_mod = params.num_iter_btwn_renum.max(1);
    let loop_min = if params.use_over_seg_diag_extr && !is_aa {
        0
    } else {
        params.min_num_pixels
    };
    let (w, h) = (st.w, st.h);

    let mut row_active = vec![true; h];
    let mut next_active = vec![false; h];
    let mut row_has_boundary = vec![true; h];
    for iter in 0..params.max_iterations {
        let cfg = PairConfig {
            cur_lam,
            lam_fin,
            min_px: loop_min,
            spw,
            spp,
        };
        next_active.fill(false);
        let mut any_changed = false;
        for y in 0..h {
            let has_down = y + 1 < h;
            if !row_has_boundary[y] || (!row_active[y] && !(has_down && row_active[y + 1])) {
                continue;
            }
            let row = y * w;
            let mut changed = false;
            let mut saw_boundary = false;
            for x in 0..w {
                let k = row + x;
                let mut s1 = if st.redir_dirty {
                    st.id_of_compress(k) as usize
                } else {
                    st.map[k] as usize
                };
                if x + 1 < w {
                    let s2 = if st.redir_dirty {
                        st.id_of_compress(k + 1) as usize
                    } else {
                        st.map[k + 1] as usize
                    };
                    if s2 != s1 {
                        saw_boundary = true;
                        if consider_pair(&mut st, &colors, (k, k + 1), (s1, s2), cfg) {
                            s1 = st.id_of_compress(k) as usize;
                            changed = true;
                        }
                    }
                }
                if has_down {
                    let s2 = if st.redir_dirty {
                        st.id_of_compress(k + w) as usize
                    } else {
                        st.map[k + w] as usize
                    };
                    if s2 != s1 {
                        saw_boundary = true;
                        if consider_pair(&mut st, &colors, (k, k + w), (s1, s2), cfg) {
                            changed = true;
                        }
                    }
                }
            }
            row_has_boundary[y] = saw_boundary;
            if changed {
                any_changed = true;
                next_active[y] = true;
                if y > 0 {
                    next_active[y - 1] = true;
                    row_has_boundary[y - 1] = true;
                }
                if has_down {
                    next_active[y + 1] = true;
                    row_has_boundary[y + 1] = true;
                }
            }
        }
        if (iter + 1) % step_mod == 0 && (st.redir_dirty || st.did_swap) {
            if st.did_swap {
                st.update_statistics(&colors);
            } else {
                st.update_statistics_no_split(&colors);
            }
        }
        if !any_changed && cur_lam == lam_fin {
            break;
        }
        let prev_lam = cur_lam;
        let nxt = cur_lam * lam_mult;
        cur_lam = if nxt <= lam_fin { nxt } else { lam_fin };
        if cur_lam > prev_lam {
            row_active.fill(true);
        } else {
            std::mem::swap(&mut row_active, &mut next_active);
        }
    }

    if st.did_swap {
        st.update_statistics(&colors);
    } else if st.redir_dirty {
        st.update_statistics_no_split(&colors);
    }
    if st.max_id >= 0 && run_rag_merge(&mut st, lam_fin, params.min_num_pixels, spw, spp) > 0 {
        st.update_statistics_no_split(&colors);
    }
    st.write_back(pseg);
}

/// Relabels 4-connected regions sequentially and updates segment statistics in Oklab space.
pub fn relabel_connected_components(seg: &mut PixelSegmentation, img: &Array2<Color4<u8>>) {
    let colors = preconvert_image_colors(img);
    let mut st = ExactSegState::from_segmentation(seg);
    st.update_statistics(&colors);
    st.write_back(seg);
}

/// Exact float32 merge metric matching `ExactSegState::computeMergeMetric`.
#[inline]
pub fn compute_merge_metric(
    n1: usize,
    sum1: [f32; 4],
    n2: usize,
    sum2: [f32; 4],
    spw: f32,
    spp: f32,
) -> f32 {
    let fn1 = n1 as f32;
    let fn2 = n2 as f32;
    let fn12 = (n1 + n2) as f32;
    let e1 =
        (sum1[3] * sum1[3] + (sum1[2] * sum1[2] + (sum1[1] * sum1[1] + sum1[0] * sum1[0]))) / fn1;
    let e2 =
        (sum2[3] * sum2[3] + (sum2[2] * sum2[2] + (sum2[1] * sum2[1] + sum2[0] * sum2[0]))) / fn2;
    let t0 = sum1[0] + sum2[0];
    let t1 = sum1[1] + sum2[1];
    let t2 = sum1[2] + sum2[2];
    let t3 = sum1[3] + sum2[3];
    let e12 = (t3 * t3 + (t2 * t2 + (t1 * t1 + t0 * t0))) / fn12;
    let mut m = (e1 + e2) - e12;
    if spw > 0.0_f32 {
        let p1 = 1.0_f32 / (fn1 as f64).powf(spp as f64) as f32;
        let p2 = 1.0_f32 / (fn2 as f64).powf(spp as f64) as f32;
        let p12 = 1.0_f32 / (fn12 as f64).powf(spp as f64) as f32;
        m -= ((p1 + p2) - p12) * spw;
    }
    m
}
