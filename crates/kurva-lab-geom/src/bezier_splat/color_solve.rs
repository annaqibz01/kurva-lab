//! Global alternating flat-color solve in perceptual Oklab (alpha-safe).

use kurva_lab_core::{Array2, Color4, PixelMap, oklab};
use rayon::prelude::*;

use super::band::{BandSamples, SplatScratch};
use super::math::smoothstep_alpha;

/// Maximum per-region Oklab ΔE drift from the initial anchor color.
const MAX_COLOR_DRIFT_DE: f32 = 0.06;

pub(super) struct EdgeColorTerm {
    pub lf: usize,
    pub rf: usize,
    pub a_ll: f64,
    pub a_rr: f64,
    pub a_lr: f64,
    pub b_l: [f64; 3],
    pub b_r: [f64; 3],
}

impl EdgeColorTerm {
    pub(super) fn new(lf: usize, rf: usize) -> Self {
        Self {
            lf,
            rf,
            a_ll: 0.0,
            a_rr: 0.0,
            a_lr: 0.0,
            b_l: [0.0; 3],
            b_r: [0.0; 3],
        }
    }
}

pub(super) fn accumulate_edge_color_term(
    term: &mut EdgeColorTerm,
    src_img: &Array2<Color4<u8>>,
    band: &BandSamples,
    scratch: &SplatScratch,
    d_ok_sq: f32,
    inv_tau: f32,
) {
    let w = src_img.width();
    let src_data = src_img.data();
    let w_band = 0.5_f64 / (d_ok_sq.max(1e-5) as f64);
    for i in 0..band.px.len() {
        let x = (band.px[i] - 0.5) as usize;
        let y = (band.py[i] - 0.5) as usize;
        let p_ok = oklab::bgra_u8_to_oklaba_f32(src_data[y * w + x]);
        if p_ok[3] < 0.98 {
            continue;
        }
        let alpha = smoothstep_alpha(scratch.sd[i], scratch.w_ang[i], inv_tau) as f64;
        let oma = 1.0 - alpha;
        let weight = w_band * (band.wt[i] as f64);
        term.a_ll += oma * oma * weight;
        term.a_rr += alpha * alpha * weight;
        term.a_lr += alpha * oma * weight;
        for c in 0..3 {
            let v = p_ok[c] as f64 * weight;
            term.b_l[c] += oma * v;
            term.b_r[c] += alpha * v;
        }
    }
}

struct InteriorColorStats {
    diag: Vec<f64>,
    rhs: Vec<[f64; 3]>,
    alpha_sum: Vec<f64>,
    alpha_cnt: Vec<u32>,
}

fn accum_interior_stats(
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    n_reg: usize,
) -> InteriorColorStats {
    let w = src_img.width();
    let h = src_img.height();
    let src_data = src_img.data();
    let seg_data = seg_map.map.data();

    const ROW_CHUNK: usize = 64;
    let n_chunks = h.div_ceil(ROW_CHUNK);
    let partials: Vec<InteriorColorStats> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let y0 = ci * ROW_CHUNK;
            let y1 = (y0 + ROW_CHUNK).min(h);
            let mut d = vec![0.0_f64; n_reg];
            let mut b = vec![[0.0_f64; 3]; n_reg];
            let mut asum = vec![0.0_f64; n_reg];
            let mut acnt = vec![0u32; n_reg];
            for y in y0..y1 {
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
                    let ok = oklab::bgra_u8_to_oklaba_f32(p);
                    d[su] += 1.0;
                    b[su][0] += ok[0] as f64;
                    b[su][1] += ok[1] as f64;
                    b[su][2] += ok[2] as f64;
                }
            }
            InteriorColorStats {
                diag: d,
                rhs: b,
                alpha_sum: asum,
                alpha_cnt: acnt,
            }
        })
        .collect();

    let mut diag = vec![0.0_f64; n_reg];
    let mut rhs = vec![[0.0_f64; 3]; n_reg];
    let mut alpha_sum = vec![0.0_f64; n_reg];
    let mut alpha_cnt = vec![0u32; n_reg];
    for p in partials {
        for r in 0..n_reg {
            diag[r] += p.diag[r];
            rhs[r][0] += p.rhs[r][0];
            rhs[r][1] += p.rhs[r][1];
            rhs[r][2] += p.rhs[r][2];
            alpha_sum[r] += p.alpha_sum[r];
            alpha_cnt[r] += p.alpha_cnt[r];
        }
    }
    InteriorColorStats {
        diag,
        rhs,
        alpha_sum,
        alpha_cnt,
    }
}

fn run_damped_jacobi(
    region_colors: &[Color4<u8>],
    diag: &[f64],
    rhs: &[[f64; 3]],
    off_diag: &[Vec<(usize, f64)>],
) -> Vec<[f64; 3]> {
    let n_reg = region_colors.len();
    let mut cur: Vec<[f64; 3]> = region_colors
        .iter()
        .map(|&c| {
            let ok = oklab::bgra_u8_to_oklaba_f32(c);
            [ok[0] as f64, ok[1] as f64, ok[2] as f64]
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
                // Oklab L is in [0, 1]; chroma channels a and b are signed.
                let (lo, hi) = if c == 0 { (0.0, 1.0) } else { (-0.5, 0.5) };
                let target = (sum[c] * inv_d).clamp(lo, hi);
                next[r][c] = (1.0 - omega) * cur[r][c] + omega * target;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

fn apply_clamped_colors(
    region_colors: &mut [Color4<u8>],
    orig_oklab: &[[f32; 4]],
    solved: &[[f64; 3]],
    stats: &InteriorColorStats,
) -> f32 {
    let mut max_de = 0.0_f32;
    for r in 0..region_colors.len() {
        let orig_col = region_colors[r];
        if orig_col.d[3] < 250 || stats.diag[r] < 2.0 || stats.alpha_cnt[r] == 0 {
            continue;
        }
        let mean_a = stats.alpha_sum[r] / stats.alpha_cnt[r] as f64;
        if (mean_a - orig_col.d[3] as f64 / 255.0).abs() > 0.08 {
            continue;
        }
        let cand_ok = [
            solved[r][0] as f32,
            solved[r][1] as f32,
            solved[r][2] as f32,
            1.0,
        ];
        let de = oklab::oklaba_dist_sq_f32(cand_ok, orig_oklab[r]).sqrt();
        // Bound drift in Oklab toward the anchor so small noisy regions stay faithful.
        let final_ok = if de > MAX_COLOR_DRIFT_DE {
            let t = MAX_COLOR_DRIFT_DE / de;
            let o = orig_oklab[r];
            [
                o[0] + t * (cand_ok[0] - o[0]),
                o[1] + t * (cand_ok[1] - o[1]),
                o[2] + t * (cand_ok[2] - o[2]),
                1.0,
            ]
        } else {
            cand_ok
        };
        let new_u8 = oklab::oklaba_f32_to_bgra_f32(final_ok).to_u8();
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

/// Solves a sparse damped-Jacobi global flat-color update in perceptual Oklab
/// (alpha-safe) from interior pixels plus edge narrow-band coverage cross-terms.
/// Returns the maximum Oklab ΔE shift across all updated regions.
pub(super) fn solve_global_region_colors(
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    region_colors: &mut [Color4<u8>],
    orig_oklab: &[[f32; 4]],
    color_terms: &[EdgeColorTerm],
) -> f32 {
    let n_reg = region_colors.len();
    if n_reg == 0 || seg_map.width() != src_img.width() || seg_map.height() != src_img.height() {
        return 0.0;
    }
    let mut stats = accum_interior_stats(src_img, seg_map, n_reg);
    let mut off_diag: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_reg];
    for ct in color_terms {
        if ct.lf >= n_reg || ct.rf >= n_reg || (ct.a_ll == 0.0 && ct.a_rr == 0.0) {
            continue;
        }
        stats.diag[ct.lf] += ct.a_ll;
        stats.diag[ct.rf] += ct.a_rr;
        for c in 0..3 {
            stats.rhs[ct.lf][c] += ct.b_l[c];
            stats.rhs[ct.rf][c] += ct.b_r[c];
        }
        if ct.a_lr > 0.0 {
            off_diag[ct.lf].push((ct.rf, ct.a_lr));
            off_diag[ct.rf].push((ct.lf, ct.a_lr));
        }
    }
    let solved = run_damped_jacobi(region_colors, &stats.diag, &stats.rhs, &off_diag);
    apply_clamped_colors(region_colors, orig_oklab, &solved, &stats)
}
