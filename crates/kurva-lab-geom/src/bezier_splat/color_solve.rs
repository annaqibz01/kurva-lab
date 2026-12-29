//! Global alternating flat-color solve in linear-light RGB (alpha-safe).

use kurva_lab_core::{Array2, Color4, PixelMap, oklab};
use rayon::prelude::*;

use super::band::{BandSamples, SplatScratch};
use super::math::smoothstep_alpha;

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
        let p_lin = oklab::bgra_u8_to_linear_rgba_f32(src_data[y * w + x]);
        if p_lin[3] < 0.98 {
            continue;
        }
        let alpha = smoothstep_alpha(scratch.sd[i], scratch.w_ang[i], inv_tau) as f64;
        let oma = 1.0 - alpha;
        let weight = w_band * (band.wt[i] as f64);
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

    let (diag, rhs, alpha_sum, alpha_cnt) = (0..h)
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
        let cand_lin = [
            solved[r][0] as f32,
            solved[r][1] as f32,
            solved[r][2] as f32,
            1.0,
        ];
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

/// Solves a sparse damped-Jacobi global flat-color update in linear-light RGB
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
