//! Segment merge loops, core execution schedule, and palette snapping.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use kurva_lab_core::{Array2, Color4, Palette};

use super::INV_255_SP;
use super::state::ExactSubPixelState;

impl ExactSubPixelState {
    pub(super) fn merge_segments(
        &mut self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        target: usize,
        src: usize,
    ) {
        self.redirect(target as i32, src as i32);
        let src_num = self.segs[src].num_pixels;
        let src_int = self.segs[src].interior_count;
        let src_sum = self.segs[src].sum_color;
        let src_isum = self.segs[src].int_sum;
        let src_isum_sq = self.segs[src].int_sum_sq;
        self.segs[target].num_pixels += src_num;
        self.segs[target].interior_count += src_int;
        for c in 0..4 {
            self.segs[target].sum_color[c] += src_sum[c];
            self.segs[src].sum_color[c] = 0.0;
            self.segs[target].int_sum[c] += src_isum[c];
            self.segs[target].int_sum_sq[c] += src_isum_sq[c];
            self.segs[src].int_sum[c] = 0.0;
            self.segs[src].int_sum_sq[c] = 0.0;
        }
        self.segs[src].num_pixels = 0;
        self.segs[src].interior_count = 0;
        let _ = self.compute_boundary_cost(img, pal, false, true, src, target as i32);
        let tgt_bnd = std::mem::take(&mut self.segs[target].boundary_pixels);
        let src_bnd = std::mem::take(&mut self.segs[src].boundary_pixels);
        let mut merged = Vec::with_capacity(tgt_bnd.len() + src_bnd.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < tgt_bnd.len() && j < src_bnd.len() {
            match tgt_bnd[i].cmp(&src_bnd[j]) {
                Ordering::Less => {
                    merged.push(tgt_bnd[i]);
                    i += 1;
                }
                Ordering::Greater => {
                    merged.push(src_bnd[j]);
                    j += 1;
                }
                Ordering::Equal => {
                    let k = tgt_bnd[i];
                    if self.is_interior(target as i32, k, self.use_24) {
                        let uc = img.data()[k];
                        let pf = [
                            uc.d[0] as f32 * INV_255_SP,
                            uc.d[1] as f32 * INV_255_SP,
                            uc.d[2] as f32 * INV_255_SP,
                            uc.d[3] as f32 * INV_255_SP,
                        ];
                        self.segs[target].add_interior_f(pf);
                    } else {
                        merged.push(k);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        merged.extend_from_slice(&tgt_bnd[i..]);
        merged.extend_from_slice(&src_bnd[j..]);
        self.segs[target].boundary_pixels = merged;
    }

    pub(super) fn compute_merge_metric(
        &mut self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        target: usize,
        src: usize,
    ) -> f64 {
        let base = self.compute_interior_cost(src, -1, pal)
            + self.compute_boundary_cost(img, pal, true, false, src, -1);
        let mut d = self.compute_interior_cost(src, target as i32, pal) - base;
        if d <= self.lambda_f as f64 {
            d += self.compute_boundary_cost(img, pal, false, false, src, target as i32);
        }
        d
    }

    pub(super) fn merge_loop(
        &mut self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        max_target_px: usize,
        max_src_px: usize,
    ) -> usize {
        let mut tested: BTreeSet<u64> = BTreeSet::new();
        let mut bnd: Vec<usize> = Vec::new();
        let mut merges = 0usize;
        let n_seg = self.segs.len();
        for s in 0..n_seg {
            let src_sz = if self.use_24 {
                self.segs[s].interior_count
            } else {
                self.segs[s].num_pixels
            };
            if src_sz > max_src_px || self.redir[s] != s as i32 {
                continue;
            }
            let mut best_nb: Option<usize> = None;
            let mut best_cost = self.lambda_f as f64;
            bnd.clear();
            bnd.extend(self.segs[s].boundary_pixels.iter().copied());
            for &k in &bnd {
                let nb = self.id_of(self.map[k]) as usize;
                if nb == s {
                    continue;
                }
                let key = (nb as u64) | ((s as u64) << 32);
                if !tested.insert(key) || self.segs[nb].num_pixels > max_target_px {
                    continue;
                }
                let c = self.compute_merge_metric(img, pal, nb, s);
                if c < best_cost {
                    best_cost = c;
                    best_nb = Some(nb);
                }
            }
            if let Some(nb) = best_nb {
                self.merge_segments(img, pal, nb, s);
                merges += 1;
            }
        }
        merges
    }

    pub(super) fn execute_core(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
        self.use_24 = false;
        self.use_pal_indices = false;
        self.pixel_costs = vec![0.0; self.w * self.h];
        for s in &mut self.segs {
            s.palette_idx = -1;
        }
        self.rebuild_subpixel_segments(img, pal, false, false);

        let inf = usize::MAX;
        let mut it = 0usize;
        while self.merge_loop(img, pal, it + 1, it + 1) != 0 && self.max_iter > it {
            it += 1;
        }
        self.rebuild_subpixel_segments(img, pal, self.use_24, false);
        it = 0;
        while self.merge_loop(img, pal, inf, it + 1) != 0 && self.max_iter > it {
            it += 1;
        }
        it = 0;
        while self.merge_loop(img, pal, inf, inf) != 0 && self.max_iter > it {
            it += 1;
        }
        if self.use_connected_24_iter {
            self.use_24 = true;
            self.rebuild_subpixel_segments(img, pal, true, false);
            it = 0;
            while self.merge_loop(img, pal, inf, self.max_iter) != 0 && self.max_iter > it {
                it += 1;
            }
            self.use_24 = false;
            self.rebuild_subpixel_segments(img, pal, false, false);
        }
        self.split_and_merge_beaches(img, pal);
        self.perform_diagonal_extrusions(img);
        self.rebuild_subpixel_segments(img, pal, self.use_24, false);
        it = 0;
        while self.merge_loop(img, pal, inf, 4) != 0 && self.max_iter > it {
            it += 1;
        }
        self.rebuild_subpixel_segments(img, pal, self.use_24, false);
    }

    pub(super) fn snap_colors_to_palette(&mut self, pal: &Palette, min_interior_px: usize) {
        if pal.is_empty() {
            return;
        }
        for y in 0..self.h {
            for x in 0..self.w {
                let sid = self.id_of(self.map[x + y * self.w]) as usize;
                let s = &mut self.segs[sid];
                if s.palette_idx < 0 && s.interior_count >= min_interior_px {
                    let mut best_p = 0usize;
                    let c0 = pal.colors[0].d;
                    let d0 = s.mean_color_f[0] - c0[0];
                    let d1 = s.mean_color_f[1] - c0[1];
                    let d2 = s.mean_color_f[2] - c0[2];
                    let d3 = s.mean_color_f[3] - c0[3];
                    let mut best_d = d0 * d0 + 0.0_f32 + d1 * d1 + d2 * d2 + d3 * d3;
                    for (p, cp_col) in pal.colors.iter().enumerate().skip(1) {
                        let cp = cp_col.d;
                        let e0 = s.mean_color_f[0] - cp[0];
                        let e1 = s.mean_color_f[1] - cp[1];
                        let e2 = s.mean_color_f[2] - cp[2];
                        let e3 = s.mean_color_f[3] - cp[3];
                        let ed = e3 * e3 + e2 * e2 + e1 * e1 + e0 * e0 + 0.0_f32;
                        if ed < best_d {
                            best_d = ed;
                            best_p = p;
                        }
                    }
                    s.palette_idx = best_p as i32;
                    s.mean_color_f = pal.colors[best_p].d;
                }
            }
        }
    }
}
