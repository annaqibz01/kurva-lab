//! Shadowing segment detection, AA split-and-merge, and final flattening.

use kurva_lab_core::{
    Array2, Color4, NEIGHBORS8_I, NEIGHBORS8_J, Palette, PixelSegment, PixelSegmentation,
};

use super::INV_255_F32;
use super::state::ExactSubPixelState;

/// Pre-trained decision tree matching `isProbablyShadowingSegment` from `segmenters.cpp`.
fn is_probably_shadowing_segment(f: &[f64; 42]) -> bool {
    if f[23] >= 0.004_024_29 {
        if f[23] >= 0.024_145_8 || f[5] >= 0.047_380_1 {
            return false;
        }
        if f[22] < 0.013_812_7 {
            return f[39] >= 0.010_238_2;
        }
        return true;
    }
    if f[18] >= 1.5 {
        if f[20] >= 0.5 {
            if f[19] < 0.5 {
                return f[1] < 0.011_289_4;
            }
            if f[41] < 0.449_972 {
                if f[21] < 0.118_876 {
                    return f[0] < 41.535;
                }
                return f[11] < 5.5;
            }
        }
        return false;
    }
    if f[14] >= 1.5 {
        if f[5] >= 0.049_116_3 {
            return f[22] >= 0.196_468;
        }
        return f[20] < 1.5;
    }
    false
}

impl ExactSubPixelState {
    fn gather_segment_neighbors(&self, n_seg: usize) -> (Vec<Vec<i32>>, Vec<[usize; 4]>) {
        let mut nbs: Vec<Vec<i32>> = vec![Vec::new(); n_seg];
        // [min_x, max_x, min_y, max_y]
        let mut bbox = vec![[self.w, 0, self.h, 0]; n_seg];
        for y in 0..self.h {
            for x in 0..self.w {
                let s = self.map[x + y * self.w];
                if s < 0 || s as usize >= n_seg {
                    continue;
                }
                let su = s as usize;
                bbox[su][0] = bbox[su][0].min(x);
                bbox[su][1] = bbox[su][1].max(x);
                bbox[su][2] = bbox[su][2].min(y);
                bbox[su][3] = bbox[su][3].max(y);
                for d in 0..8 {
                    let nx = x as i32 + NEIGHBORS8_I[d];
                    let ny = y as i32 + NEIGHBORS8_J[d];
                    if nx >= 0 && nx < self.w as i32 && ny >= 0 && ny < self.h as i32 {
                        let ns = self.map[nx as usize + ny as usize * self.w];
                        if ns != s && !nbs[su].contains(&ns) {
                            nbs[su].push(ns);
                        }
                    }
                }
            }
        }
        (nbs, bbox)
    }

    fn compute_shadow_features(&self, i: usize, nbs: &[i32], bbox: [usize; 4]) -> [f64; 42] {
        let n_seg = self.segs.len();
        let s = &self.segs[i];
        let mut f = [0.0_f64; 42];
        f[8] = s.num_pixels as f64;
        f[9] = s.interior_count as f64;
        f[11] = (nbs.len() as i32 - 1) as f64;
        let (mut emp, mut b5, mut b10, mut b15, mut bi5, mut bi10, mut bi15, mut lt, mut dk) =
            (0, 0, 0, 0, 0, 0, 0, 0, 0);
        let lum = 0.11 * s.mean_color_f[0] as f64
            + 0.59 * s.mean_color_f[1] as f64
            + 0.30 * s.mean_color_f[2] as f64;
        let mut min_d = f64::INFINITY;
        for &nb in nbs {
            if nb < 0 || nb as usize >= n_seg {
                continue;
            }
            let ns = &self.segs[nb as usize];
            if ns.interior_count == 0 {
                emp += 1;
            }
            if ns.num_pixels >= 5 {
                b5 += 1;
            }
            if ns.num_pixels >= 10 {
                b10 += 1;
            }
            if ns.num_pixels >= 15 {
                b15 += 1;
            }
            if ns.interior_count >= 5 {
                bi5 += 1;
            }
            if ns.interior_count >= 10 {
                bi10 += 1;
            }
            if ns.interior_count >= 15 {
                bi15 += 1;
            }
            let nl = 0.11 * ns.mean_color_f[0] as f64
                + 0.59 * ns.mean_color_f[1] as f64
                + 0.30 * ns.mean_color_f[2] as f64;
            if nl > lum {
                lt += 1;
            } else {
                dk += 1;
            }
            let d2: f64 = (0..4)
                .map(|c| {
                    let d = s.mean_color_f[c] as f64 - ns.mean_color_f[c] as f64;
                    d * d
                })
                .sum();
            min_d = min_d.min(d2);
        }
        f[12] = emp as f64;
        f[13] = b5 as f64;
        f[14] = b10 as f64;
        f[15] = b15 as f64;
        f[16] = bi5 as f64;
        f[17] = bi10 as f64;
        f[18] = bi15 as f64;
        f[19] = lt as f64;
        f[20] = dk as f64;
        f[21] = lum;
        f[23] = if s.boundary_pixels.is_empty() {
            0.0
        } else {
            s.interior_count as f64 / s.boundary_pixels.len() as f64
        };
        f[24] = if bbox[3] > bbox[2] {
            (bbox[1] - bbox[0]) as f64 / (bbox[3] - bbox[2]) as f64
        } else {
            0.0
        };
        // Preserve legacy tree's no-neighbor value at feature boundary until clean_v2 (Phase 2).
        f[39] = if min_d.is_finite() { min_d } else { 1e100_f64 };
        f
    }

    pub(super) fn flag_shadow_segments(&mut self) {
        let n_seg = (self.max_id + 1).max(0) as usize;
        let (nbs, bbox) = self.gather_segment_neighbors(n_seg);
        for i in 0..n_seg {
            let feat = self.compute_shadow_features(i, &nbs[i], bbox[i]);
            if is_probably_shadowing_segment(&feat) {
                self.segs[i].flags |= 1;
            }
        }
    }

    fn compute_aa_swap_in_dir(
        &self,
        img: &Array2<Color4<u8>>,
        x: i32,
        y: i32,
        px: [f32; 4],
        best_c: &mut f32,
        best_seg: &mut i32,
    ) -> bool {
        if x < 0 || x >= self.w as i32 || y < 0 || y >= self.h as i32 {
            return false;
        }
        let sid = self.map[x as usize + y as usize * self.w];
        if (self.segs[sid as usize].flags & 1) != 0 {
            return false;
        }
        let uc = *img.get(x as usize, y as usize);
        let nb = [
            uc.d[0] as f32 * INV_255_F32,
            uc.d[1] as f32 * INV_255_F32,
            uc.d[2] as f32 * INV_255_F32,
            uc.d[3] as f32 * INV_255_F32,
        ];
        let d = (nb[3] - px[3]) * (nb[3] - px[3])
            + (nb[0] - px[0]) * (nb[0] - px[0])
            + 0.0_f32
            + (nb[1] - px[1]) * (nb[1] - px[1])
            + (nb[2] - px[2]) * (nb[2] - px[2]);
        if d < *best_c {
            *best_c = d;
            *best_seg = sid;
            true
        } else {
            false
        }
    }

    pub(super) fn split_and_merge_flagged(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
        let n_seg = (self.max_id + 1).max(0) as usize;
        let mut f_idx = vec![-1i32; n_seg];
        let mut n_flag = 0usize;
        for (i, s) in self.segs.iter().enumerate() {
            if (s.flags & 1) != 0 {
                f_idx[i] = n_flag as i32;
                n_flag += 1;
            }
        }
        if n_flag == 0 {
            return;
        }
        self.rebuild_subpixel_segments(img, pal, true, true);
        let mut flag_px = vec![Vec::new(); n_flag];
        for (k, &sid) in self.map.iter().enumerate() {
            let fi = f_idx[sid as usize];
            if fi >= 0 {
                flag_px[fi as usize].push(k);
            }
        }
        for mut todo in flag_px {
            self.drain_flagged_region(img, &mut todo);
        }
        self.renumber(img);
        self.use_pal_indices = false;
        self.pixel_costs = vec![0.0; self.w * self.h];
        self.rebuild_subpixel_segments(img, pal, false, false);
        self.rebuild_subpixel_segments(img, pal, true, true);
    }

    fn drain_flagged_region(&mut self, img: &Array2<Color4<u8>>, todo: &mut Vec<usize>) {
        while !todo.is_empty() {
            let mut best_i = 0usize;
            let mut best_seg = -1i32;
            let mut best_c = f32::INFINITY;
            let mut found = false;
            for (i, &k) in todo.iter().enumerate() {
                let uc = img.data()[k];
                let px = [
                    uc.d[0] as f32 * INV_255_F32,
                    uc.d[1] as f32 * INV_255_F32,
                    uc.d[2] as f32 * INV_255_F32,
                    uc.d[3] as f32 * INV_255_F32,
                ];
                let (x, y) = ((k % self.w) as i32, (k / self.w) as i32);
                let mut c = f32::INFINITY;
                let mut seg_id = -1i32;
                let mut ok = self.compute_aa_swap_in_dir(img, x - 1, y, px, &mut c, &mut seg_id);
                ok = self.compute_aa_swap_in_dir(img, x + 1, y, px, &mut c, &mut seg_id) || ok;
                ok = self.compute_aa_swap_in_dir(img, x, y - 1, px, &mut c, &mut seg_id) || ok;
                ok = self.compute_aa_swap_in_dir(img, x, y + 1, px, &mut c, &mut seg_id) || ok;
                if ok && (!found || c < best_c) {
                    found = true;
                    best_i = i;
                    best_c = c;
                    best_seg = seg_id;
                }
            }
            if !found {
                break;
            }
            let k = todo.swap_remove(best_i);
            self.map[k] = best_seg;
        }
    }

    pub(super) fn flatten_to(&mut self, pseg: &mut PixelSegmentation, out_pal: &mut Palette) {
        if self.max_id >= 0 && self.segs[0].palette_idx < 0 {
            out_pal.clear();
            for s in &mut self.segs {
                let cf = Color4 { d: s.mean_color_f };
                s.palette_idx = out_pal.add_or_get_index(cf.to_u8()) as i32;
            }
        }
        let (w, h) = (self.w, self.h);
        let mut pmap: Vec<i32> = self
            .map
            .iter()
            .map(|&sid| self.segs[sid as usize].palette_idx)
            .collect();
        let mut comp_pal = Vec::new();
        let mut stack = Vec::with_capacity(1024);
        let mut new_id = 0i32;
        for k in 0..(w * h) {
            let old_id = pmap[k];
            if old_id >= 0 {
                let marker = !new_id;
                stack.clear();
                stack.push(k);
                pmap[k] = marker;
                while let Some(cur) = stack.pop() {
                    let (cx, cy) = (cur % w, cur / w);
                    if cx + 1 < w && pmap[cur + 1] == old_id {
                        pmap[cur + 1] = marker;
                        stack.push(cur + 1);
                    }
                    if cx > 0 && pmap[cur - 1] == old_id {
                        pmap[cur - 1] = marker;
                        stack.push(cur - 1);
                    }
                    if cy + 1 < h && pmap[cur + w] == old_id {
                        pmap[cur + w] = marker;
                        stack.push(cur + w);
                    }
                    if cy > 0 && pmap[cur - w] == old_id {
                        pmap[cur - w] = marker;
                        stack.push(cur - w);
                    }
                }
                comp_pal.push(old_id);
                new_id += 1;
            }
        }
        pseg.seg_map.set_size(w, h);
        pseg.segments = (0..new_id.max(0) as usize)
            .map(|i| PixelSegment {
                id: i,
                palette_idx: comp_pal[i],
                num_pixels: 0,
                mean_color: out_pal.colors[comp_pal[i] as usize],
                active: true,
                ..PixelSegment::default()
            })
            .collect();
        for (k, &m) in pmap.iter().enumerate() {
            let cid = !m;
            pseg.seg_map.map.data_mut()[k] = cid;
            pseg.segments[cid as usize].num_pixels += 1;
        }
        pseg.palette = out_pal.clone();
    }
}
