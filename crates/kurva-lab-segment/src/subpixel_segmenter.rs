//! Exact `SubPixelSegmenter` matching `segmenters.cpp:610-1509`.
//!
//! Includes:
//! - 8- and 24-connected neighborhood rebuilds with median interior color
//! - Exact `computeInteriorCost` (including unclamped `v3` quirk)
//! - Exact `computePixelCost` (`WeightsFinder` + `self_weight_eps` penalties)
//! - Beach splitting (`splitAndMergeBeaches`) and diagonal extrusions
//! - Shadowing segment decision tree (`isProbablyShadowingSegment`)

use std::collections::HashSet;

use kurva_lab_core::{
    Array2, Color4, NEIGHBORS8_I, NEIGHBORS8_J, Palette, PixelSegment, PixelSegmentation,
};
use rayon::prelude::*;

use crate::weights_finder::WeightsFinder;

const INV_255_SP: f32 = 0.003_921_569_f32;

const NEIGHBORS24_I: [i32; 24] = [
    1, 0, -1, 0, -1, 1, -1, 1, -2, -2, -2, -2, -2, 2, 2, 2, 2, 2, -1, 0, 1, -1, 0, 1,
];
const NEIGHBORS24_J: [i32; 24] = [
    0, 1, 0, -1, 1, -1, -1, 1, -2, -1, 0, 1, 2, -2, -1, 0, 1, 2, -2, -2, -2, 2, 2, 2,
];

#[derive(Debug, Clone)]
pub struct SubPixelSegmenterParams {
    pub lambda_f: f64,
    pub beach_lambda_f: f64,
    pub color_cluster_margin: f64,
    pub use_connected_24_iter: bool,
    pub max_iter: usize,
    pub self_weight_eps: f64,
    pub self_weight_penalty_low: f64,
    pub self_weight_penalty_high: f64,
}

impl Default for SubPixelSegmenterParams {
    fn default() -> Self {
        Self {
            lambda_f: 0.1,
            beach_lambda_f: 1e-5,
            color_cluster_margin: 0.1,
            use_connected_24_iter: false,
            max_iter: 20,
            self_weight_eps: 0.1,
            self_weight_penalty_low: 0.01,
            self_weight_penalty_high: 1.0,
        }
    }
}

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

#[derive(Clone, Default)]
struct SubSeg {
    num_pixels: usize,
    sum_color: [f32; 4],
    palette_idx: i32,
    boundary_pixels: HashSet<usize>,
    interior_count: usize,
    int_sum: [f32; 4],
    int_sum_sq: [f32; 4],
    flags: u8,
    mean_color_f: [f32; 4],
    interior_ch: [Vec<u8>; 4],
}

impl SubSeg {
    fn clear_keep_flags(&mut self, keep_flags: bool) {
        self.num_pixels = 0;
        self.sum_color = [0.0; 4];
        self.palette_idx = -1;
        self.boundary_pixels.clear();
        self.interior_count = 0;
        self.int_sum = [0.0; 4];
        self.int_sum_sq = [0.0; 4];
        if !keep_flags {
            self.flags = 0;
        }
        self.mean_color_f = [0.0; 4];
        for ch in &mut self.interior_ch {
            ch.clear();
        }
    }

    fn add_pixel_f(&mut self, p: [f32; 4]) {
        self.num_pixels += 1;
        for c in 0..4 {
            self.sum_color[c] += p[c];
        }
    }

    fn add_interior_f(&mut self, p: [f32; 4]) {
        self.interior_count += 1;
        for c in 0..4 {
            self.int_sum[c] += p[c];
            self.int_sum_sq[c] += p[c] * p[c];
        }
    }

    fn compute_median_color_f(&mut self) {
        let mid = self.interior_ch[0].len() / 2;
        for c in 0..4 {
            let v = &mut self.interior_ch[c];
            if v.is_empty() {
                self.mean_color_f[c] = 0.0;
                continue;
            }
            let m = mid.min(v.len() - 1);
            v.select_nth_unstable(m);
            self.mean_color_f[c] = v[m] as f32 * INV_255_SP;
        }
    }
}

struct ExactSubPixelState {
    w: usize,
    h: usize,
    max_id: i32,
    map: Vec<i32>,
    redir: Vec<i32>,
    redir_dirty: bool,
    segs: Vec<SubSeg>,
    pixel_costs: Vec<f32>,
    use_pal_indices: bool,
    use_24: bool,
    self_weight_eps: f32,
    self_weight_pen_low: f32,
    self_weight_pen_high: f32,
    lambda_f: f32,
    beach_lambda_f: f32,
    use_connected_24_iter: bool,
    max_iter: usize,
}

impl ExactSubPixelState {
    #[inline]
    fn id_of(&self, mut s: i32) -> i32 {
        if s < 0 || s > self.max_id {
            return s;
        }
        let mut p = self.redir[s as usize];
        while p != s {
            s = p;
            p = self.redir[s as usize];
        }
        s
    }

    #[inline]
    fn find_root_compress(&mut self, s: i32) -> i32 {
        if s < 0 || s > self.max_id {
            return s;
        }
        let mut r = s;
        while self.redir[r as usize] != r {
            r = self.redir[r as usize];
        }
        let mut cur = s;
        while self.redir[cur as usize] != r {
            let next = self.redir[cur as usize];
            self.redir[cur as usize] = r;
            cur = next;
        }
        r
    }

    #[inline]
    fn id_of_xy(&self, x: i32, y: i32) -> i32 {
        if x < 0 || x >= self.w as i32 || y < 0 || y >= self.h as i32 {
            -1
        } else {
            self.id_of(self.map[x as usize + y as usize * self.w])
        }
    }

    fn redirect(&mut self, target: i32, src: i32) {
        let rt = self.find_root_compress(target);
        let rs = self.find_root_compress(src);
        if rt == rs {
            return;
        }
        self.redir[rs as usize] = rt;
        self.redir_dirty = true;
    }

    fn flush_redirects(&mut self) {
        if !self.redir_dirty {
            return;
        }
        for i in 0..self.redir.len() {
            let _ = self.find_root_compress(i as i32);
        }
        for v in &mut self.map {
            if *v >= 0 && (*v as usize) < self.redir.len() {
                *v = self.redir[*v as usize];
            }
        }
        for (i, r) in self.redir.iter_mut().enumerate() {
            *r = i as i32;
        }
        self.redir_dirty = false;
    }

    fn is_interior(&self, seg_id: i32, k: usize, u24: bool) -> bool {
        let x = (k % self.w) as i32;
        let y = (k / self.w) as i32;
        if self.id_of_xy(x, y) != seg_id {
            return false;
        }
        let (n_dirs, di, dj): (usize, &[i32], &[i32]) = if u24 {
            (24, &NEIGHBORS24_I, &NEIGHBORS24_J)
        } else {
            (8, &NEIGHBORS8_I, &NEIGHBORS8_J)
        };
        for d in 0..n_dirs {
            let nx = x + di[d];
            let ny = y + dj[d];
            if nx < 0 || nx >= self.w as i32 || ny < 0 || ny >= self.h as i32 {
                continue;
            }
            if self.id_of_xy(nx, ny) != seg_id {
                return false;
            }
        }
        true
    }

    fn renumber(&mut self, img: &Array2<Color4<u8>>) {
        self.flush_redirects();
        let w = self.w;
        let h = self.h;
        let n = w * h;
        let mut stack = Vec::with_capacity(1024);
        let mut new_id = 0i32;
        for k in 0..n {
            let old_id = self.map[k];
            if old_id >= 0 {
                let marker = !new_id;
                stack.clear();
                stack.push(k);
                self.map[k] = marker;
                while let Some(cur) = stack.pop() {
                    let cx = cur % w;
                    let cy = cur / w;
                    if cx + 1 < w && self.map[cur + 1] == old_id {
                        self.map[cur + 1] = marker;
                        stack.push(cur + 1);
                    }
                    if cx > 0 && self.map[cur - 1] == old_id {
                        self.map[cur - 1] = marker;
                        stack.push(cur - 1);
                    }
                    if cy + 1 < h && self.map[cur + w] == old_id {
                        self.map[cur + w] = marker;
                        stack.push(cur + w);
                    }
                    if cy > 0 && self.map[cur - w] == old_id {
                        self.map[cur - w] = marker;
                        stack.push(cur - w);
                    }
                }
                new_id += 1;
            }
        }
        for v in &mut self.map {
            *v = !*v;
        }
        self.max_id = new_id - 1;
        let sz = new_id.max(0) as usize;
        self.redir = (0..sz as i32).collect();
        self.redir_dirty = false;
        self.segs.resize(sz, SubSeg::default());
        for s in &mut self.segs {
            s.clear_keep_flags(false);
        }
        for (k, &sid) in self.map.iter().enumerate() {
            let uc = img.data()[k];
            let pf = [
                uc.d[0] as f32 * INV_255_SP,
                uc.d[1] as f32 * INV_255_SP,
                uc.d[2] as f32 * INV_255_SP,
                uc.d[3] as f32 * INV_255_SP,
            ];
            self.segs[sid as usize].add_pixel_f(pf);
        }
    }

    fn pal_or_id_with_replace(&self, x: i32, y: i32, replace_with: i32, src: i32) -> i32 {
        if x < 0 || x >= self.w as i32 || y < 0 || y >= self.h as i32 {
            return -1;
        }
        let mut sid = self.id_of(self.map[x as usize + y as usize * self.w]);
        if sid == src && replace_with >= 0 {
            sid = replace_with;
        }
        if self.use_pal_indices
            && sid >= 0
            && sid <= self.max_id
            && self.segs[sid as usize].palette_idx >= 0
        {
            return self.segs[sid as usize].palette_idx;
        }
        sid
    }

    fn wf_color_f(&self, id: i32, pal: &Palette) -> Color4<f32> {
        if self.use_pal_indices && id >= 0 && (id as usize) < pal.len() {
            return pal.colors[id as usize];
        }
        if id >= 0 && id <= self.max_id {
            Color4 {
                d: self.segs[id as usize].mean_color_f,
            }
        } else {
            Color4::new(0.0, 0.0, 0.0, 0.0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_pixel_cost(
        &self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        x: i32,
        y: i32,
        replace_with: i32,
        src: i32,
        out_first_id: Option<&mut i32>,
    ) -> f32 {
        let mut ids = [0i32; 9];
        let mut n = 0usize;
        let c0 = self.pal_or_id_with_replace(x, y, replace_with, src);
        if c0 >= 0 {
            ids[n] = c0;
            n += 1;
        }
        let (n_dirs, di, dj): (usize, &[i32], &[i32]) = if self.use_24 {
            (24, &NEIGHBORS24_I, &NEIGHBORS24_J)
        } else {
            (8, &NEIGHBORS8_I, &NEIGHBORS8_J)
        };
        for d in 0..n_dirs {
            if n >= 9 {
                break;
            }
            let nid = self.pal_or_id_with_replace(x + di[d], y + dj[d], replace_with, src);
            if nid >= 0 && !ids[..n].contains(&nid) {
                ids[n] = nid;
                n += 1;
            }
        }
        if let Some(first) = out_first_id {
            *first = if n > 0 { ids[0] } else { -1 };
        }

        let uc = *img.get(x as usize, y as usize);
        let px = [
            uc.d[0] as f32 * INV_255_SP,
            uc.d[1] as f32 * INV_255_SP,
            uc.d[2] as f32 * INV_255_SP,
            uc.d[3] as f32 * INV_255_SP,
        ];
        let tgt = Color4 { d: px };
        let mut out_f = [0.0_f32; 4];
        let self_w: f64;

        if n < 2 {
            self_w = 1.0;
            if n == 1 {
                out_f = self.wf_color_f(ids[0], pal).d;
            }
        } else {
            let mut wf = WeightsFinder::default();
            for &id in &ids[..n] {
                wf.add_segment(id, self.wf_color_f(id, pal));
            }
            wf.solve(tgt, 0.01);
            self_w = wf.weights[0];
            if n == 2 {
                let t = wf.weights[1] as f32;
                let c_a = self.wf_color_f(ids[0], pal).d;
                let c_b = self.wf_color_f(ids[1], pal).d;
                for k in 0..4 {
                    out_f[k] = t * (c_b[k] - c_a[k]) + c_a[k];
                }
            } else {
                for (k, dst) in out_f.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (i, &id) in ids[..n].iter().enumerate() {
                        acc += wf.weights[i] * self.wf_color_f(id, pal).d[k] as f64;
                    }
                    *dst = acc as f32;
                }
            }
        }
        let mut cost = if 1.0 - self_w > 0.0 {
            self.self_weight_pen_low as f64 * (1.0 - self_w)
        } else {
            0.0
        };
        let e_diff = self.self_weight_eps as f64 - self_w;
        if e_diff > 0.0 {
            cost += e_diff * self.self_weight_pen_high as f64;
        }
        cost += ((px[2] - out_f[2]) * (px[2] - out_f[2])
            + (px[1] - out_f[1]) * (px[1] - out_f[1])
            + (px[0] - out_f[0]) * (px[0] - out_f[0])
            + 0.0_f32
            + (px[3] - out_f[3]) * (px[3] - out_f[3])) as f64;
        cost as f32
    }

    fn compute_interior_cost(&self, s_id: usize, replace_with: i32, pal: &Palette) -> f64 {
        let s = &self.segs[s_id];
        if s.interior_count < 1 {
            return 0.0;
        }
        let rep = if replace_with < 0 {
            s_id
        } else {
            replace_with as usize
        };
        let pf = if self.use_pal_indices
            && self.segs[rep].palette_idx >= 0
            && (self.segs[rep].palette_idx as usize) < pal.len()
        {
            pal.colors[self.segs[rep].palette_idx as usize].d
        } else {
            self.segs[rep].mean_color_f
        };
        let n = s.interior_count as f64;
        let m0 = s.int_sum[0] as f64 / n;
        let m1 = s.int_sum[1] as f64 / n;
        let m2 = s.int_sum[2] as f64 / n;
        let m3 = s.int_sum[3] as f64 / n;
        let v0 = (s.int_sum_sq[0] as f64 - m0 * m0 * n).max(0.0);
        let v1 = (s.int_sum_sq[1] as f64 - m1 * m1 * n).max(0.0);
        let v2 = (s.int_sum_sq[2] as f64 - m2 * m2 * n).max(0.0);
        // Binary quirk: v3 is NOT clamped to 0.0!
        let v3 = s.int_sum_sq[3] as f64 - m3 * m3 * n;
        (pf[3] as f64 - m3) * (pf[3] as f64 - m3) * n
            + v3
            + (pf[1] as f64 - m1) * (pf[1] as f64 - m1) * n
            + v1
            + (pf[0] as f64 - m0) * (pf[0] as f64 - m0) * n
            + v0
            + 0.0
            + (pf[2] as f64 - m2) * (pf[2] as f64 - m2) * n
            + v2
    }

    fn compute_boundary_cost(
        &mut self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        use_stored: bool,
        write_stored: bool,
        s_id: usize,
        replace_with: i32,
    ) -> f64 {
        let mut total = 0.0_f64;
        if use_stored {
            for &k in &self.segs[s_id].boundary_pixels {
                total += self.pixel_costs[k] as f64;
            }
            return total;
        }
        // Take the set temporarily to avoid cloning a Vec on every merge metric probe.
        let bnd = std::mem::take(&mut self.segs[s_id].boundary_pixels);
        for &k in &bnd {
            let c = self.compute_pixel_cost(
                img,
                pal,
                (k % self.w) as i32,
                (k / self.w) as i32,
                replace_with,
                s_id as i32,
                None,
            );
            if write_stored {
                self.pixel_costs[k] = c;
            }
            total += c as f64;
        }
        self.segs[s_id].boundary_pixels = bnd;
        total
    }

    fn update_all_pixel_costs(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
        let n_px = self.w * self.h;
        if n_px >= 65_536 {
            let updates: Vec<(usize, f32)> = {
                let this: &Self = self;
                this.segs
                    .par_iter()
                    .enumerate()
                    .flat_map_iter(|(i, seg)| {
                        seg.boundary_pixels.iter().copied().filter_map(move |k| {
                            if this.id_of(this.map[k]) == i as i32 {
                                let c = this.compute_pixel_cost(
                                    img,
                                    pal,
                                    (k % this.w) as i32,
                                    (k / this.w) as i32,
                                    -1,
                                    -1,
                                    None,
                                );
                                Some((k, c))
                            } else {
                                None
                            }
                        })
                    })
                    .collect()
            };
            for (k, c) in updates {
                self.pixel_costs[k] = c;
            }
        } else {
            for i in 0..self.segs.len() {
                let bnd = std::mem::take(&mut self.segs[i].boundary_pixels);
                for &k in &bnd {
                    if self.id_of(self.map[k]) == i as i32 {
                        self.pixel_costs[k] = self.compute_pixel_cost(
                            img,
                            pal,
                            (k % self.w) as i32,
                            (k / self.w) as i32,
                            -1,
                            -1,
                            None,
                        );
                    }
                }
                self.segs[i].boundary_pixels = bnd;
            }
        }
    }

    fn rebuild_subpixel_segments(
        &mut self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        u24: bool,
        keep_flags: bool,
    ) {
        if !keep_flags {
            self.renumber(img);
        }
        self.use_24 = u24;
        let use_pal = self.use_pal_indices && (self.max_id >= 0 && self.segs[0].palette_idx >= 0);
        self.flush_redirects();
        for s in &mut self.segs {
            s.clear_keep_flags(keep_flags);
        }

        let (n_dirs, di, dj): (usize, &[i32], &[i32]) = if u24 {
            (24, &NEIGHBORS24_I, &NEIGHBORS24_J)
        } else {
            (8, &NEIGHBORS8_I, &NEIGHBORS8_J)
        };
        let w = self.w;
        let h = self.h;
        for y in 0..h {
            for x in 0..w {
                let k = x + y * w;
                let sid = self.map[k];
                let mut is_bnd = false;
                for d in 0..n_dirs {
                    let nx = x as i32 + di[d];
                    let ny = y as i32 + dj[d];
                    if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    let nk = nx as usize + ny as usize * w;
                    if self.map[nk] != sid {
                        self.segs[sid as usize].boundary_pixels.insert(nk);
                        is_bnd = true;
                    }
                }
                let uc = *img.get(x, y);
                let pf = [
                    uc.d[0] as f32 * INV_255_SP,
                    uc.d[1] as f32 * INV_255_SP,
                    uc.d[2] as f32 * INV_255_SP,
                    uc.d[3] as f32 * INV_255_SP,
                ];
                let s = &mut self.segs[sid as usize];
                s.add_pixel_f(pf);
                if !is_bnd {
                    s.add_interior_f(pf);
                    if !use_pal {
                        for c in 0..4 {
                            s.interior_ch[c].push(uc.d[c]);
                        }
                    }
                } else {
                    s.boundary_pixels.insert(k);
                }
            }
        }
        if !use_pal {
            for s in &mut self.segs {
                if s.interior_count < 3 {
                    let np = s.num_pixels as f32;
                    for c in 0..4 {
                        s.mean_color_f[c] = s.sum_color[c] / np;
                    }
                } else {
                    s.compute_median_color_f();
                }
                for ch in &mut s.interior_ch {
                    ch.clear();
                }
            }
        }
        self.update_all_pixel_costs(img, pal);
    }

    fn merge_segments(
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
        let src_bnd = std::mem::take(&mut self.segs[src].boundary_pixels);
        for k in src_bnd {
            let inserted = self.segs[target].boundary_pixels.insert(k);
            if !inserted && self.is_interior(target as i32, k, self.use_24) {
                let uc = img.data()[k];
                let pf = [
                    uc.d[0] as f32 * INV_255_SP,
                    uc.d[1] as f32 * INV_255_SP,
                    uc.d[2] as f32 * INV_255_SP,
                    uc.d[3] as f32 * INV_255_SP,
                ];
                self.segs[target].add_interior_f(pf);
                self.segs[target].boundary_pixels.remove(&k);
            }
        }
    }

    fn compute_merge_metric(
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

    fn merge_loop(
        &mut self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        max_target_px: usize,
        max_src_px: usize,
    ) -> usize {
        let mut tested: HashSet<u64> = HashSet::new();
        let mut bnd: Vec<usize> = Vec::new();
        let mut merges = 0usize;
        let n_seg = self.segs.len();
        for s in 0..n_seg {
            let src_sz = if self.use_24 {
                self.segs[s].interior_count
            } else {
                self.segs[s].num_pixels
            };
            if src_sz <= max_src_px && self.redir[s] == s as i32 {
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
                    if !tested.insert(key) {
                        continue;
                    }
                    if self.segs[nb].num_pixels > max_target_px {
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
        }
        merges
    }

    fn split_and_merge_beaches(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
        for s in 0..self.segs.len() {
            if self.redir[s] != s as i32 || self.segs[s].interior_count != 0 {
                continue;
            }
            let mut lst = Vec::new();
            let mut skip = false;
            for &k in &self.segs[s].boundary_pixels {
                if self.id_of(self.map[k]) == s as i32 {
                    lst.push(k);
                } else if self.segs[s].interior_count == 0 {
                    skip = true;
                    break;
                }
            }
            if skip {
                continue;
            }
            if !lst.is_empty() {
                let mut hits = 0usize;
                for &k in &lst {
                    let x = (k % self.w) as i32;
                    let y = (k / self.w) as i32;
                    if self.id_of_xy(x, y - 1) == s as i32 || self.id_of_xy(x, y + 1) == s as i32 {
                        hits += 1;
                    }
                    if self.id_of_xy(x - 1, y) == s as i32 || self.id_of_xy(x + 1, y) == s as i32 {
                        hits += 1;
                    }
                }
                if hits as f64 / lst.len() as f64 > 1.2 {
                    continue;
                }
            }
            while !lst.is_empty() {
                let mut changed = 0usize;
                let mut i = 0usize;
                while i < lst.len() {
                    let k = lst[i];
                    let old_c = self.pixel_costs[k];
                    let mut first_id = s as i32;
                    let new_c = self.compute_pixel_cost(
                        img,
                        pal,
                        (k % self.w) as i32,
                        (k / self.w) as i32,
                        -1,
                        s as i32,
                        Some(&mut first_id),
                    );
                    if new_c - old_c < self.beach_lambda_f {
                        self.map[k] = first_id;
                        lst.remove(i);
                        changed += 1;
                        if i < lst.len() {
                            self.pixel_costs[lst[i]] = new_c;
                        }
                    } else {
                        i += 1;
                    }
                }
                if changed == 0 {
                    break;
                }
            }
        }
    }

    fn compute_color_dist(
        &self,
        img: &Array2<Color4<u8>>,
        x1: usize,
        y1: usize,
        x2: usize,
        y2: usize,
    ) -> f32 {
        let a = *img.get(x1, y1);
        let b = *img.get(x2, y2);
        let d0 = (b.d[0] as f32 - a.d[0] as f32) / 255.0_f32;
        let d1 = (b.d[1] as f32 - a.d[1] as f32) / 255.0_f32;
        let d2 = (b.d[2] as f32 - a.d[2] as f32) / 255.0_f32;
        let d3 = (b.d[3] as f32 - a.d[3] as f32) / 255.0_f32;
        d2 * d2 + d0 * d0 + 0.0_f32 + d1 * d1 + d3 * d3
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_diag_curvature(
        &self,
        img: &Array2<Color4<u8>>,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
    ) -> f32 {
        let (wi, hi) = (self.w as i32, self.h as i32);
        if x0 < 0 || x0 >= wi || y0 < 0 || y0 >= hi || x2 < 0 || x2 >= wi || y2 < 0 || y2 >= hi {
            return 0.0;
        }
        let p0 = *img.get(x0 as usize, y0 as usize);
        let p1 = *img.get(x1 as usize, y1 as usize);
        let p2 = *img.get(x2 as usize, y2 as usize);
        let f = |c: usize| {
            ((p0.d[c] as f32 - (p1.d[c] as f32 + p1.d[c] as f32)) + p2.d[c] as f32) * INV_255_SP
        };
        let (f0, f1, f2, f3) = (f(0), f(1), f(2), f(3));
        f2 * f2 + f0 * f0 + 0.0_f32 + f1 * f1 + f3 * f3
    }

    fn would_change_topology(&self, x: i32, y: i32, dx: i32, dy: i32) -> bool {
        let a = self.id_of_xy(x, y);
        let b = self.id_of_xy(x, y + dy);
        let c = self.id_of_xy(x + dx, y);
        let d = self.id_of_xy(x + dx, y + dy);
        a == b && a == c && a != d
    }

    fn perform_diagonal_extrusions(&mut self, img: &Array2<Color4<u8>>) {
        self.flush_redirects();
        for y in 0..(self.h.saturating_sub(1)) {
            for x in 0..(self.w.saturating_sub(1)) {
                let (xi, yi) = (x as i32, y as i32);
                let i4 = self.id_of_xy(xi, yi);
                let i5 = self.id_of_xy(xi + 1, yi);
                let i6 = self.id_of_xy(xi, yi + 1);
                let i7 = self.id_of_xy(xi + 1, yi + 1);
                if i4 == i6 || i4 == i5 || i6 == i7 || i5 == i7 {
                    continue;
                }
                let use_diag2 = if i4 == i7 && i5 == i6 {
                    let mut c1 = 0.0_f32;
                    let mut c2 = 0.0_f32;
                    for dy in -1..=0_i32 {
                        for dx in -1..=0_i32 {
                            c1 += self.compute_diag_curvature(
                                img,
                                xi + dx,
                                yi + dy,
                                xi + dx + 1,
                                yi + dy + 1,
                                xi + dx + 2,
                                yi + dy + 2,
                            );
                            c2 += self.compute_diag_curvature(
                                img,
                                xi + dx,
                                yi + dy + 2,
                                xi + dx + 1,
                                yi + dy + 1,
                                xi + dx + 2,
                                yi + dy,
                            );
                        }
                    }
                    if c1 > c2 + 0.0 {
                        true
                    } else if c2 > c1 + 0.0 {
                        false
                    } else {
                        continue;
                    }
                } else if i4 == i7 {
                    false
                } else if i5 == i6 {
                    true
                } else {
                    continue;
                };
                let (tgt, xa, ya, dxa, dya, xb, yb, dxb, dyb, ox1, oy1, ox2, oy2) = if use_diag2 {
                    (i6, xi, yi, -1, -1, xi + 1, yi + 1, 1, 1, 0, 1, 1, 0)
                } else {
                    (i4, xi + 1, yi, 1, -1, xi, yi + 1, -1, 1, 0, 0, 1, 1)
                };
                let ta = self.would_change_topology(xa, ya, dxa, dya);
                let tb = self.would_change_topology(xb, yb, dxb, dyb);
                if !ta && !tb {
                    let da = self.compute_color_dist(
                        img,
                        (xi + ox1) as usize,
                        (yi + oy1) as usize,
                        xa as usize,
                        ya as usize,
                    ) + self.compute_color_dist(
                        img,
                        (xi + ox2) as usize,
                        (yi + oy2) as usize,
                        xa as usize,
                        ya as usize,
                    );
                    let db = self.compute_color_dist(
                        img,
                        (xi + ox1) as usize,
                        (yi + oy1) as usize,
                        xb as usize,
                        yb as usize,
                    ) + self.compute_color_dist(
                        img,
                        (xi + ox2) as usize,
                        (yi + oy2) as usize,
                        xb as usize,
                        yb as usize,
                    );
                    if da < db {
                        self.map[xa as usize + ya as usize * self.w] = tgt;
                    } else {
                        self.map[xb as usize + yb as usize * self.w] = tgt;
                    }
                } else if ta && !tb {
                    self.map[xb as usize + yb as usize * self.w] = tgt;
                } else if tb && !ta {
                    self.map[xa as usize + ya as usize * self.w] = tgt;
                }
            }
        }
    }

    fn execute_core(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
        self.use_24 = false;
        self.use_pal_indices = false;
        self.pixel_costs = vec![0.0; self.w * self.h];
        for s in &mut self.segs {
            s.palette_idx = -1;
        }
        self.rebuild_subpixel_segments(img, pal, false, false);

        let inf = usize::MAX;
        let mut it = 0usize;
        loop {
            let nx = it + 1;
            let m = self.merge_loop(img, pal, nx, nx);
            if m == 0 || self.max_iter <= it {
                break;
            }
            it = nx;
        }
        self.rebuild_subpixel_segments(img, pal, self.use_24, false);
        it = 0;
        loop {
            let m = self.merge_loop(img, pal, inf, it + 1);
            if m == 0 || self.max_iter <= it {
                break;
            }
            it += 1;
        }
        it = 0;
        loop {
            let m = self.merge_loop(img, pal, inf, inf);
            if m == 0 || self.max_iter <= it {
                break;
            }
            it += 1;
        }
        if self.use_connected_24_iter {
            self.use_24 = true;
            self.rebuild_subpixel_segments(img, pal, true, false);
            it = 0;
            loop {
                if self.merge_loop(img, pal, inf, self.max_iter) == 0 || self.max_iter <= it {
                    break;
                }
                it += 1;
            }
            self.use_24 = false;
            self.rebuild_subpixel_segments(img, pal, false, false);
        }
        self.split_and_merge_beaches(img, pal);
        self.perform_diagonal_extrusions(img);
        self.rebuild_subpixel_segments(img, pal, self.use_24, false);
        it = 0;
        loop {
            let m = self.merge_loop(img, pal, inf, 4);
            if m == 0 || self.max_iter <= it {
                break;
            }
            it += 1;
        }
        self.rebuild_subpixel_segments(img, pal, self.use_24, false);
    }

    fn snap_colors_to_palette(&mut self, pal: &Palette, min_interior_px: usize) {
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

    fn flag_shadow_segments(&mut self) {
        let n_seg = (self.max_id + 1).max(0) as usize;
        let mut feats = vec![[0.0_f64; 42]; n_seg];
        let mut nbs: Vec<Vec<i32>> = vec![Vec::new(); n_seg];
        let mut min_x = vec![self.w; n_seg];
        let mut max_x = vec![0usize; n_seg];
        let mut min_y = vec![self.h; n_seg];
        let mut max_y = vec![0usize; n_seg];
        for y in 0..self.h {
            for x in 0..self.w {
                let s = self.map[x + y * self.w];
                if s < 0 || s as usize >= n_seg {
                    continue;
                }
                let su = s as usize;
                min_x[su] = min_x[su].min(x);
                max_x[su] = max_x[su].max(x);
                min_y[su] = min_y[su].min(y);
                max_y[su] = max_y[su].max(y);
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
        for i in 0..n_seg {
            let s = &self.segs[i];
            let f = &mut feats[i];
            f[8] = s.num_pixels as f64;
            f[9] = s.interior_count as f64;
            f[11] = (nbs[i].len() as i32 - 1) as f64;
            let (mut emp, mut b5, mut b10, mut b15, mut bi5, mut bi10, mut bi15, mut lt, mut dk) =
                (0, 0, 0, 0, 0, 0, 0, 0, 0);
            let lum = 0.11 * s.mean_color_f[0] as f64
                + 0.59 * s.mean_color_f[1] as f64
                + 0.30 * s.mean_color_f[2] as f64;
            let mut min_d = 1e100_f64;
            for &nb in &nbs[i] {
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
            f[24] = if max_y[i] > min_y[i] {
                (max_x[i] - min_x[i]) as f64 / (max_y[i] - min_y[i]) as f64
            } else {
                0.0
            };
            f[39] = min_d;
        }
        for (i, feat) in feats.iter().enumerate() {
            if is_probably_shadowing_segment(feat) {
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
            uc.d[0] as f32 * INV_255_SP,
            uc.d[1] as f32 * INV_255_SP,
            uc.d[2] as f32 * INV_255_SP,
            uc.d[3] as f32 * INV_255_SP,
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

    fn split_and_merge_flagged(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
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
            while !todo.is_empty() {
                let mut best_i = 0usize;
                let mut best_seg = -1i32;
                let mut best_c = 1e10_f32;
                let mut found = false;
                for (i, &k) in todo.iter().enumerate() {
                    let uc = img.data()[k];
                    let px = [
                        uc.d[0] as f32 * INV_255_SP,
                        uc.d[1] as f32 * INV_255_SP,
                        uc.d[2] as f32 * INV_255_SP,
                        uc.d[3] as f32 * INV_255_SP,
                    ];
                    let (x, y) = ((k % self.w) as i32, (k / self.w) as i32);
                    let mut c = 1e10_f32;
                    let mut seg_id = -1i32;
                    let mut ok =
                        self.compute_aa_swap_in_dir(img, x - 1, y, px, &mut c, &mut seg_id);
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
        self.renumber(img);
        self.use_pal_indices = false;
        self.pixel_costs = vec![0.0; self.w * self.h];
        self.rebuild_subpixel_segments(img, pal, false, false);
        self.rebuild_subpixel_segments(img, pal, true, true);
    }

    fn flatten_to(&mut self, pseg: &mut PixelSegmentation, out_pal: &mut Palette) {
        if self.max_id >= 0 && self.segs[0].palette_idx < 0 {
            out_pal.clear();
            for s in &mut self.segs {
                let cf = Color4 { d: s.mean_color_f };
                s.palette_idx = out_pal.add_or_get_index(cf.to_u8()) as i32;
            }
        }
        let w = self.w;
        let h = self.h;
        let n = w * h;
        let mut pmap: Vec<i32> = self
            .map
            .iter()
            .map(|&sid| self.segs[sid as usize].palette_idx)
            .collect();
        let mut comp_pal = Vec::new();
        let mut stack = Vec::with_capacity(1024);
        let mut new_id = 0i32;
        for k in 0..n {
            let old_id = pmap[k];
            if old_id >= 0 {
                let marker = !new_id;
                stack.clear();
                stack.push(k);
                pmap[k] = marker;
                while let Some(cur) = stack.pop() {
                    let cx = cur % w;
                    let cy = cur / w;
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

/// Runs the exact `SubPixelSegmenter::execute()` pipeline matching `segmenters.cpp:1439-1509`.
pub fn run_subpixel_segmentation(
    pseg: &mut PixelSegmentation,
    img: &Array2<Color4<u8>>,
    pal: &mut Palette,
    params: &SubPixelSegmenterParams,
    use_fixed_palette: bool,
    seg_flag_0c: bool,
) {
    let w = pseg.seg_map.width();
    let h = pseg.seg_map.height();
    let map = pseg.seg_map.map.data().to_vec();
    let max_id = map.iter().copied().max().unwrap_or(-1);
    let sz = (max_id + 1).max(0) as usize;

    let mut st = ExactSubPixelState {
        w,
        h,
        max_id,
        map,
        redir: (0..sz as i32).collect(),
        redir_dirty: false,
        segs: vec![SubSeg::default(); sz],
        pixel_costs: Vec::new(),
        use_pal_indices: false,
        use_24: false,
        self_weight_eps: params.self_weight_eps as f32,
        self_weight_pen_low: params.self_weight_penalty_low as f32,
        self_weight_pen_high: params.self_weight_penalty_high as f32,
        lambda_f: params.lambda_f as f32,
        beach_lambda_f: params.beach_lambda_f as f32,
        use_connected_24_iter: params.use_connected_24_iter,
        max_iter: params.max_iter,
    };

    st.execute_core(img, pal);
    if use_fixed_palette {
        if seg_flag_0c {
            st.snap_colors_to_palette(pal, 0);
            st.flatten_to(pseg, pal);
            st.w = pseg.seg_map.width();
            st.h = pseg.seg_map.height();
            st.max_id = pseg.segments.len() as i32 - 1;
            st.map = pseg.seg_map.map.data().to_vec();
            let n = (st.max_id + 1).max(0) as usize;
            st.redir = (0..n as i32).collect();
            st.redir_dirty = false;
            st.segs = pseg
                .segments
                .iter()
                .map(|ps| SubSeg {
                    palette_idx: ps.palette_idx,
                    mean_color_f: ps.mean_color.d,
                    ..SubSeg::default()
                })
                .collect();
            st.rebuild_subpixel_segments(img, pal, false, true);
            st.flag_shadow_segments();
            st.split_and_merge_flagged(img, pal);
        }
        st.snap_colors_to_palette(pal, 0);
    } else if seg_flag_0c {
        st.flag_shadow_segments();
        st.split_and_merge_flagged(img, pal);
    }
    st.flatten_to(pseg, pal);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_find_redirect_chains_correctly() {
        let mut st = ExactSubPixelState {
            w: 4,
            h: 1,
            max_id: 3,
            map: vec![0, 1, 2, 3],
            redir: vec![0, 1, 2, 3],
            redir_dirty: false,
            segs: vec![SubSeg::default(); 4],
            pixel_costs: Vec::new(),
            use_pal_indices: false,
            use_24: false,
            self_weight_eps: 0.1,
            self_weight_pen_low: 0.01,
            self_weight_pen_high: 1.0,
            lambda_f: 0.1,
            beach_lambda_f: 1e-5,
            use_connected_24_iter: false,
            max_iter: 20,
        };

        st.redirect(1, 2); // 2 -> 1
        st.redirect(0, 1); // 1 -> 0 (so 2 -> 1 -> 0)
        st.redirect(2, 3); // 3 -> root(2) = 0

        assert_eq!(st.id_of(0), 0);
        assert_eq!(st.id_of(1), 0);
        assert_eq!(st.id_of(2), 0);
        assert_eq!(st.id_of(3), 0);

        st.flush_redirects();
        assert_eq!(st.map, vec![0, 0, 0, 0]);
        assert_eq!(st.redir, vec![0, 1, 2, 3]);
        assert!(!st.redir_dirty);
    }
}
