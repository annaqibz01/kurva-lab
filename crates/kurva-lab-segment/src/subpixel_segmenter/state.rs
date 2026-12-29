//! Core state, union-find redirect table, and 8/24-connected neighborhood rebuilds.

use kurva_lab_core::{Array2, Color4, NEIGHBORS8_I, NEIGHBORS8_J, Palette};

use super::{INV_255_F32, NEIGHBORS24_I, NEIGHBORS24_J};

#[derive(Clone, Default)]
pub(super) struct SubSeg {
    pub num_pixels: usize,
    pub sum_color: [f32; 4],
    pub palette_idx: i32,
    /// Kept sorted and deduplicated for deterministic floating-point summation
    /// and cache-friendly slice iteration.
    pub boundary_pixels: Vec<usize>,
    pub interior_count: usize,
    pub int_sum: [f32; 4],
    pub int_sum_sq: [f32; 4],
    pub flags: u8,
    pub mean_color_f: [f32; 4],
    pub interior_hist: Option<Box<[[u32; 256]; 4]>>,
}

impl SubSeg {
    pub(super) fn clear_keep_flags(&mut self, keep_flags: bool) {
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
        if let Some(hist) = &mut self.interior_hist {
            for ch in hist.iter_mut() {
                ch.fill(0);
            }
        }
    }

    pub(super) fn add_pixel_f(&mut self, p: [f32; 4]) {
        self.num_pixels += 1;
        for c in 0..4 {
            self.sum_color[c] += p[c];
        }
    }

    pub(super) fn add_interior_f(&mut self, p: [f32; 4]) {
        self.interior_count += 1;
        for c in 0..4 {
            self.int_sum[c] += p[c];
            self.int_sum_sq[c] += p[c] * p[c];
        }
    }

    #[inline]
    pub(super) fn add_interior_sample_u8(&mut self, px: [u8; 4]) {
        let hist = self
            .interior_hist
            .get_or_insert_with(|| Box::new([[0u32; 256]; 4]));
        hist[0][px[0] as usize] += 1;
        hist[1][px[1] as usize] += 1;
        hist[2][px[2] as usize] += 1;
        hist[3][px[3] as usize] += 1;
    }

    pub(super) fn compute_median_color_f(&mut self) {
        let Some(hist) = &self.interior_hist else {
            self.mean_color_f = [0.0; 4];
            return;
        };
        let mid = self.interior_count / 2;
        for c in 0..4 {
            let mut acc = 0usize;
            let mut med = 0u8;
            for (bin, &cnt) in hist[c].iter().enumerate() {
                acc += cnt as usize;
                if acc > mid {
                    med = bin as u8;
                    break;
                }
            }
            self.mean_color_f[c] = med as f32 * INV_255_F32;
        }
    }
}

pub(super) struct ExactSubPixelState {
    pub w: usize,
    pub h: usize,
    pub max_id: i32,
    pub map: Vec<i32>,
    pub redir: Vec<i32>,
    pub redir_dirty: bool,
    pub segs: Vec<SubSeg>,
    pub pixel_costs: Vec<f32>,
    pub use_pal_indices: bool,
    pub use_24: bool,
    pub self_weight_eps: f32,
    pub self_weight_pen_low: f32,
    pub self_weight_pen_high: f32,
    pub lambda_f: f32,
    pub beach_lambda_f: f32,
    pub use_connected_24_iter: bool,
    pub max_iter: usize,
}

impl ExactSubPixelState {
    #[inline]
    pub(super) fn id_of(&self, mut s: i32) -> i32 {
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
    pub(super) fn find_root_compress(&mut self, s: i32) -> i32 {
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
    pub(super) fn id_of_xy(&self, x: i32, y: i32) -> i32 {
        if x < 0 || x >= self.w as i32 || y < 0 || y >= self.h as i32 {
            -1
        } else {
            self.id_of(self.map[x as usize + y as usize * self.w])
        }
    }

    pub(super) fn redirect(&mut self, target: i32, src: i32) {
        let rt = self.find_root_compress(target);
        let rs = self.find_root_compress(src);
        if rt == rs {
            return;
        }
        self.redir[rs as usize] = rt;
        self.redir_dirty = true;
    }

    pub(super) fn flush_redirects(&mut self) {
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

    pub(super) fn is_interior(&self, seg_id: i32, k: usize, u24: bool) -> bool {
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

    pub(super) fn renumber(&mut self, img: &Array2<Color4<u8>>) {
        self.flush_redirects();
        let (w, h) = (self.w, self.h);
        let mut stack: Vec<(usize, usize, usize)> = Vec::with_capacity(1024);
        let mut new_id = 0i32;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let k = row + x;
                let old_id = self.map[k];
                if old_id >= 0 {
                    let marker = !new_id;
                    stack.clear();
                    stack.push((x, y, k));
                    self.map[k] = marker;
                    while let Some((cx, cy, cur)) = stack.pop() {
                        if cx + 1 < w && self.map[cur + 1] == old_id {
                            self.map[cur + 1] = marker;
                            stack.push((cx + 1, cy, cur + 1));
                        }
                        if cx > 0 && self.map[cur - 1] == old_id {
                            self.map[cur - 1] = marker;
                            stack.push((cx - 1, cy, cur - 1));
                        }
                        if cy + 1 < h && self.map[cur + w] == old_id {
                            self.map[cur + w] = marker;
                            stack.push((cx, cy + 1, cur + w));
                        }
                        if cy > 0 && self.map[cur - w] == old_id {
                            self.map[cur - w] = marker;
                            stack.push((cx, cy - 1, cur - w));
                        }
                    }
                    new_id += 1;
                }
            }
        }
        self.max_id = new_id - 1;
        let sz = new_id.max(0) as usize;
        self.redir.clear();
        self.redir.extend(0..sz as i32);
        self.redir_dirty = false;
        self.segs.resize(sz, SubSeg::default());
        for s in &mut self.segs {
            s.clear_keep_flags(false);
        }
        let img_data = img.data();
        for (k, slot) in self.map.iter_mut().enumerate() {
            let sid = !*slot;
            *slot = sid;
            let uc = img_data[k];
            let pf = [
                uc.d[0] as f32 * INV_255_F32,
                uc.d[1] as f32 * INV_255_F32,
                uc.d[2] as f32 * INV_255_F32,
                uc.d[3] as f32 * INV_255_F32,
            ];
            self.segs[sid as usize].add_pixel_f(pf);
        }
    }

    pub(super) fn rebuild_subpixel_segments(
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
        let (w, h) = (self.w, self.h);
        let pad = if u24 { 2usize } else { 1usize };
        let mut offsets = [0isize; 24];
        for d in 0..n_dirs {
            offsets[d] = dj[d] as isize * w as isize + di[d] as isize;
        }
        let img_data = img.data();

        for y in 0..h {
            let y_interior = y >= pad && y + pad < h;
            let row = y * w;
            for x in 0..w {
                let k = row + x;
                let sid = self.map[k];
                let s = &mut self.segs[sid as usize];
                let is_bnd = if y_interior && x >= pad && x + pad < w {
                    let mut bnd = false;
                    let ki = k as isize;
                    for &off in &offsets[..n_dirs] {
                        let nk = (ki + off) as usize;
                        if self.map[nk] != sid {
                            s.boundary_pixels.push(nk);
                            bnd = true;
                        }
                    }
                    bnd
                } else {
                    let mut bnd = false;
                    for d in 0..n_dirs {
                        let nx = x as i32 + di[d];
                        let ny = y as i32 + dj[d];
                        if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                            continue;
                        }
                        let nk = nx as usize + ny as usize * w;
                        if self.map[nk] != sid {
                            s.boundary_pixels.push(nk);
                            bnd = true;
                        }
                    }
                    bnd
                };
                let uc = img_data[k];
                let pf = [
                    uc.d[0] as f32 * INV_255_F32,
                    uc.d[1] as f32 * INV_255_F32,
                    uc.d[2] as f32 * INV_255_F32,
                    uc.d[3] as f32 * INV_255_F32,
                ];
                s.add_pixel_f(pf);
                if !is_bnd {
                    s.add_interior_f(pf);
                    if !use_pal {
                        s.add_interior_sample_u8(uc.d);
                    }
                } else {
                    s.boundary_pixels.push(k);
                }
            }
        }
        for s in &mut self.segs {
            s.boundary_pixels.sort_unstable();
            s.boundary_pixels.dedup();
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
            }
        }
        self.update_all_pixel_costs(img, pal);
    }
}
