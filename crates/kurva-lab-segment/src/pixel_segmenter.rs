//! Pixel-level connected-component segmentation and exact Ward merging (`segmenters.cpp`).

use kurva_lab_core::{
    Array2, Color4, Palette, PixelSegment, PixelSegmentation,
};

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

/// Initializes `PixelSegmentation` from the closest palette index for each pixel.
pub fn init_pixel_segmentation(img: &Array2<Color4<u8>>, pal: &Palette) -> PixelSegmentation {
    let w = img.width();
    let h = img.height();
    let mut seg = PixelSegmentation::default();
    seg.seg_map.set_size(w, h);
    seg.palette = pal.clone();

    if pal.is_empty() || w == 0 || h == 0 {
        return seg;
    }

    for k in 0..(w * h) {
        let (idx, _) = pal.find_closest_color_index(img.data()[k].to_f32());
        seg.seg_map.map.data_mut()[k] = idx as i32;
    }
    relabel_connected_components(&mut seg, img);
    seg
}

/// Exact `QuadTree::preSegmentBlock` initializer matching `vm_controller.cpp:380-447`.
pub fn init_pixel_segmentation_quadtree(
    img: &Array2<Color4<u8>>,
    pal: &Palette,
    lambda_pre: f64,
) -> PixelSegmentation {
    let w = img.width();
    let h = img.height();
    let mut seg = PixelSegmentation::default();
    seg.seg_map.set_size(w, h);
    seg.seg_map.fill(-1);
    seg.palette = pal.clone();
    if w == 0 || h == 0 {
        return seg;
    }

    let var_thresh = (lambda_pre as f32) as f64;
    let mut next_id = (w * h) as i32;

    fn set_id(map: &mut [i32], w: usize, h: usize, x0: i32, y0: i32, sz: i32, next_id: &mut i32) {
        for y in y0..(y0 + sz) {
            for x in x0..(x0 + sz) {
                if x >= 0 && x < w as i32 && y >= 0 && y < h as i32 {
                    map[x as usize + y as usize * w] = *next_id;
                }
            }
        }
        *next_id += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_var(
        img: &Array2<Color4<u8>>,
        map: &mut [i32],
        next_id: &mut i32,
        var_thresh: f64,
        x0: i32,
        y0: i32,
        sz: i32,
        is_root: bool,
    ) -> ([f64; 4], [f64; 4], usize, f64) {
        let w = img.width() as i32;
        let h = img.height() as i32;
        if x0 < 0 || x0 >= w || y0 < 0 || y0 >= h {
            return ([0.0; 4], [0.0; 4], 0, 0.0);
        }
        if sz == 1 {
            let p = *img.get(x0 as usize, y0 as usize);
            let mut s = [0.0_f64; 4];
            let mut s2 = [0.0_f64; 4];
            for c in 0..4 {
                let v = p.d[c] as f64 * 0.003_921_568_627_450_98;
                s[c] = v;
                s2[c] = v * v;
            }
            return (s, s2, 1, 0.0);
        }
        let half = sz / 2;
        let cx = [x0, x0 + half, x0, x0 + half];
        let cy = [y0, y0, y0 + half, y0 + half];
        let mut s = [0.0_f64; 4];
        let mut s2 = [0.0_f64; 4];
        let mut cnt = 0usize;
        let mut child_var = [0.0_f64; 4];
        for q in 0..4 {
            let (cs, cs2, cc, cv) =
                compute_var(img, map, next_id, var_thresh, cx[q], cy[q], half, false);
            for c in 0..4 {
                s[c] += cs[c];
                s2[c] += cs2[c];
            }
            cnt += cc;
            child_var[q] = cv;
        }
        let var = if cnt == 0 {
            0.0
        } else {
            let fc = cnt as f64;
            ((s2[0] + s2[1] + s2[2] + s2[3])
                - (s[3] * s[3] + s[1] * s[1] + s[0] * s[0] + s[2] * s[2]) / fc)
                / fc
        };
        if var <= var_thresh {
            if is_root {
                set_id(map, w as usize, h as usize, x0, y0, sz, next_id);
            }
        } else {
            for q in 0..4 {
                if child_var[q] <= var_thresh {
                    set_id(map, w as usize, h as usize, cx[q], cy[q], half, next_id);
                }
            }
        }
        (s, s2, cnt, var)
    }

    let map = seg.seg_map.map.data_mut();
    let mut by = 0usize;
    while by < h {
        let mut bx = 0usize;
        while bx < w {
            let _ = compute_var(
                img,
                map,
                &mut next_id,
                var_thresh,
                bx as i32,
                by as i32,
                16,
                true,
            );
            bx += 16;
        }
        by += 16;
    }
    // Assign any remaining `-1` pixels to unique ids (`initializeFromPixelMap`).
    for (k, v) in map.iter_mut().enumerate() {
        if *v < 0 {
            *v = k as i32;
        }
    }
    relabel_connected_components(&mut seg, img);
    seg
}

/// Exact `PixelSegmenter::overSegmentation` state matching `segmenters.cpp:89-253`.
struct ExactSegState {
    w: usize,
    h: usize,
    max_id: i32,
    map: Vec<i32>,
    redir: Vec<i32>,
    cnt: Vec<usize>,
    sum: Vec<[f32; 4]>,
    redir_dirty: bool,
}

impl ExactSegState {
    fn from_segmentation(pseg: &PixelSegmentation) -> Self {
        let w = pseg.seg_map.width();
        let h = pseg.seg_map.height();
        let map = pseg.seg_map.map.data().to_vec();
        let max_id = map.iter().copied().max().unwrap_or(-1);
        let sz = (max_id + 1).max(0) as usize;
        Self {
            w,
            h,
            max_id,
            map,
            redir: (0..sz as i32).collect(),
            cnt: vec![0; sz],
            sum: vec![[0.0; 4]; sz],
            redir_dirty: false,
        }
    }

    #[inline]
    fn id_of_compress(&mut self, k: usize) -> i32 {
        let mut id = self.map[k];
        if self.redir_dirty && id >= 0 {
            let mut root = id;
            while self.redir[root as usize] != root {
                let p = self.redir[root as usize];
                self.redir[root as usize] = self.redir[p as usize];
                root = p;
            }
            if root != id {
                self.map[k] = root;
                id = root;
            }
        }
        id
    }

    fn flush_redirects(&mut self) {
        if !self.redir_dirty {
            return;
        }
        for v in &mut self.map {
            let mut id = *v;
            while id >= 0 && self.redir[id as usize] != id {
                let p = self.redir[id as usize];
                self.redir[id as usize] = self.redir[p as usize];
                id = p;
            }
            *v = id;
        }
        self.redir_dirty = false;
    }

    fn update_statistics(&mut self, img: &Array2<Color4<u8>>) {
        self.flush_redirects();
        let w = self.w;
        let h = self.h;
        let n = w * h;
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
        for v in &mut self.map {
            *v = !*v;
        }
        self.max_id = new_id - 1;
        let sz = new_id.max(0) as usize;
        self.redir.clear();
        self.redir.extend(0..sz as i32);
        self.redir_dirty = false;
        self.cnt.clear();
        self.cnt.resize(sz, 0);
        self.sum.clear();
        self.sum.resize(sz, [0.0; 4]);
        let img_data = img.data();
        for (k, &id) in self.map.iter().enumerate().take(n) {
            if id < 0 || id as usize >= sz {
                continue;
            }
            let sid = id as usize;
            self.cnt[sid] += 1;
            let px = img_data[k];
            let s = &mut self.sum[sid];
            s[0] += px.d[0] as f32 * 0.003_921_569_f32;
            s[1] += px.d[1] as f32 * 0.003_921_569_f32;
            s[2] += px.d[2] as f32 * 0.003_921_569_f32;
            s[3] += px.d[3] as f32 * 0.003_921_569_f32;
        }
    }

    fn merge_segments(&mut self, s1: usize, s2: usize) {
        self.redir_dirty = true;
        self.redir[s2] = s1 as i32;
        self.cnt[s1] += self.cnt[s2];
        for c in 0..4 {
            self.sum[s1][c] += self.sum[s2][c];
        }
        self.cnt[s2] = 0;
        self.sum[s2] = [0.0; 4];
    }

    fn swap_pixel(&mut self, img: &Array2<Color4<u8>>, k: usize, from: usize, to: usize) {
        self.map[k] = to as i32;
        let px = img.data()[k];
        self.cnt[to] += 1;
        self.cnt[from] = self.cnt[from].saturating_sub(1);
        for c in 0..4 {
            let pf = px.d[c] as f32 * 0.003_921_569_f32;
            self.sum[to][c] += pf;
            self.sum[from][c] -= pf;
        }
    }

    fn write_back(&mut self, pseg: &mut PixelSegmentation) {
        self.flush_redirects();
        pseg.seg_map.set_size(self.w, self.h);
        pseg.seg_map.map.data_mut().copy_from_slice(&self.map);
        let n_seg = (self.max_id + 1).max(0) as usize;
        pseg.seg_map.num_ids = n_seg;
        pseg.segments = (0..n_seg)
            .map(|id| {
                let mut s = PixelSegment {
                    id,
                    num_pixels: self.cnt[id],
                    active: self.cnt[id] > 0,
                    palette_idx: -1,
                    x_min: self.w,
                    y_min: self.h,
                    ..PixelSegment::default()
                };
                for c in 0..4 {
                    s.sum_color[c] = self.sum[id][c] as f64;
                    s.mean_color.d[c] = if self.cnt[id] > 0 {
                        self.sum[id][c] / self.cnt[id] as f32
                    } else {
                        0.0
                    };
                }
                if !pseg.palette.is_empty() && s.active {
                    let (pidx, _) = pseg.palette.find_closest_color_index(s.mean_color);
                    s.palette_idx = pidx as i32;
                }
                s
            })
            .collect();

        for y in 0..self.h {
            for x in 0..self.w {
                let k = x + y * self.w;
                let id = self.map[k];
                if id < 0 || id as usize >= n_seg {
                    continue;
                }
                let s = &mut pseg.segments[id as usize];
                s.pixels.push(k);
                s.x_min = s.x_min.min(x);
                s.x_max = s.x_max.max(x);
                s.y_min = s.y_min.min(y);
                s.y_max = s.y_max.max(y);
            }
        }
    }
}

/// Runs the exact `PixelSegmenter::overSegmentation` merge loop (`segmenters.cpp:441-574`).
pub fn run_over_segmentation(
    pseg: &mut PixelSegmentation,
    img: &Array2<Color4<u8>>,
    params: &PixelSegmenterParams,
    is_aa: bool,
) {
    if img.is_empty() || params.max_iterations == 0 {
        return;
    }
    let mut st = ExactSegState::from_segmentation(pseg);
    st.update_statistics(img);

    let lam_init = params.lambda_initial as f32;
    let lam_fin = params.lambda_final as f32;
    let mut cur_lam = lam_init;
    let lam_mult = if lam_init > 0.0 && lam_fin > lam_init {
        ((lam_fin / lam_init) as f64).ln()
            / (params.max_iterations as f64 * params.rise_fraction.max(1e-6))
    } else {
        0.0
    }
    .exp() as f32;
    let spw = params.size_penalty_weight as f32;
    let spp = params.size_penalty_power as f32;
    let step_mod = params.num_iter_btwn_renum.max(1);
    let use_diag = params.use_over_seg_diag_extr && !is_aa;
    let loop_min = if use_diag { 0 } else { params.min_num_pixels };
    let w = st.w;
    let h = st.h;

    let mut row_active = vec![true; h];
    let mut next_active = vec![false; h];
    for iter in 0..params.max_iterations {
        next_active.fill(false);
        for y in 0..h {
            let has_down = y + 1 < h;
            if !row_active[y] && !(has_down && row_active[y + 1]) {
                continue;
            }
            let row = y * w;
            let mut changed = false;
            for x in 0..w {
                let k = row + x;
                let mut s1 = st.id_of_compress(k) as usize;
                if x + 1 < w {
                    let k2 = k + 1;
                    let s2 = st.id_of_compress(k2) as usize;
                    if s2 != s1
                        && consider_pair(
                            &mut st, img, k, k2, s1, s2, cur_lam, lam_fin, loop_min, spw, spp,
                        )
                    {
                        s1 = st.id_of_compress(k) as usize;
                        changed = true;
                    }
                }
                if has_down {
                    let k2 = k + w;
                    let s2 = st.id_of_compress(k2) as usize;
                    if s2 != s1
                        && consider_pair(
                            &mut st, img, k, k2, s1, s2, cur_lam, lam_fin, loop_min, spw, spp,
                        )
                    {
                        changed = true;
                    }
                }
            }
            if changed {
                next_active[y] = true;
                if y > 0 {
                    next_active[y - 1] = true;
                }
                if has_down {
                    next_active[y + 1] = true;
                }
            }
        }
        if (iter + 1) % step_mod == 0 {
            st.update_statistics(img);
        }
        let prev_lam = cur_lam;
        let nxt = cur_lam * lam_mult;
        cur_lam = if nxt <= lam_fin { nxt } else { lam_fin };
        if cur_lam > prev_lam {
            // When lambda rises, previously rejected boundary rows become eligible again.
            row_active.fill(true);
        } else {
            std::mem::swap(&mut row_active, &mut next_active);
        }
    }

    st.update_statistics(img);
    if params.min_num_pixels > 0 {
        let min_px = params.min_num_pixels;
        for y in 0..h {
            let row = y * w;
            let has_down = y + 1 < h;
            for x in 0..w {
                let k = row + x;
                let mut s1 = st.id_of_compress(k) as usize;
                if x + 1 < w {
                    let k2 = k + 1;
                    let s2 = st.id_of_compress(k2) as usize;
                    if s2 != s1 && (st.cnt[s1] < min_px || st.cnt[s2] < min_px) {
                        st.merge_segments(s1, s2);
                        s1 = st.id_of_compress(k) as usize;
                    }
                }
                if has_down {
                    let k2 = k + w;
                    let s2 = st.id_of_compress(k2) as usize;
                    if s2 != s1 && (st.cnt[s1] < min_px || st.cnt[s2] < min_px) {
                        st.merge_segments(s1, s2);
                    }
                }
            }
        }
        st.update_statistics(img);
    }
    st.write_back(pseg);
}

#[allow(clippy::too_many_arguments)]
fn consider_pair(
    st: &mut ExactSegState,
    img: &Array2<Color4<u8>>,
    k1: usize,
    k2: usize,
    s1: usize,
    s2: usize,
    cur_lam: f32,
    lam_fin: f32,
    min_px: usize,
    spw: f32,
    spp: f32,
) -> bool {
    let m = compute_merge_metric(st.cnt[s1], st.sum[s1], st.cnt[s2], st.sum[s2], spw, spp);
    if m < cur_lam || (cur_lam == lam_fin && (st.cnt[s1] < min_px || st.cnt[s2] < min_px)) {
        st.merge_segments(s1, s2);
        return true;
    }
    let inv2 = 255.0_f32 / st.cnt[s2] as f32;
    let inv1 = 255.0_f32 / st.cnt[s1] as f32;
    let p1 = img.data()[k1];
    let mut d12 = 0.0_f32;
    let mut d11 = 0.0_f32;
    for c in 0..4 {
        let a = p1.d[c] as f32 - st.sum[s2][c] * inv2;
        let b = p1.d[c] as f32 - inv1 * st.sum[s1][c];
        d12 += a * a;
        d11 += b * b;
    }
    if d12 < d11 {
        st.swap_pixel(img, k1, s1, s2);
        return true;
    }
    let p2 = img.data()[k2];
    let mut d21 = 0.0_f32;
    let mut d22 = 0.0_f32;
    for c in 0..4 {
        let a = p2.d[c] as f32 - inv1 * st.sum[s1][c];
        let b = p2.d[c] as f32 - st.sum[s2][c] * inv2;
        d21 += a * a;
        d22 += b * b;
    }
    if d21 < d22 {
        st.swap_pixel(img, k2, s2, s1);
        return true;
    }
    false
}

/// Relabels 4-connected regions sequentially and updates segment statistics.
pub fn relabel_connected_components(seg: &mut PixelSegmentation, img: &Array2<Color4<u8>>) {
    let mut st = ExactSegState::from_segmentation(seg);
    st.update_statistics(img);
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
    let a0 = sum1[0] * sum1[0];
    let a1 = sum1[1] * sum1[1];
    let a2 = sum1[2] * sum1[2];
    let a3 = sum1[3] * sum1[3];
    let b0 = sum2[0] * sum2[0];
    let b1 = sum2[1] * sum2[1];
    let b2 = sum2[2] * sum2[2];
    let b3 = sum2[3] * sum2[3];
    let t0 = sum1[0] + sum2[0];
    let t1 = sum1[1] + sum2[1];
    let t2 = sum1[2] + sum2[2];
    let t3 = sum1[3] + sum2[3];
    let c0 = t0 * t0;
    let c1 = t1 * t1;
    let c2 = t2 * t2;
    let c3 = t3 * t3;
    let e1 = (a3 + (a2 + (a1 + a0))) / fn1;
    let e2 = (b3 + (b2 + (b1 + b0))) / fn2;
    let e12 = (c3 + (c2 + (c1 + c0))) / fn12;
    let mut m = (e1 + e2) - e12;
    if spw > 0.0_f32 {
        let p1 = 1.0_f32 / (fn1 as f64).powf(spp as f64) as f32;
        let p2 = 1.0_f32 / (fn2 as f64).powf(spp as f64) as f32;
        let p12 = 1.0_f32 / (fn12 as f64).powf(spp as f64) as f32;
        m -= ((p1 + p2) - p12) * spw;
    }
    m
}
