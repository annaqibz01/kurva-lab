//! Pixel-level connected-component segmentation and exact Ward merging (`segmenters.cpp`).

use kurva_lab_core::{Array2, Color4, Palette, PixelSegment, PixelSegmentation, oklab};

/// Empirical variance scale factor mapping sRGB `[0, 1]^4` thresholds onto Oklab `[L, a, b, alpha]`.
const OKLAB_VAR_SCALE: f64 = 5.0;

fn preconvert_image_colors(img: &Array2<Color4<u8>>) -> Vec<[f32; 4]> {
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

/// Initializes `PixelSegmentation` from the closest palette index for each pixel in Oklab space.
pub fn init_pixel_segmentation(img: &Array2<Color4<u8>>, pal: &Palette) -> PixelSegmentation {
    let w = img.width();
    let h = img.height();
    let mut seg = PixelSegmentation::default();
    seg.seg_map.set_size(w, h);
    seg.palette = pal.clone();

    if pal.is_empty() || w == 0 || h == 0 {
        return seg;
    }

    let pcols: Vec<[f32; 4]> = pal
        .colors
        .iter()
        .map(|&c| oklab::bgra_f32_to_oklaba_f32(c))
        .collect();
    for k in 0..(w * h) {
        let lab = oklab::bgra_u8_to_oklaba_f32(img.data()[k]);
        let (idx, _) = kurva_lab_core::simd::nearest_center_f32(lab, &pcols);
        seg.seg_map.map.data_mut()[k] = idx as i32;
    }
    let colors = preconvert_image_colors(img);
    let mut st = ExactSegState::from_segmentation(&seg);
    st.update_statistics(&colors);
    st.write_back(&mut seg);
    seg
}

/// Quadtree pre-segmentation initializer using perceptual Oklab variance.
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

    let colors = preconvert_image_colors(img);
    let var_thresh = lambda_pre / OKLAB_VAR_SCALE;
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
        colors: &[[f32; 4]],
        w: i32,
        h: i32,
        map: &mut [i32],
        next_id: &mut i32,
        var_thresh: f64,
        x0: i32,
        y0: i32,
        sz: i32,
        is_root: bool,
    ) -> ([f64; 4], [f64; 4], usize, f64) {
        if x0 < 0 || x0 >= w || y0 < 0 || y0 >= h {
            return ([0.0; 4], [0.0; 4], 0, 0.0);
        }
        if sz == 1 {
            let p = colors[x0 as usize + y0 as usize * w as usize];
            let mut s = [0.0_f64; 4];
            let mut s2 = [0.0_f64; 4];
            for c in 0..4 {
                let v = p[c] as f64;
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
            let (cs, cs2, cc, cv) = compute_var(
                colors,
                w,
                h,
                map,
                next_id,
                var_thresh,
                cx[q],
                cy[q],
                half,
                false,
            );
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
                &colors,
                w as i32,
                h as i32,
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
    let mut st = ExactSegState::from_segmentation(&seg);
    st.update_statistics(&colors);
    st.write_back(&mut seg);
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

    fn update_statistics(&mut self, colors: &[[f32; 4]]) {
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
        for (k, &id) in self.map.iter().enumerate().take(n) {
            if id < 0 || id as usize >= sz {
                continue;
            }
            let sid = id as usize;
            self.cnt[sid] += 1;
            let px = colors[k];
            let s = &mut self.sum[sid];
            s[0] += px[0];
            s[1] += px[1];
            s[2] += px[2];
            s[3] += px[3];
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

    fn swap_pixel(&mut self, colors: &[[f32; 4]], k: usize, from: usize, to: usize) {
        self.map[k] = to as i32;
        let px = colors[k];
        self.cnt[to] += 1;
        self.cnt[from] = self.cnt[from].saturating_sub(1);
        for c in 0..4 {
            let pf = px[c];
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
                if self.cnt[id] > 0 {
                    let inv = 1.0 / self.cnt[id] as f32;
                    let avg = [
                        self.sum[id][0] * inv,
                        self.sum[id][1] * inv,
                        self.sum[id][2] * inv,
                        self.sum[id][3] * inv,
                    ];
                    s.mean_color = oklab::oklaba_f32_to_bgra_f32(avg);
                    for c in 0..4 {
                        s.sum_color[c] = s.mean_color.d[c] as f64 * self.cnt[id] as f64;
                    }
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
                            &mut st, &colors, k, k2, s1, s2, cur_lam, lam_fin, loop_min, spw, spp,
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
                            &mut st, &colors, k, k2, s1, s2, cur_lam, lam_fin, loop_min, spw, spp,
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
            st.update_statistics(&colors);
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

    st.update_statistics(&colors);
    if st.max_id >= 0 {
        run_rag_merge(&mut st, lam_fin, params.min_num_pixels, spw, spp);
        st.update_statistics(&colors);
    }
    st.write_back(pseg);
}

#[derive(Debug, Clone, Copy)]
struct RagEdge {
    cost: f32,
    u: usize,
    v: usize,
    vu: u32,
    vv: u32,
}

impl PartialEq for RagEdge {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits()
            && self.u == other.u
            && self.v == other.v
            && self.vu == other.vu
            && self.vv == other.vv
    }
}

impl Eq for RagEdge {}

impl PartialOrd for RagEdge {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RagEdge {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap order: lowest cost popped first, deterministic (u, v) tie-breaker.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
            .then_with(|| other.vu.cmp(&self.vu))
            .then_with(|| other.vv.cmp(&self.vv))
    }
}

/// Global priority-queue Region Adjacency Graph (RAG) merge in Oklab space.
///
/// 1. Merges the globally lowest Ward-cost neighbor pair while `cost < lam_fin`.
/// 2. Merges any remaining specks (`cnt < min_px`) into their perceptually closest neighbor.
fn run_rag_merge(st: &mut ExactSegState, lam_fin: f32, min_px: usize, spw: f32, spp: f32) {
    use std::collections::BinaryHeap;

    let n_seg = (st.max_id + 1).max(0) as usize;
    if n_seg <= 1 {
        return;
    }

    // Collect raw directed-normalized pairs, sort & dedup once (avoids BTreeSet node churn).
    let w = st.w;
    let h = st.h;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for y in 0..h {
        let row = y * w;
        let has_down = y + 1 < h;
        for x in 0..w {
            let k = row + x;
            let a = st.map[k];
            if a < 0 || a as usize >= n_seg {
                continue;
            }
            let au = a as usize;
            if x + 1 < w {
                let b = st.map[k + 1];
                if b >= 0 && (b as usize) < n_seg && b != a {
                    let bu = b as usize;
                    pairs.push(if au < bu { (au, bu) } else { (bu, au) });
                }
            }
            if has_down {
                let b = st.map[k + w];
                if b >= 0 && (b as usize) < n_seg && b != a {
                    let bu = b as usize;
                    pairs.push(if au < bu { (au, bu) } else { (bu, au) });
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_seg];
    for &(u, v) in &pairs {
        adj[u].push(v);
        adj[v].push(u);
    }

    let mut alive: Vec<bool> = (0..n_seg).map(|i| st.cnt[i] > 0).collect();
    let mut ver = vec![0u32; n_seg];
    let mut heap = BinaryHeap::with_capacity(pairs.len());

    for &(u, v) in &pairs {
        if alive[u] && alive[v] {
            let cost = compute_merge_metric(st.cnt[u], st.sum[u], st.cnt[v], st.sum[v], spw, spp);
            if cost.is_finite() && cost < lam_fin {
                heap.push(RagEdge {
                    cost,
                    u,
                    v,
                    vu: 0,
                    vv: 0,
                });
            }
        }
    }

    let absorb = |st: &mut ExactSegState,
                  adj: &mut [Vec<usize>],
                  alive: &mut [bool],
                  ver: &mut [u32],
                  a: usize,
                  b: usize|
     -> usize {
        // Union by size so adjacency updates touch the smaller neighbor set.
        let (keep, drop) = if st.cnt[a] >= st.cnt[b] {
            (a, b)
        } else {
            (b, a)
        };
        st.merge_segments(keep, drop);
        alive[drop] = false;
        ver[keep] = ver[keep].wrapping_add(1);

        let moved = std::mem::take(&mut adj[drop]);
        if let Ok(pos) = adj[keep].binary_search(&drop) {
            adj[keep].remove(pos);
        }
        for nb in moved {
            if let Ok(pos) = adj[nb].binary_search(&drop) {
                adj[nb].remove(pos);
            }
            if nb != keep && alive[nb] {
                if let Err(pos) = adj[keep].binary_search(&nb) {
                    adj[keep].insert(pos, nb);
                }
                if let Err(pos) = adj[nb].binary_search(&keep) {
                    adj[nb].insert(pos, keep);
                }
            }
        }
        keep
    };

    // Phase 1: global lowest-cost merges below lam_fin.
    while let Some(edge) = heap.pop() {
        if edge.cost >= lam_fin {
            break;
        }
        if !alive[edge.u]
            || !alive[edge.v]
            || ver[edge.u] != edge.vu
            || ver[edge.v] != edge.vv
        {
            continue;
        }
        let keep = absorb(st, &mut adj, &mut alive, &mut ver, edge.u, edge.v);
        let v_keep = ver[keep];
        for &nb in &adj[keep] {
            if alive[nb] {
                let cost =
                    compute_merge_metric(st.cnt[keep], st.sum[keep], st.cnt[nb], st.sum[nb], spw, spp);
                if cost.is_finite() && cost < lam_fin {
                    let (u, v, vu, vv) = if keep < nb {
                        (keep, nb, v_keep, ver[nb])
                    } else {
                        (nb, keep, ver[nb], v_keep)
                    };
                    heap.push(RagEdge { cost, u, v, vu, vv });
                }
            }
        }
    }

    // Phase 2: merge remaining specks (< min_px) into their perceptually closest neighbor.
    if min_px > 0 {
        let mut specks = BinaryHeap::new();
        for (u, &is_alive) in alive.iter().enumerate() {
            if is_alive && st.cnt[u] < min_px {
                for &v in &adj[u] {
                    if alive[v] {
                        let cost =
                            compute_merge_metric(st.cnt[u], st.sum[u], st.cnt[v], st.sum[v], spw, spp);
                        if cost.is_finite() {
                            let (lo, hi, vlo, vhi) = if u < v {
                                (u, v, ver[u], ver[v])
                            } else {
                                (v, u, ver[v], ver[u])
                            };
                            specks.push(RagEdge {
                                cost,
                                u: lo,
                                v: hi,
                                vu: vlo,
                                vv: vhi,
                            });
                        }
                    }
                }
            }
        }
        while let Some(edge) = specks.pop() {
            if !alive[edge.u]
                || !alive[edge.v]
                || ver[edge.u] != edge.vu
                || ver[edge.v] != edge.vv
            {
                continue;
            }
            if st.cnt[edge.u] >= min_px && st.cnt[edge.v] >= min_px {
                continue;
            }
            let keep = absorb(st, &mut adj, &mut alive, &mut ver, edge.u, edge.v);
            if st.cnt[keep] < min_px {
                let v_keep = ver[keep];
                for &nb in &adj[keep] {
                    if alive[nb] {
                        let cost = compute_merge_metric(
                            st.cnt[keep],
                            st.sum[keep],
                            st.cnt[nb],
                            st.sum[nb],
                            spw,
                            spp,
                        );
                        if cost.is_finite() {
                            let (lo, hi, vlo, vhi) = if keep < nb {
                                (keep, nb, v_keep, ver[nb])
                            } else {
                                (nb, keep, ver[nb], v_keep)
                            };
                            specks.push(RagEdge {
                                cost,
                                u: lo,
                                v: hi,
                                vu: vlo,
                                vv: vhi,
                            });
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn consider_pair(
    st: &mut ExactSegState,
    colors: &[[f32; 4]],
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
    let inv2 = 1.0_f32 / st.cnt[s2] as f32;
    let inv1 = 1.0_f32 / st.cnt[s1] as f32;
    let p1 = colors[k1];
    let mut d12 = 0.0_f32;
    let mut d11 = 0.0_f32;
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
    let mut d21 = 0.0_f32;
    let mut d22 = 0.0_f32;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rag_merge_merges_closest_oklab_neighbor_first() {
        // 3x1 image:
        //   (0,0): black (seg 0, 2px tall via 3x2)
        //   (1,0): light gray speck (1px)
        //   (2,0): white (seg 2)
        // A scanline merge would blindly merge the light-gray speck into black (left neighbor),
        // whereas RAG must merge it into white (perceptually closest in Oklab).
        let (w, h) = (3usize, 3usize);
        let mut img = Array2::new(w, h);
        for y in 0..h {
            *img.get_mut(0, y) = Color4::new(0, 0, 0, 255);
            *img.get_mut(2, y) = Color4::new(255, 255, 255, 255);
            *img.get_mut(1, y) = if y == 1 {
                Color4::new(220, 220, 220, 255) // 1px light-gray speck
            } else {
                Color4::new(0, 0, 0, 255)
            };
        }
        let mut pseg = PixelSegmentation::default();
        pseg.seg_map.set_size(w, h);
        for y in 0..h {
            *pseg.seg_map.map.get_mut(0, y) = 0;
            *pseg.seg_map.map.get_mut(2, y) = 2;
            *pseg.seg_map.map.get_mut(1, y) = if y == 1 { 1 } else { 0 };
        }
        let colors = preconvert_image_colors(&img);
        let mut st = ExactSegState::from_segmentation(&pseg);
        st.update_statistics(&colors);
        run_rag_merge(&mut st, 0.0, 2, 0.0, 1.0);
        st.update_statistics(&colors);
        // The speck at (1, 1) must now share the same region ID as white (2, 1), NOT black (0, 1).
        assert_eq!(st.map[1 + w], st.map[2 + w]);
        assert_ne!(st.map[1 + w], st.map[w]);
    }
}
