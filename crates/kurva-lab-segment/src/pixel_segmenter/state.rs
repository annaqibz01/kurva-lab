//! Union-find pixel segmentation state and connected-component statistics.

use kurva_lab_core::{PixelSegment, PixelSegmentation, oklab};

pub(super) struct ExactSegState {
    pub w: usize,
    pub h: usize,
    pub max_id: i32,
    pub map: Vec<i32>,
    pub redir: Vec<i32>,
    pub cnt: Vec<usize>,
    pub sum: Vec<[f32; 4]>,
    pub redir_dirty: bool,
    pub did_swap: bool,
    dfs_stack: Vec<(usize, usize, usize)>,
}

impl ExactSegState {
    pub(super) fn from_segmentation(pseg: &PixelSegmentation) -> Self {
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
            did_swap: false,
            dfs_stack: Vec::with_capacity(1024),
        }
    }

    #[inline]
    pub(super) fn id_of_compress(&mut self, k: usize) -> i32 {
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

    pub(super) fn flush_redirects(&mut self) {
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

    /// Cache-linear compaction and statistics recompute when only merges occurred
    /// (connected components cannot split without pixel swaps).
    pub(super) fn update_statistics_no_split(&mut self, colors: &[[f32; 4]]) {
        self.flush_redirects();
        let n = self.w * self.h;
        let old_sz = (self.max_id + 1).max(0) as usize;
        let mut remap = vec![-1i32; old_sz];
        let mut new_id = 0i32;
        for v in self.map.iter_mut().take(n) {
            let id = *v;
            if id < 0 || id as usize >= old_sz {
                continue;
            }
            let r = &mut remap[id as usize];
            if *r < 0 {
                *r = new_id;
                new_id += 1;
            }
            *v = *r;
        }
        self.reset_stats_from_map(colors, new_id, false);
        self.did_swap = false;
    }

    fn reset_stats_from_map(&mut self, colors: &[[f32; 4]], new_id: i32, invert_map: bool) {
        let n = self.w * self.h;
        self.max_id = new_id - 1;
        let sz = new_id.max(0) as usize;
        self.redir.clear();
        self.redir.extend(0..sz as i32);
        self.redir_dirty = false;
        self.cnt.clear();
        self.cnt.resize(sz, 0);
        self.sum.clear();
        self.sum.resize(sz, [0.0; 4]);
        for (k, slot) in self.map.iter_mut().enumerate().take(n) {
            let id = if invert_map {
                let v = !*slot;
                *slot = v;
                v
            } else {
                *slot
            };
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

    pub(super) fn update_statistics(&mut self, colors: &[[f32; 4]]) {
        self.flush_redirects();
        let (w, h) = (self.w, self.h);
        let mut stack = std::mem::take(&mut self.dfs_stack);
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
        self.dfs_stack = stack;
        self.reset_stats_from_map(colors, new_id, true);
        self.did_swap = false;
    }

    pub(super) fn merge_segments(&mut self, s1: usize, s2: usize) {
        self.redir_dirty = true;
        self.redir[s2] = s1 as i32;
        self.cnt[s1] += self.cnt[s2];
        for c in 0..4 {
            self.sum[s1][c] += self.sum[s2][c];
        }
        self.cnt[s2] = 0;
        self.sum[s2] = [0.0; 4];
    }

    pub(super) fn swap_pixel(&mut self, colors: &[[f32; 4]], k: usize, from: usize, to: usize) {
        self.map[k] = to as i32;
        self.did_swap = true;
        let px = colors[k];
        self.cnt[to] += 1;
        self.cnt[from] = self.cnt[from].saturating_sub(1);
        for c in 0..4 {
            let pf = px[c];
            self.sum[to][c] += pf;
            self.sum[from][c] -= pf;
        }
    }

    pub(super) fn write_back(&mut self, pseg: &mut PixelSegmentation) {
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
                    pixels: Vec::with_capacity(self.cnt[id]),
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
