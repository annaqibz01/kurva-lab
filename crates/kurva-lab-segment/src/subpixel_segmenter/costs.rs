//! Pixel, interior, and boundary cost evaluation with typed `PixelQuery`.

use kurva_lab_core::{Array2, Color4, NEIGHBORS8_I, NEIGHBORS8_J, Palette};
use rayon::prelude::*;

use crate::weights_finder::WeightsFinder;

use super::state::ExactSubPixelState;
use super::{INV_255_F32, NEIGHBORS24_I, NEIGHBORS24_J};

/// Coordinates and optional segment substitution for a pixel cost query.
#[derive(Clone, Copy)]
pub(super) struct PixelQuery {
    pub x: i32,
    pub y: i32,
    pub replace_with: i32,
    pub src: i32,
}

impl ExactSubPixelState {
    pub(super) fn pal_or_id_with_replace(
        &self,
        x: i32,
        y: i32,
        replace_with: i32,
        src: i32,
    ) -> i32 {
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

    pub(super) fn wf_color_f(&self, id: i32, pal: &Palette) -> Color4<f32> {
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

    fn collect_neighbor_ids(&self, q: PixelQuery) -> ([i32; 9], usize) {
        let mut ids = [0i32; 9];
        let mut n = 0usize;
        let c0 = self.pal_or_id_with_replace(q.x, q.y, q.replace_with, q.src);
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
            let nid = self.pal_or_id_with_replace(q.x + di[d], q.y + dj[d], q.replace_with, q.src);
            if nid >= 0 && !ids[..n].contains(&nid) {
                ids[n] = nid;
                n += 1;
            }
        }
        (ids, n)
    }

    pub(super) fn compute_pixel_cost(
        &self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        q: PixelQuery,
        out_first_id: Option<&mut i32>,
    ) -> f32 {
        let (ids, n) = self.collect_neighbor_ids(q);
        if let Some(first) = out_first_id {
            *first = if n > 0 { ids[0] } else { -1 };
        }

        let uc = *img.get(q.x as usize, q.y as usize);
        let px = [
            uc.d[0] as f32 * INV_255_F32,
            uc.d[1] as f32 * INV_255_F32,
            uc.d[2] as f32 * INV_255_F32,
            uc.d[3] as f32 * INV_255_F32,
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

    pub(super) fn compute_interior_cost(
        &self,
        s_id: usize,
        replace_with: i32,
        pal: &Palette,
    ) -> f64 {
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

    pub(super) fn compute_boundary_cost(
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
        let bnd = std::mem::take(&mut self.segs[s_id].boundary_pixels);
        for &k in &bnd {
            let q = PixelQuery {
                x: (k % self.w) as i32,
                y: (k / self.w) as i32,
                replace_with,
                src: s_id as i32,
            };
            let c = self.compute_pixel_cost(img, pal, q, None);
            if write_stored {
                self.pixel_costs[k] = c;
            }
            total += c as f64;
        }
        self.segs[s_id].boundary_pixels = bnd;
        total
    }

    pub(super) fn update_all_pixel_costs(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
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
                                let q = PixelQuery {
                                    x: (k % this.w) as i32,
                                    y: (k / this.w) as i32,
                                    replace_with: -1,
                                    src: -1,
                                };
                                Some((k, this.compute_pixel_cost(img, pal, q, None)))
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
                        let q = PixelQuery {
                            x: (k % self.w) as i32,
                            y: (k / self.w) as i32,
                            replace_with: -1,
                            src: -1,
                        };
                        self.pixel_costs[k] = self.compute_pixel_cost(img, pal, q, None);
                    }
                }
                self.segs[i].boundary_pixels = bnd;
            }
        }
    }
}
