//! Beach splitting and diagonal curvature-based pixel extrusions.

use kurva_lab_core::{Array2, Color4, Palette};

use super::INV_255_F32;
use super::costs::PixelQuery;
use super::state::ExactSubPixelState;

#[derive(Clone, Copy)]
struct DiagTriplet {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
}

impl ExactSubPixelState {
    pub(super) fn split_and_merge_beaches(&mut self, img: &Array2<Color4<u8>>, pal: &Palette) {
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
            if skip || self.is_thick_beach(s as i32, &lst) {
                continue;
            }
            self.erode_beach_pixels(img, pal, s as i32, &mut lst);
        }
    }

    fn is_thick_beach(&self, sid: i32, lst: &[usize]) -> bool {
        if lst.is_empty() {
            return false;
        }
        let mut hits = 0usize;
        for &k in lst {
            let (x, y) = ((k % self.w) as i32, (k / self.w) as i32);
            if self.id_of_xy(x, y - 1) == sid || self.id_of_xy(x, y + 1) == sid {
                hits += 1;
            }
            if self.id_of_xy(x - 1, y) == sid || self.id_of_xy(x + 1, y) == sid {
                hits += 1;
            }
        }
        hits as f64 / lst.len() as f64 > 1.2
    }

    fn erode_beach_pixels(
        &mut self,
        img: &Array2<Color4<u8>>,
        pal: &Palette,
        sid: i32,
        lst: &mut Vec<usize>,
    ) {
        while !lst.is_empty() {
            let mut changed = 0usize;
            let mut i = 0usize;
            while i < lst.len() {
                let k = lst[i];
                let old_c = self.pixel_costs[k];
                let mut first_id = sid;
                let q = PixelQuery {
                    x: (k % self.w) as i32,
                    y: (k / self.w) as i32,
                    replace_with: -1,
                    src: sid,
                };
                let new_c = self.compute_pixel_cost(img, pal, q, Some(&mut first_id));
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

    fn compute_color_dist(
        &self,
        img: &Array2<Color4<u8>>,
        p1: (usize, usize),
        p2: (usize, usize),
    ) -> f32 {
        let a = *img.get(p1.0, p1.1);
        let b = *img.get(p2.0, p2.1);
        let d0 = (b.d[0] as f32 - a.d[0] as f32) / 255.0_f32;
        let d1 = (b.d[1] as f32 - a.d[1] as f32) / 255.0_f32;
        let d2 = (b.d[2] as f32 - a.d[2] as f32) / 255.0_f32;
        let d3 = (b.d[3] as f32 - a.d[3] as f32) / 255.0_f32;
        d2 * d2 + d0 * d0 + 0.0_f32 + d1 * d1 + d3 * d3
    }

    fn compute_diag_curvature(&self, img: &Array2<Color4<u8>>, t: DiagTriplet) -> f32 {
        let (wi, hi) = (self.w as i32, self.h as i32);
        if t.x0 < 0
            || t.x0 >= wi
            || t.y0 < 0
            || t.y0 >= hi
            || t.x2 < 0
            || t.x2 >= wi
            || t.y2 < 0
            || t.y2 >= hi
        {
            return 0.0;
        }
        let p0 = *img.get(t.x0 as usize, t.y0 as usize);
        let p1 = *img.get(t.x1 as usize, t.y1 as usize);
        let p2 = *img.get(t.x2 as usize, t.y2 as usize);
        let f = |c: usize| {
            ((p0.d[c] as f32 - (p1.d[c] as f32 + p1.d[c] as f32)) + p2.d[c] as f32) * INV_255_F32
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

    fn choose_extrusion_diag(&self, img: &Array2<Color4<u8>>, xi: i32, yi: i32) -> Option<bool> {
        let i4 = self.id_of_xy(xi, yi);
        let i5 = self.id_of_xy(xi + 1, yi);
        let i6 = self.id_of_xy(xi, yi + 1);
        let i7 = self.id_of_xy(xi + 1, yi + 1);
        if i4 == i6 || i4 == i5 || i6 == i7 || i5 == i7 {
            return None;
        }
        if i4 == i7 && i5 == i6 {
            let mut c1 = 0.0_f32;
            let mut c2 = 0.0_f32;
            for dy in -1..=0_i32 {
                for dx in -1..=0_i32 {
                    c1 += self.compute_diag_curvature(
                        img,
                        DiagTriplet {
                            x0: xi + dx,
                            y0: yi + dy,
                            x1: xi + dx + 1,
                            y1: yi + dy + 1,
                            x2: xi + dx + 2,
                            y2: yi + dy + 2,
                        },
                    );
                    c2 += self.compute_diag_curvature(
                        img,
                        DiagTriplet {
                            x0: xi + dx,
                            y0: yi + dy + 2,
                            x1: xi + dx + 1,
                            y1: yi + dy + 1,
                            x2: xi + dx + 2,
                            y2: yi + dy,
                        },
                    );
                }
            }
            if c1 > c2 {
                Some(true)
            } else if c2 > c1 {
                Some(false)
            } else {
                None
            }
        } else if i4 == i7 {
            Some(false)
        } else if i5 == i6 {
            Some(true)
        } else {
            None
        }
    }

    pub(super) fn perform_diagonal_extrusions(&mut self, img: &Array2<Color4<u8>>) {
        self.flush_redirects();
        for y in 0..(self.h.saturating_sub(1)) {
            for x in 0..(self.w.saturating_sub(1)) {
                let (xi, yi) = (x as i32, y as i32);
                let Some(use_diag2) = self.choose_extrusion_diag(img, xi, yi) else {
                    continue;
                };
                let (tgt, xa, ya, dxa, dya, xb, yb, dxb, dyb, ox1, oy1, ox2, oy2) = if use_diag2 {
                    (
                        self.id_of_xy(xi, yi + 1),
                        xi,
                        yi,
                        -1,
                        -1,
                        xi + 1,
                        yi + 1,
                        1,
                        1,
                        0,
                        1,
                        1,
                        0,
                    )
                } else {
                    (
                        self.id_of_xy(xi, yi),
                        xi + 1,
                        yi,
                        1,
                        -1,
                        xi,
                        yi + 1,
                        -1,
                        1,
                        0,
                        0,
                        1,
                        1,
                    )
                };
                let ta = self.would_change_topology(xa, ya, dxa, dya);
                let tb = self.would_change_topology(xb, yb, dxb, dyb);
                if !ta && !tb {
                    let p1 = ((xi + ox1) as usize, (yi + oy1) as usize);
                    let p2 = ((xi + ox2) as usize, (yi + oy2) as usize);
                    let pa = (xa as usize, ya as usize);
                    let pb = (xb as usize, yb as usize);
                    let da =
                        self.compute_color_dist(img, p1, pa) + self.compute_color_dist(img, p2, pa);
                    let db =
                        self.compute_color_dist(img, p1, pb) + self.compute_color_dist(img, p2, pb);
                    if da < db {
                        self.map[pa.0 + pa.1 * self.w] = tgt;
                    } else {
                        self.map[pb.0 + pb.1 * self.w] = tgt;
                    }
                } else if ta && !tb {
                    self.map[xb as usize + yb as usize * self.w] = tgt;
                } else if tb && !ta {
                    self.map[xa as usize + ya as usize * self.w] = tgt;
                }
            }
        }
    }
}
