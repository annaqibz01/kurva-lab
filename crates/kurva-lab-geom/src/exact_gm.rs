//! Exact breadcrumb-based GenerativeModel engine matching `ExactGmEngine` in `generative_model.cpp`.
//!
//! Preserves all verified quirks for byte-for-byte AA parity (`aa.svg`):
//! - `rendered` initialized from `seg_map` once on setup.
//! - Fallback to `src` when `has_neg_area_large || |sum_area - 1.0| > 0.001`.
//! - Potential sum order: `(f3*f3 + f1*f1 + f0*f0 + 0.0f + f2*f2) as f64`, scaled by `0.5`.

use kurva_lab_core::{Array2, Color4, INV_255_F32, PixelMap, Vec2, VectorImage};

/// Pixel-coverage mass conservation tolerance before falling back to `src`.
const GM_AREA_CONSERVATION_TOL: f64 = 1e-3;

#[derive(Clone, Copy)]
struct CrumbSpec {
    px: i32,
    py: i32,
    r: i32,
    elem_idx: i32,
    flags: u32,
    x: f64,
    y: f64,
}

#[derive(Clone, Copy, Default)]
struct BreadCrumb {
    next: usize,
    flags: u32,
    elem_idx: i32,
    reg_idx: i32,
    x: f32,
    y: f32,
    edge_t: f32,
    angle: f32,
}

#[derive(Clone, Copy, Default)]
struct PixelList {
    head: usize,
    tail: usize,
}

#[inline]
fn node_pos_hash(vi: &VectorImage) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for nd in &vi.nodes {
        h ^= nd.pos.x.to_bits();
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        h ^= nd.pos.y.to_bits();
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

pub struct ExactGmEngine {
    w: usize,
    h: usize,
    crumbs: Vec<BreadCrumb>,
    grid: Vec<PixelList>,
    active_cells: Vec<(usize, usize, usize)>,
    rendered: Vec<[f32; 4]>,
    cell_sse: Vec<f64>,
    total_sse: f64,
    last_build_hash: u64,
    has_build: bool,
    cells_closed: bool,
    cur_angle: f64,
    is_setup: bool,
}

impl Default for ExactGmEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ExactGmEngine {
    pub fn new() -> Self {
        Self {
            w: 0,
            h: 0,
            crumbs: vec![BreadCrumb::default()], // index 0 = null sentinel
            grid: Vec::new(),
            active_cells: Vec::new(),
            rendered: Vec::new(),
            cell_sse: Vec::new(),
            total_sse: 0.0,
            last_build_hash: 0,
            has_build: false,
            cells_closed: false,
            cur_angle: 0.0,
            is_setup: false,
        }
    }

    pub fn reset_setup(&mut self) {
        self.is_setup = false;
        self.has_build = false;
        self.cells_closed = false;
    }

    #[inline]
    fn alloc_crumb(&mut self) -> usize {
        let id = self.crumbs.len();
        self.crumbs.push(BreadCrumb::default());
        id
    }

    #[inline]
    fn pixel_err_sq(out: [f32; 4], uc: Color4<u8>) -> f64 {
        let f0 = out[0] - uc.d[0] as f32 * INV_255_F32;
        let f1 = out[1] - uc.d[1] as f32 * INV_255_F32;
        let f2 = out[2] - uc.d[2] as f32 * INV_255_F32;
        let f3 = out[3] - uc.d[3] as f32 * INV_255_F32;
        (f3 * f3 + f1 * f1 + f0 * f0 + f2 * f2) as f64
    }

    fn build(&mut self, vi: &VectorImage, img: &Array2<Color4<u8>>, seg_map: Option<&PixelMap>) {
        let nw = img.width();
        let nh = img.height();
        let total_px = nw * nh;
        let pos_hash = node_pos_hash(vi);
        if self.is_setup
            && self.has_build
            && self.w == nw
            && self.h == nh
            && self.last_build_hash == pos_hash
        {
            return;
        }
        if !self.is_setup || self.w != nw || self.h != nh || self.rendered.len() != total_px {
            self.w = nw;
            self.h = nh;
            self.is_setup = true;
            self.rendered = vec![[0.0; 4]; total_px];
            self.grid = vec![PixelList::default(); total_px];
            self.active_cells.clear();
            self.cell_sse.resize(total_px, 0.0);
            let img_data = img.data();
            let sm_data = seg_map
                .filter(|sm| sm.width() == nw && sm.height() == nh)
                .map(|sm| sm.map.data());
            let n_regs = vi.regions.len();
            if total_px >= 65_536 {
                use rayon::prelude::*;
                self.rendered
                    .par_iter_mut()
                    .zip(self.cell_sse.par_iter_mut())
                    .enumerate()
                    .for_each(|(cell, (dst, sse_out))| {
                        if let Some(sm) = sm_data {
                            let rid = sm[cell];
                            if rid >= 0 && (rid as usize) < n_regs {
                                let col = vi.regions[rid as usize].color;
                                for (dc, &sc) in dst.iter_mut().zip(col.d.iter()) {
                                    *dc = sc as f32 * INV_255_F32;
                                }
                            }
                        }
                        *sse_out = Self::pixel_err_sq(*dst, img_data[cell]);
                    });
                self.total_sse = self.cell_sse.iter().copied().sum();
            } else {
                if let Some(sm) = sm_data {
                    for (dst, &rid) in self.rendered.iter_mut().zip(sm.iter()).take(total_px) {
                        if rid >= 0 && (rid as usize) < n_regs {
                            let col = vi.regions[rid as usize].color;
                            for (dc, &sc) in dst.iter_mut().zip(col.d.iter()) {
                                *dc = sc as f32 * INV_255_F32;
                            }
                        }
                    }
                }
                let mut sum_sse = 0.0_f64;
                for cell in 0..total_px {
                    let e = Self::pixel_err_sq(self.rendered[cell], img_data[cell]);
                    self.cell_sse[cell] = e;
                    sum_sse += e;
                }
                self.total_sse = sum_sse;
            }
        } else {
            // Sparse O(perimeter) reset: clear only previously touched cells.
            for &(_, _, cell) in &self.active_cells {
                self.grid[cell] = PixelList::default();
            }
            self.active_cells.clear();
        }
        self.crumbs.truncate(1);
        self.last_build_hash = pos_hash;
        self.has_build = true;
        self.cells_closed = false;

        for r in 0..vi.regions.len() {
            let n = vi.regions[r].node_indices.len();
            if n < 2 {
                continue;
            }
            let mut prev_ang = 0.0_f64;
            for i in 0..n {
                let j = (i + 1) % n;
                let pa = vi.nodes[vi.regions[r].node_indices[i]].pos;
                let pb = vi.nodes[vi.regions[r].node_indices[j]].pos;
                let ang = (pb.y - pa.y).atan2(pb.x - pa.x);
                if i == 0 {
                    self.cur_angle = 0.0;
                    prev_ang = ang;
                } else {
                    let mut da = ang - prev_ang;
                    if da > std::f64::consts::PI {
                        da -= std::f64::consts::TAU;
                    } else if da < -std::f64::consts::PI {
                        da += std::f64::consts::TAU;
                    }
                    self.cur_angle += da;
                    prev_ang = ang;
                }
                self.drop_bread_crumbs(r as i32, i as i32, pa, pb);
            }
        }
    }

    fn drop_bread_crumb(&mut self, spec: CrumbSpec) {
        let CrumbSpec {
            px,
            py,
            r,
            elem_idx,
            flags,
            x,
            y,
        } = spec;
        if px < 0 || px >= self.w as i32 || py < 0 || py >= self.h as i32 {
            return;
        }
        let cid = self.alloc_crumb();
        let et = if (flags & 1) != 0 {
            if (flags & 0x100) == 0 {
                let dx = x - px as f64;
                if y == py as f64 {
                    dx as f32
                } else {
                    (3.0 - dx) as f32
                }
            } else {
                let dy = y - py as f64;
                if x == px as f64 {
                    (4.0 - dy) as f32
                } else {
                    (dy + 1.0) as f32
                }
            }
        } else {
            -1.0_f32
        };
        self.crumbs[cid] = BreadCrumb {
            next: 0,
            flags,
            elem_idx,
            reg_idx: r,
            x: x as f32,
            y: y as f32,
            edge_t: et,
            angle: self.cur_angle as f32,
        };
        let (ux, uy) = (px as usize, py as usize);
        let cell = uy * self.w + ux;
        if self.grid[cell].head == 0 {
            self.grid[cell].head = cid;
            self.active_cells.push((ux, uy, cell));
        } else {
            let tail = self.grid[cell].tail;
            self.crumbs[tail].next = cid;
        }
        self.grid[cell].tail = cid;
    }

    fn drop_bread_crumbs(&mut self, r: i32, i0: i32, pa: Vec2<f64>, pb: Vec2<f64>) {
        let (x0, y0, x1, y1) = (pa.x, pa.y, pb.x, pb.y);
        let (dx, dy) = (x1 - x0, y1 - y0);
        let (fx0, fy0) = (x0.floor(), y0.floor());
        let (mut ix0, mut iy0) = (fx0 as i32, fy0 as i32);
        let fl0 = if x0 == fx0 || y0 == fy0 {
            if x0 == fx0 && y0 == fy0 {
                if dx < 0.0 {
                    ix0 -= 1;
                }
                if dy < 0.0 {
                    iy0 -= 1;
                }
                0x187
            } else if x0 == fx0 {
                if dx < 0.0 {
                    ix0 -= 1;
                }
                0x105
            } else {
                if dy < 0.0 {
                    iy0 -= 1;
                }
                0x85
            }
        } else {
            4
        };
        self.drop_bread_crumb(CrumbSpec {
            px: ix0,
            py: iy0,
            r,
            elem_idx: i0,
            flags: fl0,
            x: x0,
            y: y0,
        });

        let (mut cx, mut cy) = (x0, y0);
        loop {
            let (mut next_x, mut t_x) = (0.0, 2.0);
            if dx < 0.0 {
                next_x = cx.ceil() - 1.0;
                t_x = (next_x - x0) / dx;
            } else if dx > 0.0 {
                next_x = cx.floor() + 1.0;
                t_x = (next_x - x0) / dx;
            }
            let (mut next_y, mut t_y) = (0.0, 2.0);
            if dy < 0.0 {
                next_y = cy.ceil() - 1.0;
                t_y = (next_y - y0) / dy;
            } else if dy > 0.0 {
                next_y = cy.floor() + 1.0;
                t_y = (next_y - y0) / dy;
            }
            if t_x >= 1.0 && t_y >= 1.0 {
                break;
            }
            let (ix_d, iy_d, edge_fl, ox, oy) = if t_x < t_y {
                (next_x, t_x * dy + y0, 0x100u32, -1i32, 0i32)
            } else {
                (t_y * dx + x0, next_y, 0x80u32, 0i32, -1i32)
            };
            let (ix, iy) = (ix_d as i32, iy_d as i32);
            if ix as f64 == ix_d && iy as f64 == iy_d {
                for (px, py) in [(ix, iy), (ix - 1, iy), (ix, iy - 1), (ix - 1, iy - 1)] {
                    self.drop_bread_crumb(CrumbSpec {
                        px,
                        py,
                        r,
                        elem_idx: i0,
                        flags: 0x183,
                        x: ix_d,
                        y: iy_d,
                    });
                }
            } else {
                for (px, py) in [(ix, iy), (ix + ox, iy + oy)] {
                    self.drop_bread_crumb(CrumbSpec {
                        px,
                        py,
                        r,
                        elem_idx: i0,
                        flags: edge_fl | 1,
                        x: ix_d,
                        y: iy_d,
                    });
                }
            }
            cx = ix_d;
            cy = iy_d;
        }
        let (fx1, fy1) = (x1.floor(), y1.floor());
        if x1 != fx1 && y1 != fy1 {
            return;
        }
        let (ix1, iy1) = (x1 as i32, y1 as i32);
        let (px, py, flags) = if x1 == fx1 && y1 == fy1 {
            (ix1 - i32::from(dx > 0.0), iy1 - i32::from(dy > 0.0), 0x197)
        } else if x1 == fx1 {
            (ix1 - i32::from(dx > 0.0), iy1, 0x115)
        } else {
            (ix1, iy1 - i32::from(dy > 0.0), 0x95)
        };
        self.drop_bread_crumb(CrumbSpec {
            px,
            py,
            r,
            elem_idx: i0,
            flags,
            x: x1,
            y: y1,
        });
    }

    fn insert_corner_node(
        &mut self,
        a: usize,
        b: usize,
        px: i32,
        py: i32,
        corner_idx: i32,
    ) -> usize {
        let ci = (corner_idx + 4).rem_euclid(4);
        let reg_idx = self.crumbs[a].reg_idx;
        let cid = self.alloc_crumb();
        self.crumbs[cid] = BreadCrumb {
            next: b,
            flags: 0x18b,
            elem_idx: -2,
            reg_idx,
            x: (px + i32::from(((ci - 1) as u32) < 2)) as f32,
            y: (py + i32::from(((ci - 2) as u32) < 2)) as f32,
            edge_t: ci as f32,
            angle: 0.0,
        };
        self.crumbs[a].next = cid;
        cid
    }

    fn insert_corner_nodes(&mut self, mut a: usize, b: usize, px: i32, py: i32) -> usize {
        let mut d_ang = self.crumbs[b].angle - self.crumbs[a].angle;
        if self.crumbs[b].elem_idx < self.crumbs[a].elem_idx {
            d_ang += 6.283_185_5_f32;
        }
        let t_b = self.crumbs[b].edge_t;
        let t_a = self.crumbs[a].edge_t;
        if d_ang < 0.0 {
            let mut stop = t_b.floor() as i32;
            if t_a < t_b {
                stop -= 4;
            }
            let start = (t_a - 5.0_f32) as i32 + 4;
            let mut ci = start;
            while ci > stop {
                a = self.insert_corner_node(a, b, px, py, ci);
                ci -= 1;
            }
        } else {
            let mut stop = t_b.ceil() as i32;
            if t_b < t_a {
                stop += 4;
            }
            let start = (t_a + 1.0_f32) as i32;
            for ci in start..stop {
                a = self.insert_corner_node(a, b, px, py, ci);
            }
        }
        a
    }

    fn check_insert_corner_nodes(&mut self, vi: &VectorImage, a: usize, px: i32, py: i32) -> usize {
        let b = self.crumbs[a].next;
        if b == 0 {
            return a;
        }
        let fl = self.crumbs[a].flags & self.crumbs[b].flags;
        if (fl & 1) != 0 {
            let n_elem = vi.regions[self.crumbs[a].reg_idx as usize]
                .node_indices
                .len() as i32;
            if self.crumbs[a].elem_idx != self.crumbs[b].elem_idx
                && (self.crumbs[b].elem_idx != (self.crumbs[a].elem_idx + 1) % n_elem
                    || self.crumbs[a].edge_t != self.crumbs[b].edge_t)
                && ((fl & 2) == 0
                    || (self.crumbs[a].x != self.crumbs[b].x
                        && self.crumbs[a].y != self.crumbs[b].y))
            {
                return self.insert_corner_nodes(a, b, px, py);
            }
        }
        a
    }

    fn check_close_region(
        &mut self,
        vi: &VectorImage,
        last: usize,
        first: usize,
        px: i32,
        py: i32,
    ) -> usize {
        let n_elem = vi.regions[self.crumbs[last].reg_idx as usize]
            .node_indices
            .len() as i32;
        if ((self.crumbs[last].flags & self.crumbs[first].flags) & 1) == 0
            || ((self.crumbs[last].elem_idx + 1) % n_elem == self.crumbs[first].elem_idx
                && self.crumbs[last].edge_t == self.crumbs[first].edge_t)
        {
            return last;
        }
        let saved_next = self.crumbs[last].next;
        let inserted = self.insert_corner_nodes(last, first, px, py);
        self.crumbs[inserted].next = saved_next;
        inserted
    }

    fn clean_out_two_crumb_regions(&mut self, cell: usize) {
        let mut prev = 0usize;
        let mut cur = self.grid[cell].head;
        while cur != 0 {
            let nxt = self.crumbs[cur].next;
            if nxt == 0 {
                if cur == self.grid[cell].head {
                    self.grid[cell].head = 0;
                } else {
                    self.crumbs[prev].next = 0;
                }
                return;
            }
            let mut cnt = 0;
            let mut p = nxt;
            let mut last = cur;
            let cur_reg = self.crumbs[cur].reg_idx;
            while p != 0 && self.crumbs[p].reg_idx == cur_reg {
                last = p;
                p = self.crumbs[p].next;
                cnt += 1;
            }
            if p == 0 {
                if cnt == 1 {
                    if cur == self.grid[cell].head {
                        self.grid[cell].head = 0;
                    } else {
                        self.crumbs[prev].next = 0;
                    }
                }
                return;
            }
            if cnt < 2 {
                if cur == self.grid[cell].head {
                    self.grid[cell].head = p;
                } else {
                    self.crumbs[prev].next = p;
                }
                cur = p;
            } else {
                prev = last;
                cur = p;
            }
        }
    }

    fn close_pixel(&mut self, vi: &VectorImage, px: i32, py: i32) {
        let cell = py as usize * self.w + px as usize;
        let mut r_start = self.grid[cell].head;
        while r_start != 0 {
            let nxt = self.crumbs[r_start].next;
            if nxt == 0 {
                if r_start == self.grid[cell].head {
                    self.grid[cell].head = 0;
                }
                break;
            }
            if self.crumbs[nxt].reg_idx != self.crumbs[r_start].reg_idx {
                if r_start == self.grid[cell].head {
                    self.grid[cell].head = nxt;
                }
                r_start = nxt;
                continue;
            }
            let mut c = r_start;
            let start_reg = self.crumbs[r_start].reg_idx;
            while self.crumbs[c].next != 0 && self.crumbs[self.crumbs[c].next].reg_idx == start_reg
            {
                c = self.check_insert_corner_nodes(vi, c, px, py);
                c = self.crumbs[c].next;
            }
            c = self.check_close_region(vi, c, r_start, px, py);
            r_start = self.crumbs[c].next;
        }
        self.clean_out_two_crumb_regions(cell);
    }

    fn compute_pixel_color(
        &mut self,
        vi: &VectorImage,
        img: &Array2<Color4<u8>>,
        px: usize,
        py: usize,
    ) -> f64 {
        let cell = py * self.w + px;
        let mut p = self.grid[cell].head;
        if p == 0 {
            return 1.0;
        }
        let mut out = [0.0_f32; 4];
        let mut sum_area = 0.0_f64;
        let mut has_neg_area_large = false;
        while p != 0 {
            let mut area2 = 0.0_f64;
            let x0 = self.crumbs[p].x;
            let y0 = self.crumbs[p].y;
            let r = self.crumbs[p].reg_idx;
            let mut cx = x0;
            let mut cy = y0;
            let mut last = p;
            while self.crumbs[p].next != 0 && self.crumbs[self.crumbs[p].next].reg_idx == r {
                let nx = self.crumbs[p].next;
                let nx_x = self.crumbs[nx].x;
                let nx_y = self.crumbs[nx].y;
                area2 += (cy * nx_x - cx * nx_y) as f64;
                cx = nx_x;
                cy = nx_y;
                p = nx;
                last = nx;
            }
            let area = -(((cy * x0 - cx * y0) as f64 + area2) * 0.5);
            sum_area += area;
            let col_uc = vi.regions[r as usize].color;
            let af = area as f32;
            for c in 0..4 {
                out[c] += af * (col_uc.d[c] as f32 * INV_255_F32);
            }
            if area < 0.0 && vi.regions[r as usize].node_indices.len() > 4 {
                has_neg_area_large = true;
            }
            p = self.crumbs[last].next;
        }
        if has_neg_area_large || (sum_area - 1.0).abs() > GM_AREA_CONSERVATION_TOL {
            self.grid[cell].head = 0;
            let uc = *img.get(px, py);
            for c in 0..4 {
                out[c] = uc.d[c] as f32 * INV_255_F32;
            }
            self.rendered[cell] = out;
            return -1.0;
        }
        self.rendered[cell] = out;
        sum_area
    }

    fn compute_partial_gradients(
        px: f32,
        py: f32,
        a: Vec2<f64>,
        b: Vec2<f64>,
        axis: usize,
    ) -> ([f64; 2], [f64; 2]) {
        let av = [a.x, a.y];
        let bv = [b.x, b.y];
        let o = if axis == 0 { 1 } else { 0 };
        let d_other = av[o] - bv[o];
        if d_other.abs() < 1e-15 {
            return ([0.0, 0.0], [0.0, 0.0]);
        }
        let d_axis = av[axis] - bv[axis];
        let p_coord = if o == 0 { px } else { py } as f64;
        let t = (p_coord - bv[o]) / d_other;
        let s = -(d_axis / d_other);
        let mut da = [0.0; 2];
        let mut db = [0.0; 2];
        da[axis] = t;
        da[o] = s * t;
        db[axis] = 1.0 - t;
        db[o] = s * (1.0 - t);
        (da, db)
    }

    fn find_pixel_gradient(
        &mut self,
        vi: &VectorImage,
        img: &Array2<Color4<u8>>,
        grad: &mut [f64],
        px: usize,
        py: usize,
        recompute_color: bool,
    ) {
        if recompute_color {
            self.compute_pixel_color(vi, img, px, py);
        }
        let cell = py * self.w + px;
        let mut cur = self.grid[cell].head;
        if cur == 0 {
            return;
        }
        let uc = *img.get(px, py);
        let out = self.rendered[cell];
        let mut err = [0.0_f32; 4];
        for c in 0..4 {
            err[c] = out[c] - uc.d[c] as f32 * INV_255_F32;
        }

        let mut cur_reg = -1i32;
        let mut n_elem = 0usize;
        let mut d_e = 0.0_f64;
        let mut reg_first = cur;

        while cur != 0 {
            let bc = self.crumbs[cur];
            let r = bc.reg_idx;
            if r != cur_reg {
                cur_reg = r;
                reg_first = cur;
                n_elem = vi.regions[r as usize].node_indices.len();
                let col_uc = vi.regions[r as usize].color;
                let c0 = col_uc.d[0] as f32 * INV_255_F32;
                let c1 = col_uc.d[1] as f32 * INV_255_F32;
                let c2 = col_uc.d[2] as f32 * INV_255_F32;
                let c3 = col_uc.d[3] as f32 * INV_255_F32;
                d_e =
                    (c0 * err[0] + 0.0_f32 + c1 * err[1] + c2 * err[2] + c3 * err[3]) as f64 * 0.5;
            }
            let nxt_id = if bc.next != 0 && self.crumbs[bc.next].reg_idx == r {
                bc.next
            } else {
                reg_first
            };
            let nbc = self.crumbs[nxt_id];
            let node_ids = &vi.regions[r as usize].node_indices;

            if bc.elem_idx >= 0 {
                let ei = if (bc.flags & 0x10) != 0 {
                    (bc.elem_idx as usize + 1) % n_elem
                } else {
                    bc.elem_idx as usize
                };
                if (bc.flags & 1) != 0 {
                    let ni_a = node_ids[ei];
                    let ni_b = node_ids[(ei + 1) % n_elem];
                    let p_a = vi.nodes[ni_a].pos;
                    let p_b = vi.nodes[ni_b].pos;
                    let (axis, w_f) =
                        if ((bc.flags & 0x80) == 0 && p_a.x != p_b.x) || p_a.y == p_b.y {
                            (1, -nbc.x)
                        } else {
                            (0, nbc.y)
                        };
                    let (da, db) = Self::compute_partial_gradients(bc.x, bc.y, p_a, p_b, axis);
                    let sc = w_f as f64 * d_e;
                    grad[ni_a * 2] += da[0] * sc;
                    grad[ni_a * 2 + 1] += da[1] * sc;
                    grad[ni_b * 2] += sc * db[0];
                    grad[ni_b * 2 + 1] += sc * db[1];
                } else {
                    let ni = node_ids[ei];
                    grad[ni * 2] += nbc.y as f64 * d_e;
                    grad[ni * 2 + 1] += (-nbc.x) as f64 * d_e;
                }
            }
            if nbc.elem_idx >= 0 {
                let ei = if (nbc.flags & 0x10) != 0 {
                    (nbc.elem_idx as usize + 1) % n_elem
                } else {
                    nbc.elem_idx as usize
                };
                if (nbc.flags & 1) != 0 {
                    let ni_a = node_ids[ei];
                    let ni_b = node_ids[(ei + 1) % n_elem];
                    let p_a = vi.nodes[ni_a].pos;
                    let p_b = vi.nodes[ni_b].pos;
                    let (axis, w_f) =
                        if ((nbc.flags & 0x80) == 0 && p_a.x != p_b.x) || p_a.y == p_b.y {
                            (1, bc.x)
                        } else {
                            (0, -bc.y)
                        };
                    let (da, db) = Self::compute_partial_gradients(nbc.x, nbc.y, p_a, p_b, axis);
                    let sc = w_f as f64 * d_e;
                    grad[ni_a * 2] += da[0] * sc;
                    grad[ni_a * 2 + 1] += da[1] * sc;
                    grad[ni_b * 2] += sc * db[0];
                    grad[ni_b * 2 + 1] += sc * db[1];
                } else {
                    let ni = node_ids[ei];
                    grad[ni * 2] += (-bc.y) as f64 * d_e;
                    grad[ni * 2 + 1] += bc.x as f64 * d_e;
                }
            }
            cur = bc.next;
        }
    }

    pub fn find_potential_exact(
        &mut self,
        vi: &VectorImage,
        img: &Array2<Color4<u8>>,
        seg_map: Option<&PixelMap>,
    ) -> f64 {
        self.build(vi, img, seg_map);
        let w = self.w;
        if w == 0 {
            return 0.0;
        }
        let need_close = !self.cells_closed;
        let active = std::mem::take(&mut self.active_cells);
        let img_data = img.data();
        let mut total = self.total_sse;
        for &(x, y, cell) in &active {
            if self.grid[cell].head != 0 {
                if need_close {
                    self.close_pixel(vi, x as i32, y as i32);
                }
                self.compute_pixel_color(vi, img, x, y);
                let new_e = Self::pixel_err_sq(self.rendered[cell], img_data[cell]);
                total += new_e - self.cell_sse[cell];
                self.cell_sse[cell] = new_e;
            }
        }
        self.total_sse = total;
        self.active_cells = active;
        self.cells_closed = true;
        total * 0.5
    }

    pub fn find_gradient_exact(
        &mut self,
        vi: &VectorImage,
        img: &Array2<Color4<u8>>,
        seg_map: Option<&PixelMap>,
        grad: &mut [f64],
    ) {
        self.build(vi, img, seg_map);
        let w = self.w;
        if w == 0 {
            return;
        }
        let need_close = !self.cells_closed;
        let active = std::mem::take(&mut self.active_cells);
        for &(x, y, cell) in &active {
            if self.grid[cell].head != 0 {
                if need_close {
                    self.close_pixel(vi, x as i32, y as i32);
                }
                self.find_pixel_gradient(vi, img, grad, x, y, need_close);
            }
        }
        self.active_cells = active;
        self.cells_closed = true;
    }
}
