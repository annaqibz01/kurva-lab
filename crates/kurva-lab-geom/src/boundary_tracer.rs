//! Exact grid-corner boundary tracer matching `boundary_tracer.cpp`.
//!
//! Includes:
//! - Border-first node numbering (left, right, top, bottom, then interior)
//! - CW tracing keeping `region_id` on the right side of each directed edge
//! - Pattern-based redundant node removal (`kCompiledPatterns[6]`) when `!is_anti_aliased`
//! - Perimeter non-corner node removal
//! - Neighbor lists and `parent_region` / `children` / `is_hole` hierarchy

use kurva_lab_core::{Array2, ContourElement, Node, PixelSegmentation, Region, Vec2, VectorImage};

struct CompiledPattern {
    length: i32,
    pattern_bits: u32,
    keep_mask_bits: u32,
}

/// Exact 6 compiled patterns from `engine_project.dll` (`RVA 0x090020`).
const COMPILED_PATTERNS: [CompiledPattern; 6] = [
    CompiledPattern {
        length: 5,
        pattern_bits: 0x0000,
        keep_mask_bits: 0x0021,
    },
    CompiledPattern {
        length: 9,
        pattern_bits: 0x00aa,
        keep_mask_bits: 0x0249,
    },
    CompiledPattern {
        length: 9,
        pattern_bits: 0x0092,
        keep_mask_bits: 0x0249,
    },
    CompiledPattern {
        length: 13,
        pattern_bits: 0x1111,
        keep_mask_bits: 0x2121,
    },
    CompiledPattern {
        length: 10,
        pattern_bits: 0x0084,
        keep_mask_bits: 0x0421,
    },
    CompiledPattern {
        length: 10,
        pattern_bits: 0x014a,
        keep_mask_bits: 0x0421,
    },
];

fn match_compiled_pattern(x_bits: u32, y_bits: u32, run_len: i32) -> Option<(i32, u32)> {
    for pat in &COMPILED_PATTERNS {
        if pat.length <= run_len {
            let m = (1u32 << (pat.length & 31)) - 1;
            if (y_bits & m) == pat.pattern_bits || (x_bits & m) == pat.pattern_bits {
                return Some((pat.length, pat.keep_mask_bits));
            }
        }
    }
    None
}

struct Tracer {
    seg_map: Array2<i32>,
    w: usize,
    h: usize,
    node_grid: Array2<i32>,
    tmp_nodes: Vec<Node>,
}

impl Tracer {
    fn new(pseg: &PixelSegmentation) -> Self {
        let w = pseg.seg_map.width();
        let h = pseg.seg_map.height();
        Self {
            seg_map: pseg.seg_map.map.clone(),
            w,
            h,
            node_grid: Array2::from_val(w + 1, h + 1, -1),
            tmp_nodes: Vec::new(),
        }
    }

    #[inline]
    fn pixel_at(&self, px: i32, py: i32) -> i32 {
        if px < 0 || px >= self.w as i32 || py < 0 || py >= self.h as i32 {
            -1
        } else {
            *self.seg_map.get(px as usize, py as usize)
        }
    }

    fn get_or_add_node(&mut self, gx: usize, gy: usize) -> usize {
        let existing = *self.node_grid.get(gx, gy);
        if existing >= 0 {
            return existing as usize;
        }
        let id = self.tmp_nodes.len();
        let mut nd = Node::new();
        nd.pos = Vec2::new(gx as f64, gy as f64);
        nd.init_pos = nd.pos;
        if (gx == 0 || gx == self.w) && (gy == 0 || gy == self.h) {
            nd.node_type = 3;
        }
        self.tmp_nodes.push(nd);
        *self.node_grid.get_mut(gx, gy) = id as i32;
        id
    }

    fn mark_if_junction(&mut self, gx: usize, gy: usize) {
        let id = self.get_or_add_node(gx, gy);
        let p = [
            if gx > 0 && gy > 0 {
                self.pixel_at(gx as i32 - 1, gy as i32 - 1)
            } else {
                -1
            },
            if gx < self.w && gy > 0 {
                self.pixel_at(gx as i32, gy as i32 - 1)
            } else {
                -1
            },
            if gx > 0 && gy < self.h {
                self.pixel_at(gx as i32 - 1, gy as i32)
            } else {
                -1
            },
            if gx < self.w && gy < self.h {
                self.pixel_at(gx as i32, gy as i32)
            } else {
                -1
            },
        ];
        let mut distinct = 0;
        for a in 0..4 {
            if !p[..a].contains(&p[a]) {
                distinct += 1;
            }
        }
        if distinct >= 3 {
            self.tmp_nodes[id].node_type = 3;
        }
    }

    fn enumerate_boundary_nodes(&mut self) {
        let w = self.w;
        let h = self.h;
        if w == 0 || h == 0 {
            return;
        }
        for gy in 0..=h {
            self.mark_if_junction(0, gy);
        }
        for gy in 0..=h {
            self.mark_if_junction(w, gy);
        }
        for gx in 1..w {
            self.mark_if_junction(gx, 0);
        }
        for gx in 1..w {
            self.mark_if_junction(gx, h);
        }
        for gy in 1..h {
            for gx in 1..w {
                let p_tl = *self.seg_map.get(gx - 1, gy - 1);
                let p_tr = *self.seg_map.get(gx, gy - 1);
                let p_bl = *self.seg_map.get(gx - 1, gy);
                let p_br = *self.seg_map.get(gx, gy);
                if p_tl != p_tr || p_tl != p_bl || p_tl != p_br {
                    self.mark_if_junction(gx, gy);
                }
            }
        }
    }

    fn right_pixel(&self, gx: i32, gy: i32, d: i32) -> i32 {
        match d {
            0 => self.pixel_at(gx, gy),
            1 => self.pixel_at(gx - 1, gy),
            2 => self.pixel_at(gx - 1, gy - 1),
            3 => self.pixel_at(gx, gy - 1),
            _ => -1,
        }
    }

    fn left_pixel(&self, gx: i32, gy: i32, d: i32) -> i32 {
        match d {
            0 => self.pixel_at(gx, gy - 1),
            1 => self.pixel_at(gx, gy),
            2 => self.pixel_at(gx - 1, gy),
            3 => self.pixel_at(gx - 1, gy - 1),
            _ => -1,
        }
    }

    fn trace_region(
        &mut self,
        region_id: i32,
        start_x: i32,
        start_y: i32,
    ) -> (Vec<usize>, Vec<ContourElement>) {
        const DX: [i32; 4] = [1, 0, -1, 0];
        const DY: [i32; 4] = [0, 1, 0, -1];
        let mut gx = start_x;
        let mut gy = start_y;
        let mut dir = 0i32;
        let mut node_indices = Vec::new();
        let mut elems = Vec::new();
        let max_steps = 4 * (self.w + 1) * (self.h + 1) + 16;

        for _ in 0..max_steps {
            let nid = self.get_or_add_node(gx as usize, gy as usize);
            let nb_reg = self.left_pixel(gx, gy, dir);
            node_indices.push(nid);
            elems.push(ContourElement {
                neighbor_region: nb_reg,
                step_length: 1,
                flags: 0,
            });
            self.tmp_nodes[nid].ref_count += 1;

            gx += DX[dir as usize];
            gy += DY[dir as usize];

            let candidates = [(dir + 1) & 3, dir, (dir + 3) & 3, (dir + 2) & 3];
            let next_dir = candidates.into_iter().find(|&nd| {
                self.right_pixel(gx, gy, nd) == region_id
                    && self.left_pixel(gx, gy, nd) != region_id
            });
            let Some(nd) = next_dir else { break };
            dir = nd;
            if gx == start_x && gy == start_y && dir == 0 {
                break;
            }
        }
        (node_indices, elems)
    }

    fn remove_redundant_nodes(&mut self, vi: &mut VectorImage, is_aa: bool) {
        let perim_count = 2 * (self.w + self.h);
        let limit = perim_count.min(self.tmp_nodes.len());
        for i in 0..limit {
            if self.tmp_nodes[i].node_type != 3 {
                self.tmp_nodes[i].flags |= 0x40;
            }
            self.tmp_nodes[i].flags |= 0x80;
        }

        if !is_aa {
            for reg in &vi.regions {
                let n = reg.node_indices.len();
                if n < 20 {
                    continue;
                }
                let mut run_len = 0i32;
                let mut last_dx = 0i32;
                let mut last_dy = 0i32;
                let mut x_bits = 0u32;
                let mut y_bits = 0u32;

                for t in 1..=(n + 30) {
                    let i = reg.node_indices[(t - 1) % n];
                    let j = reg.node_indices[t % n];
                    if (self.tmp_nodes[i].flags & 0x40) != 0
                        || (self.tmp_nodes[j].flags & 0x80) != 0
                        || self.tmp_nodes[i].node_type == 3
                        || self.tmp_nodes[j].node_type == 3
                    {
                        run_len = 0;
                        x_bits = 0;
                        y_bits = 0;
                        last_dx = 0;
                        last_dy = 0;
                        continue;
                    }
                    if t > 30 {
                        self.tmp_nodes[i].flags |= 0x80;
                    }
                    let dx = (self.tmp_nodes[i].pos.x - self.tmp_nodes[j].pos.x).round() as i32;
                    let dy = (self.tmp_nodes[i].pos.y - self.tmp_nodes[j].pos.y).round() as i32;

                    if dx != 0 && last_dx != 0 && dx != last_dx {
                        run_len = 1;
                        x_bits = 1;
                        y_bits = u32::from(dy != 0);
                        last_dx = dx;
                        if dy != 0 {
                            last_dy = dy;
                        }
                        continue;
                    } else if dy != 0 && last_dy != 0 && dy != last_dy {
                        run_len = 1;
                        y_bits = 1;
                        x_bits = u32::from(dx != 0);
                        last_dy = dy;
                        if dx != 0 {
                            last_dx = dx;
                        }
                        continue;
                    } else {
                        x_bits = (x_bits << 1) | u32::from(dx != 0);
                        y_bits = (y_bits << 1) | u32::from(dy != 0);
                        run_len += 1;
                        if dx != 0 {
                            last_dx = dx;
                        }
                        if dy != 0 {
                            last_dy = dy;
                        }
                    }

                    if run_len > 4 {
                        let eff_len = if run_len == 32 { 31 } else { run_len };
                        if let Some((len, keep_mask)) =
                            match_compiled_pattern(x_bits, y_bits, eff_len)
                        {
                            for m in 0..=len {
                                if ((keep_mask >> m) & 1) == 0 {
                                    let nid = reg.node_indices[(t + n - m as usize) % n];
                                    self.tmp_nodes[nid].flags |= 0xc0;
                                }
                            }
                            run_len = 0;
                            x_bits = 0;
                            y_bits = 0;
                            last_dx = 0;
                            last_dy = 0;
                        }
                    }
                }
            }
        }

        for reg in &mut vi.regions {
            let n = reg.node_indices.len();
            if n < 3 {
                continue;
            }
            let mut keep_n = Vec::with_capacity(n);
            let mut keep_e = Vec::with_capacity(n);
            let mut prev_kept = 0usize;
            for k in 0..n {
                let nid = reg.node_indices[k];
                if (self.tmp_nodes[nid].flags & 0x40) == 0 {
                    let mut ce = reg.contour_elements[k].clone();
                    ce.step_length = (k - prev_kept) as i32;
                    prev_kept = k;
                    keep_n.push(nid);
                    keep_e.push(ce);
                } else {
                    self.tmp_nodes[nid].ref_count -= 1;
                }
            }
            if keep_n.len() >= 3 {
                keep_e[0].step_length = (n - prev_kept) as i32;
                reg.node_indices = keep_n;
                reg.contour_elements = keep_e;
            }
        }
    }

    fn finalize(&self, vi: &mut VectorImage) {
        vi.width = self.w;
        vi.height = self.h;

        let mut is_used = vec![false; self.tmp_nodes.len()];
        for reg in &vi.regions {
            for &nid in &reg.node_indices {
                is_used[nid] = true;
            }
        }
        let mut remap = vec![usize::MAX; self.tmp_nodes.len()];
        let mut used_nodes = Vec::new();
        for (i, node) in self.tmp_nodes.iter().enumerate() {
            if is_used[i] {
                remap[i] = used_nodes.len();
                used_nodes.push(node.clone());
            }
        }
        for reg in &mut vi.regions {
            for nid in &mut reg.node_indices {
                *nid = remap[*nid];
            }
        }
        vi.nodes = used_nodes;

        let n_reg = vi.regions.len();
        let mut nbs = vec![Vec::new(); n_reg];
        for (r, reg) in vi.regions.iter_mut().enumerate() {
            let mut seen = Vec::new();
            for ce in &reg.contour_elements {
                let nb = ce.neighbor_region;
                if nb >= 0 && (nb as usize) < n_reg && nb as usize != r && !seen.contains(&nb) {
                    seen.push(nb);
                }
            }
            reg.neighbors = seen.clone();
            nbs[r] = seen;
        }

        vi.update_all_areas();
        for reg in &mut vi.regions {
            reg.parent_region = -1;
            reg.children.clear();
            reg.is_hole = false;
        }
        for r in 0..n_reg {
            let touches_border = vi.regions[r]
                .contour_elements
                .iter()
                .any(|ce| ce.neighbor_region < 0);
            if !touches_border && nbs[r].len() == 1 {
                let par = nbs[r][0] as usize;
                if par != r && vi.regions[par].area.abs() > vi.regions[r].area.abs() {
                    vi.regions[r].parent_region = par as i32;
                    vi.regions[par].children.push(r);
                    vi.regions[r].is_hole = true;
                }
            }
        }

        // Initialize margin flags matching `initializeMarginNodes(1.1)`.
        let wf = self.w as f64;
        let hf = self.h as f64;
        for nd in &mut vi.nodes {
            let on_edge = nd.init_pos.x <= 0.0
                || nd.init_pos.x >= wf
                || nd.init_pos.y <= 0.0
                || nd.init_pos.y >= hf;
            let in_margin = !on_edge
                && (nd.init_pos.x < 1.1
                    || nd.init_pos.x > wf - 1.1
                    || nd.init_pos.y < 1.1
                    || nd.init_pos.y > hf - 1.1);
            if on_edge {
                nd.flags |= 0x02;
            }
            if in_margin {
                nd.flags |= 0x04;
            }
        }
    }
}

/// Traces all regions in `pseg` using exact border-first numbering, pattern removal, and hole nesting.
pub fn trace_boundaries_ex(pseg: &PixelSegmentation, is_aa: bool) -> VectorImage {
    let mut vi = VectorImage::default();
    let w = pseg.seg_map.width();
    let h = pseg.seg_map.height();
    vi.width = w;
    vi.height = h;
    if w == 0 || h == 0 || pseg.segments.is_empty() {
        return vi;
    }

    let mut tracer = Tracer::new(pseg);
    tracer.enumerate_boundary_nodes();

    let n_reg = pseg.segments.len();
    let mut start_x = vec![-1i32; n_reg];
    let mut start_y = vec![-1i32; n_reg];
    for y in 0..h {
        for x in 0..w {
            let sid = *pseg.seg_map.map.get(x, y);
            if sid >= 0 && (sid as usize) < n_reg && start_x[sid as usize] < 0 {
                start_x[sid as usize] = x as i32;
                start_y[sid as usize] = y as i32;
            }
        }
    }

    vi.regions = (0..n_reg)
        .map(|r| {
            let seg = &pseg.segments[r];
            let color = if seg.palette_idx >= 0 && (seg.palette_idx as usize) < pseg.palette.len() {
                pseg.palette.get_color_u8(seg.palette_idx as usize)
            } else {
                seg.mean_color.to_u8()
            };
            let (node_indices, contour_elements) = if start_x[r] >= 0 {
                tracer.trace_region(r as i32, start_x[r], start_y[r])
            } else {
                (Vec::new(), Vec::new())
            };
            Region {
                id: r,
                area: 0.0,
                palette_idx: seg.palette_idx,
                color,
                node_indices,
                contour_elements,
                neighbors: Vec::new(),
                parent_region: -1,
                children: Vec::new(),
                curve_refs: Vec::new(),
                is_hole: false,
                is_shadowing: false,
            }
        })
        .collect();

    tracer.remove_redundant_nodes(&mut vi, is_aa);
    tracer.finalize(&mut vi);
    vi
}

/// Convenience wrapper preserving the previous signature (`is_aa = false`).
pub fn trace_boundaries(pseg: &PixelSegmentation) -> VectorImage {
    trace_boundaries_ex(pseg, false)
}
