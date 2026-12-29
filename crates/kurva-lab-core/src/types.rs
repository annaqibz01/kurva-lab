//! Shared image, palette, segmentation, and vector-image data structures.
//!
//! Matches `data_structures.hpp` from `vector-machine-re`.

use std::collections::{BTreeMap, BTreeSet};

use crate::linalg::CubicBezier2;
use crate::math::{Array2, Color4, Vec2};

/// 4-connected neighbor offsets matching `neighbors4_{i,j}` in `vector-machine-re`.
pub const NEIGHBORS4_I: [i32; 4] = [1, 0, -1, 0];
pub const NEIGHBORS4_J: [i32; 4] = [0, 1, 0, -1];

/// 8-connected neighbor offsets matching `neighbors8_{i,j}`.
pub const NEIGHBORS8_I: [i32; 8] = [1, 1, 0, -1, -1, -1, 0, 1];
pub const NEIGHBORS8_J: [i32; 8] = [0, 1, 1, 1, 0, -1, -1, -1];

#[derive(Debug, Clone, Default)]
pub struct Palette {
    pub colors: Vec<Color4<f32>>,
    pub color_to_idx: BTreeMap<u32, usize>,
    pub max_size: usize,
}

impl Palette {
    pub fn reset(&mut self, n: usize) {
        self.colors.clear();
        self.colors.resize(n, Color4::new(0.0, 0.0, 0.0, 0.0));
        self.color_to_idx.clear();
        self.max_size = n;
    }

    pub fn clear(&mut self) {
        self.colors.clear();
        self.color_to_idx.clear();
        self.max_size = 0;
    }

    pub fn len(&self) -> usize {
        self.colors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }

    pub fn set_color_f32(&mut self, idx: usize, c: Color4<f32>) {
        self.colors[idx] = c;
        let key = c.to_u8().pack_le();
        self.color_to_idx.insert(key, idx);
    }

    pub fn set_color_u8(&mut self, idx: usize, c: Color4<u8>) {
        self.colors[idx] = c.to_f32();
        self.color_to_idx.insert(c.pack_le(), idx);
    }

    pub fn get_color_u8(&self, idx: usize) -> Color4<u8> {
        self.colors[idx].to_u8()
    }

    pub fn find_closest_color_index(&self, c: Color4<f32>) -> (usize, f64) {
        let target = crate::oklab::bgra_f32_to_oklaba_f32(c);
        let mut best_idx = 0;
        let mut best_d2 = f64::MAX;
        for (i, &p) in self.colors.iter().enumerate() {
            let d2 =
                crate::oklab::oklaba_dist_sq_f32(target, crate::oklab::bgra_f32_to_oklaba_f32(p))
                    as f64;
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = i;
            }
        }
        (best_idx, best_d2)
    }

    pub fn add_or_get_index(&mut self, c: Color4<u8>) -> usize {
        let key = c.pack_le();
        if let Some(&idx) = self.color_to_idx.get(&key) {
            return idx;
        }
        let idx = self.colors.len();
        self.colors.push(c.to_f32());
        self.color_to_idx.insert(key, idx);
        idx
    }

    pub fn rebuild_map(&mut self) {
        self.color_to_idx.clear();
        for (i, &c) in self.colors.iter().enumerate() {
            self.color_to_idx.insert(c.to_u8().pack_le(), i);
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PixelMap {
    pub map: Array2<i32>,
    pub num_ids: usize,
}

impl PixelMap {
    pub fn set_size(&mut self, w: usize, h: usize) {
        self.map.reset(w, h);
        self.num_ids = 0;
    }

    pub fn width(&self) -> usize {
        self.map.width()
    }
    pub fn height(&self) -> usize {
        self.map.height()
    }

    pub fn fill(&mut self, val: i32) {
        self.map.fill(val);
    }

    pub fn renumber(&mut self) -> (Vec<i32>, Vec<i32>) {
        let max_id = self.map.data().iter().copied().max().unwrap_or(-1);
        if max_id < 0 {
            self.num_ids = 0;
            return (Vec::new(), Vec::new());
        }
        let mut old_to_new = vec![-1i32; (max_id + 1) as usize];
        let mut new_to_old = Vec::new();
        for v in self.map.data_mut() {
            if *v < 0 {
                continue;
            }
            let u = *v as usize;
            if old_to_new[u] < 0 {
                old_to_new[u] = new_to_old.len() as i32;
                new_to_old.push(*v);
            }
            *v = old_to_new[u];
        }
        self.num_ids = new_to_old.len();
        (old_to_new, new_to_old)
    }
}

#[derive(Debug, Clone, Default)]
pub struct ContourElement {
    pub neighbor_region: i32,
    pub step_length: i32,
    pub flags: i32,
}

impl ContourElement {
    pub fn new() -> Self {
        Self {
            neighbor_region: -1,
            step_length: 1,
            flags: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CurveReference {
    pub index: i32,
    /// `0` = line, `1` = forward cubic, `2` = reversed cubic.
    pub curve_type: i32,
    pub neighbor_region: i32,
    pub start_node: i32,
    pub end_node: i32,
    pub start_contour: i32,
    pub end_contour: i32,
}

#[derive(Debug, Clone, Default)]
pub struct Node {
    pub pos: Vec2<f64>,
    pub init_pos: Vec2<f64>,
    pub ref_count: i32,
    pub flags: i32,
    pub node_type: i32,
    pub curve_idx: i32,
    pub state_offset: i32,
    pub iric_idx: i32,
    pub base_sign_offset: f64,
}

impl Node {
    pub fn new() -> Self {
        Self {
            curve_idx: -1,
            state_offset: -1,
            iric_idx: -1,
            ..Self::default()
        }
    }
}

/// Optional 2-stop or 3-stop perceptual gradient fill fitted to a region's raster pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegionGradient {
    Linear {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        c0: Color4<u8>,
        mid: Option<(f64, Color4<u8>)>,
        c1: Color4<u8>,
    },
    Radial {
        cx: f64,
        cy: f64,
        r: f64,
        c0: Color4<u8>,
        mid: Option<(f64, Color4<u8>)>,
        c1: Color4<u8>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct Region {
    pub id: usize,
    pub area: f64,
    pub palette_idx: i32,
    pub color: Color4<u8>,
    pub node_indices: Vec<usize>,
    pub contour_elements: Vec<ContourElement>,
    pub neighbors: Vec<i32>,
    pub parent_region: i32,
    pub children: Vec<usize>,
    pub curve_refs: Vec<CurveReference>,
    pub is_hole: bool,
    pub is_shadowing: bool,
    /// Optional fitted gradient fill (only populated when `--gradients` is enabled).
    pub gradient: Option<RegionGradient>,
}

#[derive(Debug, Clone, Default)]
pub struct VectorImage {
    pub regions: Vec<Region>,
    pub nodes: Vec<Node>,
    pub bezier_curves: Vec<CubicBezier2>,
    pub iric_neighbors: Vec<Vec<usize>>,
    pub state_to_node: Vec<usize>,
    pub image_tags: BTreeSet<String>,
    pub width: usize,
    pub height: usize,
}

impl VectorImage {
    pub fn clear(&mut self) {
        self.regions.clear();
        self.nodes.clear();
        self.bezier_curves.clear();
        self.iric_neighbors.clear();
        self.state_to_node.clear();
        self.image_tags.clear();
        self.width = 0;
        self.height = 0;
    }

    pub fn update_area(&mut self, region_idx: usize) {
        let reg = &self.regions[region_idx];
        let n = reg.node_indices.len();
        if n < 3 {
            self.regions[region_idx].area = 0.0;
            return;
        }
        let mut area = 0.0;
        for i in 0..n {
            let p0 = self.nodes[reg.node_indices[i]].pos;
            let p1 = self.nodes[reg.node_indices[(i + 1) % n]].pos;
            area += p0.x * p1.y - p1.x * p0.y;
        }
        self.regions[region_idx].area = 0.5 * area;
    }

    pub fn update_all_areas(&mut self) {
        for i in 0..self.regions.len() {
            self.update_area(i);
        }
    }

    pub fn clamp_margin_nodes(&mut self, margin: f64) {
        let w = self.width as f64;
        let h = self.height as f64;
        for node in &mut self.nodes {
            if node.pos.x < -margin {
                node.pos.x = -margin;
            } else if node.pos.x > w + margin {
                node.pos.x = w + margin;
            }
            if node.pos.y < -margin {
                node.pos.y = -margin;
            } else if node.pos.y > h + margin {
                node.pos.y = h + margin;
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PixelSegment {
    pub id: usize,
    pub palette_idx: i32,
    pub num_pixels: usize,
    pub mean_color: Color4<f32>,
    pub sum_color: [f64; 4],
    pub x_min: usize,
    pub y_min: usize,
    pub x_max: usize,
    pub y_max: usize,
    pub active: bool,
    pub neighbors: BTreeSet<usize>,
    pub pixels: Vec<usize>,
    pub sse: f64,
}

#[derive(Debug, Clone, Default)]
pub struct PixelSegmentation {
    pub seg_map: PixelMap,
    pub segments: Vec<PixelSegment>,
    pub palette: Palette,
}

#[derive(Debug, Clone, Default)]
pub struct SubPixelSegment {
    pub id: usize,
    pub palette_idx: i32,
    pub num_pixels: usize,
    pub mean_color: Color4<f32>,
    pub area: f64,
    pub is_beach: bool,
    pub is_shadowing: bool,
    pub neighbors: BTreeSet<usize>,
    pub pixels: Vec<usize>,
    pub weights: BTreeMap<usize, f32>,
}

#[derive(Debug, Clone, Default)]
pub struct SubPixelSegmentation {
    pub hard_map: PixelMap,
    pub segments: Vec<SubPixelSegment>,
    pub pixel_owner_count: Array2<i32>,
    pub mixed_pixel_colors: BTreeMap<usize, Color4<f32>>,
    pub pixel_weights: Vec<BTreeMap<usize, f32>>,
}
