//! Pixel segmentation initializers (palette nearest-center and Oklab quadtree).

use kurva_lab_core::{Array2, Color4, Palette, PixelSegmentation, oklab};

use super::state::ExactSegState;
use super::{OKLAB_VAR_SCALE, preconvert_image_colors};

/// Initializes `PixelSegmentation` from the closest palette index for each pixel in Oklab space.
pub fn init_pixel_segmentation(img: &Array2<Color4<u8>>, pal: &Palette) -> PixelSegmentation {
    let (w, h) = (img.width(), img.height());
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

struct QuadtreeCtx<'a> {
    colors: &'a [[f32; 4]],
    w: i32,
    h: i32,
    map: &'a mut [i32],
    next_id: i32,
    var_thresh: f64,
}

impl QuadtreeCtx<'_> {
    fn set_id(&mut self, x0: i32, y0: i32, sz: i32) {
        let id = self.next_id;
        for y in y0..(y0 + sz) {
            for x in x0..(x0 + sz) {
                if x >= 0 && x < self.w && y >= 0 && y < self.h {
                    self.map[x as usize + y as usize * self.w as usize] = id;
                }
            }
        }
        self.next_id += 1;
    }

    fn compute_var(
        &mut self,
        x0: i32,
        y0: i32,
        sz: i32,
        is_root: bool,
    ) -> ([f64; 4], [f64; 4], usize, f64) {
        if x0 < 0 || x0 >= self.w || y0 < 0 || y0 >= self.h {
            return ([0.0; 4], [0.0; 4], 0, 0.0);
        }
        if sz == 1 {
            let p = self.colors[x0 as usize + y0 as usize * self.w as usize];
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
            let (cs, cs2, cc, cv) = self.compute_var(cx[q], cy[q], half, false);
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
        if var <= self.var_thresh {
            if is_root {
                self.set_id(x0, y0, sz);
            }
        } else {
            for q in 0..4 {
                if child_var[q] <= self.var_thresh {
                    self.set_id(cx[q], cy[q], half);
                }
            }
        }
        (s, s2, cnt, var)
    }
}

/// Quadtree pre-segmentation initializer using perceptual Oklab variance.
pub fn init_pixel_segmentation_quadtree(
    img: &Array2<Color4<u8>>,
    pal: &Palette,
    lambda_pre: f64,
) -> PixelSegmentation {
    let (w, h) = (img.width(), img.height());
    let mut seg = PixelSegmentation::default();
    seg.seg_map.set_size(w, h);
    seg.seg_map.fill(-1);
    seg.palette = pal.clone();
    if w == 0 || h == 0 {
        return seg;
    }

    let colors = preconvert_image_colors(img);
    let mut ctx = QuadtreeCtx {
        colors: &colors,
        w: w as i32,
        h: h as i32,
        map: seg.seg_map.map.data_mut(),
        next_id: (w * h) as i32,
        var_thresh: lambda_pre / OKLAB_VAR_SCALE,
    };

    let mut by = 0usize;
    while by < h {
        let mut bx = 0usize;
        while bx < w {
            let _ = ctx.compute_var(bx as i32, by as i32, 16, true);
            bx += 16;
        }
        by += 16;
    }
    for (k, v) in seg.seg_map.map.data_mut().iter_mut().enumerate() {
        if *v < 0 {
            *v = k as i32;
        }
    }
    let mut st = ExactSegState::from_segmentation(&seg);
    st.update_statistics(&colors);
    st.write_back(&mut seg);
    seg
}
