//! Exact `SubPixelSegmenter` matching `segmenters.cpp:610-1509`.
//!
//! Includes:
//! - 8- and 24-connected neighborhood rebuilds with median interior color
//! - Exact `computeInteriorCost` (including unclamped `v3` quirk)
//! - Exact `computePixelCost` (`WeightsFinder` + `self_weight_eps` penalties)
//! - Beach splitting (`splitAndMergeBeaches`) and diagonal extrusions
//! - Shadowing segment decision tree (`isProbablyShadowingSegment`)

mod beaches;
mod costs;
mod merge;
mod shadow;
mod shadow_v2;
mod state;

#[cfg(test)]
mod tests;

use kurva_lab_core::{Array2, Color4, INV_255_F32, Palette, PixelSegmentation};

use state::{ExactSubPixelState, SubSeg};

pub(super) const NEIGHBORS24_I: [i32; 24] = [
    1, 0, -1, 0, -1, 1, -1, 1, -2, -2, -2, -2, -2, 2, 2, 2, 2, 2, -1, 0, 1, -1, 0, 1,
];
pub(super) const NEIGHBORS24_J: [i32; 24] = [
    0, 1, 0, -1, 1, -1, -1, 1, -2, -1, 0, 1, 2, -2, -1, 0, 1, 2, -2, -2, -2, 2, 2, 2,
];

#[derive(Debug, Clone)]
pub struct SubPixelSegmenterParams {
    pub lambda_f: f64,
    pub beach_lambda_f: f64,
    pub color_cluster_margin: f64,
    pub use_connected_24_iter: bool,
    pub max_iter: usize,
    pub self_weight_eps: f64,
    pub self_weight_penalty_low: f64,
    pub self_weight_penalty_high: f64,
    /// When `true`, uses clean-room `clean_v2` M3 halo collinearity rule instead of legacy tree.
    pub use_clean_v2_shadow: bool,
}

impl Default for SubPixelSegmenterParams {
    fn default() -> Self {
        Self {
            lambda_f: 0.1,
            beach_lambda_f: 1e-5,
            color_cluster_margin: 0.1,
            use_connected_24_iter: false,
            max_iter: 20,
            self_weight_eps: 0.1,
            self_weight_penalty_low: 0.01,
            self_weight_penalty_high: 1.0,
            use_clean_v2_shadow: false,
        }
    }
}

/// Runs the exact `SubPixelSegmenter::execute()` pipeline matching `segmenters.cpp:1439-1509`.
pub fn run_subpixel_segmentation(
    pseg: &mut PixelSegmentation,
    img: &Array2<Color4<u8>>,
    pal: &mut Palette,
    params: &SubPixelSegmenterParams,
    use_fixed_palette: bool,
    seg_flag_0c: bool,
) {
    let w = pseg.seg_map.width();
    let h = pseg.seg_map.height();
    let map = pseg.seg_map.map.data().to_vec();
    let max_id = map.iter().copied().max().unwrap_or(-1);
    let sz = (max_id + 1).max(0) as usize;

    let mut st = ExactSubPixelState {
        w,
        h,
        max_id,
        map,
        redir: (0..sz as i32).collect(),
        redir_dirty: false,
        segs: vec![SubSeg::default(); sz],
        pixel_costs: Vec::new(),
        use_pal_indices: false,
        use_24: false,
        self_weight_eps: params.self_weight_eps as f32,
        self_weight_pen_low: params.self_weight_penalty_low as f32,
        self_weight_pen_high: params.self_weight_penalty_high as f32,
        lambda_f: params.lambda_f as f32,
        beach_lambda_f: params.beach_lambda_f as f32,
        use_connected_24_iter: params.use_connected_24_iter,
        max_iter: params.max_iter,
    };

    st.execute_core(img, pal);
    if use_fixed_palette {
        if seg_flag_0c {
            st.snap_colors_to_palette(pal, 0);
            st.flatten_to(pseg, pal);
            st.w = pseg.seg_map.width();
            st.h = pseg.seg_map.height();
            st.max_id = pseg.segments.len() as i32 - 1;
            st.map = pseg.seg_map.map.data().to_vec();
            let n = (st.max_id + 1).max(0) as usize;
            st.redir = (0..n as i32).collect();
            st.redir_dirty = false;
            st.segs = pseg
                .segments
                .iter()
                .map(|ps| SubSeg {
                    palette_idx: ps.palette_idx,
                    mean_color_f: ps.mean_color.d,
                    ..SubSeg::default()
                })
                .collect();
            st.rebuild_subpixel_segments(img, pal, false, true);
            if params.use_clean_v2_shadow {
                st.flag_shadow_segments_v2();
            } else {
                st.flag_shadow_segments();
            }
            st.split_and_merge_flagged(img, pal);
        }
        st.snap_colors_to_palette(pal, 0);
    } else if seg_flag_0c {
        if params.use_clean_v2_shadow {
            st.flag_shadow_segments_v2();
        } else {
            st.flag_shadow_segments();
        }
        st.split_and_merge_flagged(img, pal);
    }
    st.flatten_to(pseg, pal);
}
