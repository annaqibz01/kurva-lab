//! Vectorization settings, optimizer config, exporter config, and global penalty tables.
//!
//! Matches `settings.hpp` / `settings.cpp` from `vector-machine-re`.

use crate::math::VmColor;

pub const K_LENGTH_PENALTY_WEIGHTS_MAX: [f64; 3] = [40.0, 40.0, 40.0];
pub const K_LENGTH_PENALTY_WEIGHTS_MIN: [f64; 3] = [0.5, 0.5, 0.5];
pub const K_LENGTH_PENALTY_WEIGHTS_MAX_AA: [f64; 3] = [10.0, 1.0, 1.0];
pub const K_LENGTH_PENALTY_WEIGHTS_MIN_AA: [f64; 3] = [0.25, 0.05, 0.005];
pub const K_PRIOR_STRENGTHS_MAX: [f64; 3] = [20.0, 20.0, 20.0];
pub const K_PRIOR_STRENGTHS_MIN: [f64; 3] = [0.05, 0.01, 0.45];
pub const K_PRIOR_STRENGTHS_MAX_AA: [f64; 3] = [10.0, 10.0, 10.0];
pub const K_PRIOR_STRENGTHS_MIN_AA: [f64; 3] = [0.05, 0.01, 0.45];

pub const IMG_CAT_PHOTO: i32 = 0;
pub const IMG_CAT_LOGO_AA: i32 = 1;
pub const IMG_CAT_LOGO: i32 = 2;

pub const DETAIL_HIGH: i32 = 0;
pub const DETAIL_MEDIUM: i32 = 1;
pub const DETAIL_LOW: i32 = 2;

pub const PAL_MODE_UNLIMITED: i32 = 0;
pub const PAL_MODE_FIXED: i32 = 1;
pub const PAL_MODE_FLEXIBLE: i32 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdvVectorizationSettings {
    pub filter_type: i32,
    pub reduce_noise_order: i32,
    pub seg_sensitivity: i32,
    pub seg_detail: i32,
    pub seg_min_size: i32,
    pub seg_aa_mode: i32,
    pub seg_clustering: bool,
    pub contour_smoothness: i32,
    pub detect_corners: i32,
    pub curve_detail: i32,
    pub contour_aa: bool,
}

impl Default for AdvVectorizationSettings {
    fn default() -> Self {
        Self {
            filter_type: 0,
            reduce_noise_order: 0,
            seg_sensitivity: 6,
            seg_detail: 6,
            seg_min_size: 4,
            seg_aa_mode: 0,
            seg_clustering: true,
            contour_smoothness: 6,
            detect_corners: 1,
            curve_detail: 6,
            contour_aa: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VmVectorizationSettings {
    pub image_category: i32,
    pub detail_level: i32,
    pub adv: AdvVectorizationSettings,
    pub use_advanced: bool,
    pub palette_colors: Vec<VmColor>,
    pub num_colors: i32,
    pub palette_mode: i32,
    pub transparency_mode: i32,
    pub background_color: VmColor,
}

impl Default for VmVectorizationSettings {
    fn default() -> Self {
        Self {
            image_category: -1,
            detail_level: DETAIL_MEDIUM,
            adv: AdvVectorizationSettings::default(),
            use_advanced: false,
            palette_colors: Vec::new(),
            num_colors: 2,
            palette_mode: PAL_MODE_FIXED,
            transparency_mode: -1,
            background_color: VmColor::new(0.0, 0.0, 0.0, 0.0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImageClassification {
    pub image_category: i32,
    pub quality: i32,
    pub palette_mode: i32,
    pub palette_num_colors: i32,
}

impl Default for ImageClassification {
    fn default() -> Self {
        Self {
            image_category: IMG_CAT_LOGO_AA,
            quality: DETAIL_MEDIUM,
            palette_mode: PAL_MODE_FLEXIBLE,
            palette_num_colors: 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OptimizerSettings {
    pub cg_line_search_type: i32,
    pub cg_iter_for_restart: i32,
    pub cg_min_iter: i32,
    pub cg_max_iter: i32,
    pub cg_knock_out_count_down: i32,
    pub cg_use_eps_from_step: i32,
    pub cg_quad_line_srch_max_iter: i32,
    pub cg_min_eps: f64,
    pub cg_max_eps: f64,
    pub cg_step_fraction: f64,
    pub cg_rel_tol: f64,
    pub cg_abs_tol: f64,
    pub cg_quad_line_srch_rel_tol: f64,
    pub cg_max_step_size: f64,
    pub cg_num_blind_steps: i32,
    pub cg_num_seeing_steps: i32,
    pub cg_blind_blend_latest: f64,
}

impl Default for OptimizerSettings {
    fn default() -> Self {
        Self {
            cg_line_search_type: 0,
            cg_iter_for_restart: 5,
            cg_min_iter: 10,
            cg_max_iter: 200,
            cg_knock_out_count_down: 5,
            cg_use_eps_from_step: 1,
            cg_quad_line_srch_max_iter: 1,
            cg_min_eps: 1e-4,
            cg_max_eps: 1e-2,
            cg_step_fraction: 0.1,
            cg_rel_tol: 1e-5,
            cg_abs_tol: 1e-5,
            cg_quad_line_srch_rel_tol: 1e-3,
            cg_max_step_size: 0.3,
            cg_num_blind_steps: 50,
            cg_num_seeing_steps: 2,
            cg_blind_blend_latest: 0.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExporterSettings {
    pub cake_stack_mode: i32,
    pub eps_compatibility_mode: i32,
    pub shape_stroking_mode: i32,
    pub dxf_mode: i32,
    pub is_background_shape: Vec<bool>,
    /// When `true`, emit SVG paths in deterministic non-semantic z-order
    /// (bottom-to-top) without cutting compound holes inside parent shapes.
    pub use_z_order_stacking: bool,
    /// Stroke width used when `shape_stroking_mode == 0`
    /// (`0.09375` matches legacy `v1.1`; `0.35` is recommended for dark-canvas viewers).
    pub stroke_width: f64,
    /// When `true`, add `stroke-linejoin="round"` on stroked SVG paths.
    pub stroke_round_join: bool,
    /// Hint for adaptive stroke mode (`stroke_width <= 0.0`): when `false`,
    /// skip automatic seam-sealing strokes on low-complexity sharp assets.
    pub allow_adaptive_stroke: bool,
    /// Single geometric error budget (pixels) governing SVG collinearity demotion.
    /// Defaults to `0.02` px; use [`geom_err_budget_for_detail`] for `Low`/`Med`/`High` tiers.
    pub max_geom_err_px: f64,
    /// When `true`, fit and emit optional 2-stop Oklab `<linearGradient>` / `<radialGradient>`
    /// fills in SVG `<defs>`. Defaults to `false` (flat-color output unchanged).
    pub enable_gradients: bool,
}

/// Legacy seam-sealing stroke width (`3/32 px = 0.09375`) matching `v1.1` / `vector-machine-re`.
pub const LEGACY_SEAM_STROKE_PX: f64 = 3.0 / 32.0;

/// Single geometric error budgets (pixels) by detail tier (`High`, `Medium`, `Low`).
pub const GEOM_ERR_HIGH_PX: f64 = 0.015;
pub const GEOM_ERR_MED_PX: f64 = 0.035;
pub const GEOM_ERR_LOW_PX: f64 = 0.075;

/// Maps detail tier (`0 = Low`, `1 = Medium`, `2+ = High`) to its geometric error budget in pixels.
#[inline]
pub fn geom_err_budget_for_detail(detail_code: usize) -> f64 {
    match detail_code {
        0 => GEOM_ERR_LOW_PX,
        1 => GEOM_ERR_MED_PX,
        _ => GEOM_ERR_HIGH_PX,
    }
}

impl Default for ExporterSettings {
    fn default() -> Self {
        Self {
            cake_stack_mode: 2,
            eps_compatibility_mode: 1,
            shape_stroking_mode: 1,
            dxf_mode: 2,
            is_background_shape: Vec::new(),
            use_z_order_stacking: false,
            stroke_width: LEGACY_SEAM_STROKE_PX,
            stroke_round_join: false,
            allow_adaptive_stroke: true,
            max_geom_err_px: 0.02,
            enable_gradients: false,
        }
    }
}

impl ExporterSettings {
    pub fn is_shape_visible(&self, id: usize) -> bool {
        !self.is_background_shape.get(id).copied().unwrap_or(false)
    }

    pub fn set_num_vector_shapes(&mut self, n: usize) {
        self.is_background_shape.clear();
        self.is_background_shape.resize(n, false);
    }
}

#[derive(Debug, Clone)]
pub struct Configuration {
    pub use_fixed_palette: bool,
    pub is_anti_aliased: i32,
    pub seg_flag_0c: i32,
    pub seg_cluster_flag: i32,
    pub image_type_code: usize,
}

impl Default for Configuration {
    fn default() -> Self {
        Self {
            use_fixed_palette: false,
            is_anti_aliased: 1,
            seg_flag_0c: 1,
            seg_cluster_flag: 1,
            image_type_code: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geom_err_budget_is_strictly_monotonic_by_detail() {
        let low = geom_err_budget_for_detail(0);
        let med = geom_err_budget_for_detail(1);
        let high = geom_err_budget_for_detail(2);
        assert!(high > 0.0 && high < med && med < low);
    }
}
