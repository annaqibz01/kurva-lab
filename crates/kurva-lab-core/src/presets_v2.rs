//! Image-adaptive, physics-grounded parameter derivation for `EngineMode::VectorGraphV2`.
//!
//! Derives segmentation, sub-pixel, palette, and Bezier fitting parameters from:
//! - a single continuous quality knob `detail ∈ [0.0, 1.0]`,
//! - the image's Oklab noise floor `σ_n` (MAD Laplacian estimate),
//! - image resolution `width × height`,
//! - the single geometric error budget `max_geom_err_px`.
//!
//! Legacy `presets/*.txt` remain isolated strictly to `EngineMode::LegacyV1_1` parity.

use crate::oklab::OKLAB_JND;

/// Matches `kurva-lab-segment::pixel_segmenter::OKLAB_VAR_SCALE` so `lambda_*`
/// maps directly to perceptual Oklab variance (`ΔE²`).
const OKLAB_VAR_SCALE: f64 = 5.0;

/// Reference image area (`512 × 512` px) for fourth-root resolution scaling.
const REF_IMAGE_AREA_PX: f64 = 512.0 * 512.0;

/// Reference geometric error budget (px) corresponding to `DetailLevel::High`.
const REF_GEOM_ERR_PX: f64 = 0.015;

/// Observable image and quality inputs driving `VectorGraphV2` parameter derivation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageContextV2 {
    /// Continuous quality knob in `[0.0, 1.0]` (`Low = 0.25`, `Medium = 0.55`, `High = 0.85`).
    pub detail: f64,
    /// Oklab noise floor estimate `σ_n` (`0.0` on clean digital logos).
    pub noise_sigma: f64,
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Whether the image is anti-aliased or photographic (vs sharp indexed/binary logo).
    pub is_aa: bool,
    /// Whether the image is continuous-tone photographic content.
    pub is_photo: bool,
    /// Single geometric error budget in pixels (e.g. from `geom_err_budget_for_detail`).
    pub max_geom_err_px: f64,
}

/// Maps discrete detail tier (`0 = Low`, `1 = Medium`, `2+ = High`) to continuous `detail ∈ [0, 1]`.
#[inline]
pub fn detail_knob_from_code(detail_code: usize) -> f64 {
    match detail_code {
        0 => 0.25,
        1 => 0.55,
        _ => 0.85,
    }
}

/// Palette finder configuration for `v2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaletteCfgV2 {
    pub cost_per_color: f64,
    pub use_16_hist_bins: bool,
    pub use_26_connected_peaks: bool,
}

impl Default for PaletteCfgV2 {
    fn default() -> Self {
        Self {
            cost_per_color: 0.12,
            use_16_hist_bins: true,
            use_26_connected_peaks: true,
        }
    }
}

/// Pixel over-segmentation configuration for `v2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelSegCfgV2 {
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

/// Sub-pixel segmentation configuration for `v2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubPixelCfgV2 {
    pub lambda_f: f64,
    pub beach_lambda_f: f64,
    pub color_cluster_margin: f64,
    pub use_connected_24_iter: bool,
    pub max_iter: usize,
    pub self_weight_eps: f64,
    pub self_weight_penalty_low: f64,
    pub self_weight_penalty_high: f64,
}

impl Default for SubPixelCfgV2 {
    fn default() -> Self {
        Self {
            lambda_f: 0.08,
            beach_lambda_f: 1e-5,
            color_cluster_margin: 0.1,
            use_connected_24_iter: false,
            max_iter: 20,
            self_weight_eps: 0.1,
            self_weight_penalty_low: 0.01,
            self_weight_penalty_high: 1.0,
        }
    }
}

/// Cubic Bezier fitting configuration for `v2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BezierFitCfgV2 {
    pub max_iterations: usize,
    pub stat_thresh_initial: f64,
    pub stat_thresh_final: f64,
    pub ramp_fraction: f64,
}

/// Three-phase contour/edge smoother configuration for `v2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothCfgV2 {
    pub measurement_types: [i32; 3],
    pub prior_types: [i32; 3],
    pub prior_strengths: [f64; 3],
    pub length_penalty_weights: [f64; 3],
    pub do_puncture_corners: [i32; 3],
    pub is_enabled: [i32; 3],
    pub cg_line_search_type: i32,
    pub cg_iter_for_restart: [i32; 3],
    pub cg_min_iter: [i32; 3],
    pub cg_max_iter: [i32; 3],
    pub cg_knock_out_count_down: i32,
    pub cg_min_eps: f64,
}

/// Complete typed preset bundle for `EngineMode::VectorGraphV2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PresetV2 {
    pub palette: PaletteCfgV2,
    pub pixel_seg: PixelSegCfgV2,
    pub subpixel: SubPixelCfgV2,
    pub smooth: SmoothCfgV2,
    pub bezier: BezierFitCfgV2,
}

/// Derives `PresetV2` directly from observable image statistics and a single quality knob.
pub fn derive_adaptive_params(ctx: ImageContextV2) -> PresetV2 {
    let jnd = OKLAB_JND as f64;
    let d = if ctx.detail.is_finite() {
        ctx.detail.clamp(0.0, 1.0)
    } else {
        0.55
    };
    let sigma_n = if ctx.noise_sigma.is_finite() {
        ctx.noise_sigma.max(0.0)
    } else {
        0.0
    };
    let eps_px = if ctx.max_geom_err_px.is_finite() {
        ctx.max_geom_err_px.max(0.005)
    } else {
        REF_GEOM_ERR_PX
    };

    // 1. Perceptual Oklab tolerances (ΔE) → Ward variance threshold λ = OKLAB_VAR_SCALE * ΔE².
    let delta_pre = if ctx.is_aa {
        (0.7 * jnd).max(1.5 * sigma_n).clamp(0.004, 0.04)
    } else {
        (0.5 * jnd).clamp(0.004, 0.04)
    };
    let delta_floor = sigma_n.max(0.5 * jnd);
    let delta_fin = if ctx.is_photo {
        (delta_floor * 8.0 * 40.0_f64.powf(1.0 - d)).clamp(0.08, 2.0)
    } else {
        (0.5 * jnd * 10.0 * 10.0_f64.powf(1.0 - d)).clamp(0.08, 1.0)
    };
    let lambda_pre = OKLAB_VAR_SCALE * delta_pre * delta_pre;
    let lambda_final = (OKLAB_VAR_SCALE * delta_fin * delta_fin).max(lambda_pre);

    // 2. Minimum region area scaled softly by image resolution (fourth-root of area) and noise.
    let area = (ctx.width.saturating_mul(ctx.height) as f64).max(1.0);
    let res_scale = (area / REF_IMAGE_AREA_PX).powf(0.25);
    let noise_boost = 1.0 + (sigma_n / jnd).clamp(0.0, 2.0);
    let min_num_pixels = if ctx.is_aa && !ctx.is_photo {
        // Keep delicate anti-aliased edges on icons/logos intact.
        0
    } else if ctx.is_photo {
        (res_scale * (2.5 + 1.5 * d) * noise_boost)
            .round()
            .clamp(1.0, 12.0) as usize
    } else {
        (res_scale * 2.5).round().clamp(2.0, 6.0) as usize
    };

    // 3. Pixel-seg iteration budget: coarser targets need more Ward merge steps.
    let seg_max_iter = if ctx.is_photo {
        (50.0 + 50.0 * (1.0 - d)).round().clamp(40.0, 110.0) as usize
    } else {
        50
    };

    // 4. Bezier fitting threshold coupled to the single geometric error budget.
    let err_ratio = eps_px / REF_GEOM_ERR_PX;
    let stat_thresh_final = if ctx.is_photo {
        (0.45 * err_ratio * err_ratio).clamp(0.05, 16.0)
    } else if ctx.is_aa {
        (0.20 * err_ratio).clamp(0.05, 2.0)
    } else {
        (0.50 * err_ratio.sqrt()).clamp(0.1, 2.0)
    };
    let stat_thresh_initial = (stat_thresh_final * 1e-4).max(1e-8);
    let bez_max_iter = if ctx.is_photo { 10 } else { 20 };

    // 5. Sub-pixel merge threshold scales gently with noise above the JND floor.
    let sub_lambda_f = (4.0 * jnd).max(3.0 * sigma_n).clamp(0.05, 0.25);

    // 6. Palette complexity penalty rises mildly with image noise to reject false specks.
    let cost_per_color = (0.12 + 2.0 * sigma_n).clamp(0.12, 0.28);

    // 7. Three-phase edge/contour smoother profile:
    //    - `LogoAa` enables exact sub-pixel GM coverage measurement (`1`) so curved AA edges stay smooth.
    //    - `Logo` sharp uses strong curvature priors to remove staircase corners without blurring.
    //    - `Photo` runs a single fast smoothing pass so subtle shading boundaries remain crisp.
    let smooth = if ctx.is_photo {
        SmoothCfgV2 {
            measurement_types: [0, 0, 0],
            prior_types: [3, 3, 3],
            prior_strengths: [2.0, 1.0, 1.0],
            length_penalty_weights: [0.5, 0.5, 0.5],
            do_puncture_corners: [0, 0, 0],
            is_enabled: [1, 0, 0],
            cg_line_search_type: 5,
            cg_iter_for_restart: [5, 25, 25],
            cg_min_iter: [10, 50, 20],
            cg_max_iter: [30, 225, 300],
            cg_knock_out_count_down: 10,
            cg_min_eps: 1e-6,
        }
    } else if ctx.is_aa {
        SmoothCfgV2 {
            measurement_types: [1, 1, 1],
            prior_types: [3, 3, 3],
            prior_strengths: [1.0, 1.0, 1.0],
            length_penalty_weights: [5.0, 0.5, 0.5],
            do_puncture_corners: [0, 1, 0],
            is_enabled: [1, 1, 1],
            cg_line_search_type: 5,
            cg_iter_for_restart: [5, 25, 25],
            cg_min_iter: [10, 50, 20],
            cg_max_iter: [30, 225, 300],
            cg_knock_out_count_down: 10,
            cg_min_eps: 1e-6,
        }
    } else {
        SmoothCfgV2 {
            measurement_types: [0, 0, 0],
            prior_types: [3, 3, 3],
            prior_strengths: [10.0, 10.0, 20.0],
            length_penalty_weights: [5.0, 0.5, 0.1],
            do_puncture_corners: [0, 1, 0],
            is_enabled: [1, 1, 1],
            cg_line_search_type: 5,
            cg_iter_for_restart: [5, 25, 25],
            cg_min_iter: [10, 50, 20],
            cg_max_iter: [30, 225, 300],
            cg_knock_out_count_down: 10,
            cg_min_eps: 1e-6,
        }
    };

    PresetV2 {
        palette: PaletteCfgV2 {
            cost_per_color,
            use_16_hist_bins: true,
            use_26_connected_peaks: true,
        },
        pixel_seg: PixelSegCfgV2 {
            max_iterations: seg_max_iter,
            lambda_pre,
            lambda_initial: lambda_pre,
            lambda_final,
            min_num_pixels,
            num_iter_btwn_renum: 10,
            rise_fraction: 0.4,
            size_penalty_weight: 0.0,
            size_penalty_power: 1.0,
            use_over_seg_diag_extr: !ctx.is_aa,
        },
        subpixel: SubPixelCfgV2 {
            lambda_f: sub_lambda_f,
            ..SubPixelCfgV2::default()
        },
        smooth,
        bezier: BezierFitCfgV2 {
            max_iterations: bez_max_iter,
            stat_thresh_initial,
            stat_thresh_final,
            ramp_fraction: 0.5,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::geom_err_budget_for_detail;

    fn ctx_for(
        detail_code: usize,
        sigma: f64,
        w: usize,
        h: usize,
        is_aa: bool,
        is_photo: bool,
    ) -> ImageContextV2 {
        ImageContextV2 {
            detail: detail_knob_from_code(detail_code),
            noise_sigma: sigma,
            width: w,
            height: h,
            is_aa,
            is_photo,
            max_geom_err_px: geom_err_budget_for_detail(detail_code),
        }
    }

    #[test]
    fn adaptive_params_are_monotonic_in_detail() {
        for (is_aa, is_photo) in [(false, false), (true, false), (true, true)] {
            let low = derive_adaptive_params(ctx_for(0, 0.005, 1024, 1024, is_aa, is_photo));
            let med = derive_adaptive_params(ctx_for(1, 0.005, 1024, 1024, is_aa, is_photo));
            let high = derive_adaptive_params(ctx_for(2, 0.005, 1024, 1024, is_aa, is_photo));
            assert!(low.pixel_seg.lambda_final > med.pixel_seg.lambda_final);
            assert!(med.pixel_seg.lambda_final > high.pixel_seg.lambda_final);
            assert!(low.bezier.stat_thresh_final >= med.bezier.stat_thresh_final);
            assert!(med.bezier.stat_thresh_final >= high.bezier.stat_thresh_final);
        }
    }

    #[test]
    fn adaptive_params_scale_with_noise_sigma() {
        let clean = derive_adaptive_params(ctx_for(2, 0.0, 1024, 1024, true, true));
        let noisy = derive_adaptive_params(ctx_for(2, 0.025, 1024, 1024, true, true));
        assert!(noisy.pixel_seg.lambda_pre > clean.pixel_seg.lambda_pre);
        assert!(noisy.pixel_seg.lambda_final > clean.pixel_seg.lambda_final);
        assert!(noisy.palette.cost_per_color > clean.palette.cost_per_color);
        assert!(noisy.subpixel.lambda_f >= clean.subpixel.lambda_f);
    }

    #[test]
    fn adaptive_params_scale_min_pixels_with_resolution() {
        let small = derive_adaptive_params(ctx_for(2, 0.005, 128, 128, true, true));
        let large = derive_adaptive_params(ctx_for(2, 0.005, 2000, 2000, true, true));
        assert!(large.pixel_seg.min_num_pixels >= small.pixel_seg.min_num_pixels);
    }

    #[test]
    fn adaptive_params_are_finite_for_extreme_inputs() {
        for (w, h, sigma, detail) in [
            (0, 0, 0.0, 0.0),
            (1, 1, 0.5, 1.0),
            (512, 512, f64::NAN, f64::INFINITY),
        ] {
            let p = derive_adaptive_params(ImageContextV2 {
                detail,
                noise_sigma: sigma,
                width: w,
                height: h,
                is_aa: true,
                is_photo: true,
                max_geom_err_px: 0.0,
            });
            assert!(p.pixel_seg.lambda_pre.is_finite());
            assert!(p.pixel_seg.lambda_final.is_finite());
            assert!(p.bezier.stat_thresh_final.is_finite());
            assert!(p.palette.cost_per_color.is_finite());
        }
    }
}
