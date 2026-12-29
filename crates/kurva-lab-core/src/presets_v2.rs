//! Strongly typed, zero-dead-key preset definitions for `EngineMode::VectorGraphV2`.
//!
//! Replaces 1,480 lines of untyped `EP_*.txt` legacy preset files in the active `v2` path.
//! Legacy `presets/*.txt` remain isolated strictly to `EngineMode::LegacyV1_1` parity.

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
            cost_per_color: 0.15,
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
            lambda_f: 0.1,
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

/// Complete typed preset bundle for `EngineMode::VectorGraphV2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PresetV2 {
    pub palette: PaletteCfgV2,
    pub pixel_seg: PixelSegCfgV2,
    pub subpixel: SubPixelCfgV2,
    pub bezier: BezierFitCfgV2,
}

/// Returns the typed `PresetV2` for `code ∈ 0..=8` (`Logo | LogoAa | Photo × Low | Med | High`).
/// Out-of-range codes fall back to `Photo High` (`8`).
pub fn preset_v2(code: usize) -> PresetV2 {
    let (seg_max_iter, lam_pre, lam_final, min_px, diag_extr, bez_max_iter, st_init, st_final) =
        match code {
            // Logo (sharp): Low / Med / High
            0 => (50, 1e-4, 1.0, 4, true, 20, 1e-8, 0.7),
            1 => (50, 1e-4, 0.5, 4, true, 20, 1e-8, 0.6),
            2 => (50, 1e-4, 0.1, 3, true, 20, 1e-8, 0.5),
            // LogoAa: Low / Med / High
            3 => (50, 1e-4, 1.0, 0, false, 20, 1e-8, 0.2),
            4 => (50, 1e-4, 0.5, 0, false, 20, 1e-8, 0.2),
            5 => (50, 1e-4, 0.1, 0, false, 20, 1e-8, 0.2),
            // Photo: Low / Med / High
            6 => (100, 1e-3, 10.0, 2, false, 10, 1e-4, 10.0),
            7 => (75, 1e-3, 1.0, 4, false, 10, 1e-4, 3.0),
            _ => (50, 1e-3, 0.1, 7, false, 10, 1e-4, 0.5),
        };

    PresetV2 {
        palette: PaletteCfgV2::default(),
        pixel_seg: PixelSegCfgV2 {
            max_iterations: seg_max_iter,
            lambda_pre: lam_pre,
            lambda_initial: lam_pre,
            lambda_final: lam_final,
            min_num_pixels: min_px,
            num_iter_btwn_renum: 10,
            rise_fraction: 0.4,
            size_penalty_weight: 0.0,
            size_penalty_power: 1.0,
            use_over_seg_diag_extr: diag_extr,
        },
        subpixel: SubPixelCfgV2::default(),
        bezier: BezierFitCfgV2 {
            max_iterations: bez_max_iter,
            stat_thresh_initial: st_init,
            stat_thresh_final: st_final,
            ramp_fraction: 0.5,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_nine_presets_are_finite_and_monotonic_by_detail() {
        for base in [0usize, 3, 6] {
            let low = preset_v2(base);
            let med = preset_v2(base + 1);
            let high = preset_v2(base + 2);
            assert!(low.pixel_seg.lambda_final > med.pixel_seg.lambda_final);
            assert!(med.pixel_seg.lambda_final > high.pixel_seg.lambda_final);
            assert!(low.bezier.stat_thresh_final >= med.bezier.stat_thresh_final);
            assert!(med.bezier.stat_thresh_final >= high.bezier.stat_thresh_final);
            assert!(high.pixel_seg.lambda_pre.is_finite());
        }
    }
}
