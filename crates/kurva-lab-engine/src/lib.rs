//! End-to-end vectorization pipeline orchestration for `kurva-lab`.

use kurva_lab_color::{
    DetailLevel, EdgeImage, ImageCategory, ImageClassification, PaletteFinder,
    classify_image_type_with_ext, classify_palette_mode, compute_image_features, flatten,
    is_transparent, load_from_bgra, parse_image_type_and_quality, parse_palette_mode,
};
use kurva_lab_core::{
    Array2, Color4, ExporterSettings, Palette, PresetParams, VectorImage, VmVectorizationSettings,
    reset_my_prng_vm,
};
use kurva_lab_export::{export_ai, export_dxf, export_eps, export_pdf, export_svg};
use kurva_lab_geom::{
    BezierFitterParams, ContourSmootherParams, fit_contours_ex, smooth_contours,
    smooth_contours_aa, trace_boundaries_ex,
};
use kurva_lab_segment::{
    PixelSegmenterParams, SubPixelSegmenterParams, init_pixel_segmentation,
    init_pixel_segmentation_quadtree, run_over_segmentation, run_subpixel_segmentation,
};

#[derive(Debug, Default)]
pub struct VectorEngine {
    pub raw_img: Array2<Color4<u8>>,
    pub work_img: Array2<Color4<u8>>,
    pub edge_image: EdgeImage,
    pub palette: Palette,
    pub palette_finder: PaletteFinder,
    pub vector_image: VectorImage,
    pub settings: VmVectorizationSettings,
    pub exporter_settings: ExporterSettings,
}

impl VectorEngine {
    pub fn load_bgra(&mut self, bgra: &[u8], w: usize, h: usize) {
        self.raw_img = load_from_bgra(bgra, w, h);
        self.work_img = self.raw_img.clone();
    }

    pub fn load_preset(
        &mut self,
        code: usize,
    ) -> (
        PixelSegmenterParams,
        SubPixelSegmenterParams,
        ContourSmootherParams,
        BezierFitterParams,
    ) {
        let p = PresetParams::from_code(code);
        self.palette_finder.cost_per_color = p.get_f64(
            "PaletteFinder::cost_per_color",
            self.palette_finder.cost_per_color,
        );
        self.palette_finder.use_16_hist_bins = p.get_i32("PaletteFinder::use_16_hist_bins", 0) != 0;
        self.palette_finder.use_26_connected_peaks =
            p.get_i32("PaletteFinder::use_26_connected_peaks", 1) != 0;
        self.edge_image.edge_weight_scale = p.get_f64(
            "EdgeImage::edge_weight_scale",
            self.edge_image.edge_weight_scale,
        );
        self.edge_image.edge_weight_floor = p.get_f64(
            "EdgeImage::edge_weight_floor",
            self.edge_image.edge_weight_floor,
        );

        let seg = PixelSegmenterParams {
            max_iterations: p.get_i32("Segmenter::max_iterations", 10).max(0) as usize,
            lambda_pre: p.get_f64("Segmenter::lambda_pre", 0.001),
            lambda_initial: p.get_f64("Segmenter::lambda_initial", 0.001),
            lambda_final: p.get_f64("Segmenter::lambda_final", 0.05),
            min_num_pixels: p.get_i32("Segmenter::min_num_pixels", 4).max(0) as usize,
            num_iter_btwn_renum: p.get_i32("Segmenter::num_iter_btwn_renum", 10).max(1) as usize,
            rise_fraction: p.get_f64("Segmenter::rise_fraction", 0.5),
            size_penalty_weight: p.get_f64("Segmenter::size_penalty_weight", 0.0),
            size_penalty_power: p.get_f64("Segmenter::size_penalty_power", 1.0),
            use_over_seg_diag_extr: p.get_i32("Segmenter::use_over_seg_diag_extr", 1) != 0,
        };
        let sub = SubPixelSegmenterParams {
            lambda_f: p.get_f64("SubPixelSegmenter::lambda_f", 0.1),
            beach_lambda_f: p.get_f64("SubPixelSegmenter::beach_lambda_f", 1e-5),
            color_cluster_margin: p.get_f64("SubPixelSegmenter::color_cluster_margin", 0.1),
            use_connected_24_iter: p.get_i32("SubPixelSegmenter::use_connected_24_iteration", 0)
                != 0,
            max_iter: 20,
            self_weight_eps: p.get_f64("SubPixelSegmentation::self_weight_eps", 0.1),
            self_weight_penalty_low: p
                .get_f64("SubPixelSegmentation::self_weight_penalty_low", 0.01),
            self_weight_penalty_high: p
                .get_f64("SubPixelSegmentation::self_weight_penalty_high", 1.0),
        };
        let smooth = ContourSmootherParams::from_preset(&p);
        let bez = BezierFitterParams {
            max_iterations: p.get_i32("BezierFitter::max_iterations", 10).max(0) as usize,
            stat_thresh_initial: p.get_f64("BezierFitter::stat_thresh_initial", 0.0001),
            stat_thresh_final: p.get_f64("BezierFitter::stat_thresh_final", 0.5),
            ramp_fraction: 0.5,
        };
        (seg, sub, smooth, bez)
    }

    /// Runs `EP_CLASSIFY` auto-classification matching `ParameterClassifier::classify()`
    /// (`classifier.cpp:502-530`).
    pub fn classify(&mut self, ext: &str) -> ImageClassification {
        reset_my_prng_vm(1);
        if (self.settings.transparency_mode == 1 || self.settings.transparency_mode == 2)
            && is_transparent(&self.raw_img)
        {
            let bg = self.settings.background_color.to_color4_u8();
            self.work_img = flatten(&self.raw_img, bg);
        } else {
            self.work_img = self.raw_img.clone();
        }
        let (seg_params, _, _, _) = self.load_preset(9);
        self.edge_image.update(&self.work_img);
        self.palette_finder.initialize();
        self.palette_finder
            .find_peaks(&self.work_img, &self.edge_image, false);
        let init_pal =
            self.palette_finder
                .execute(false, 0, &self.work_img, &self.edge_image, false);
        let mut pseg =
            init_pixel_segmentation_quadtree(&self.work_img, &init_pal, seg_params.lambda_pre);
        run_over_segmentation(&mut pseg, &self.work_img, &seg_params, false);

        let feats = compute_image_features(&self.work_img, &self.edge_image, &pseg);
        let ext_lower = ext.to_ascii_lowercase();
        let img_tag = classify_image_type_with_ext(&feats, &ext_lower);
        let (category, quality) = parse_image_type_and_quality(img_tag);

        let is_aa = category != ImageCategory::Logo;
        self.edge_image.update(&self.work_img);
        self.palette_finder.initialize();
        self.palette_finder
            .find_peaks(&self.work_img, &self.edge_image, is_aa);
        self.palette_finder
            .compute_all_palettes(12, &self.work_img, &self.edge_image, is_aa);
        let pfeats =
            self.palette_finder
                .compute_palette_features(&self.work_img, &self.edge_image, is_aa);
        let pal_tag = classify_palette_mode(&pfeats);
        let (use_fixed_palette, palette_num_colors) = parse_palette_mode(pal_tag);

        ImageClassification {
            category,
            quality,
            image_type_tag: img_tag.to_string(),
            use_fixed_palette,
            palette_num_colors,
            palette_mode_tag: pal_tag.to_string(),
        }
    }

    /// Runs full auto-classified vectorization with an optional detail level override.
    pub fn run_auto(
        &mut self,
        ext: &str,
        detail_override: Option<DetailLevel>,
    ) -> ImageClassification {
        let mut cls = self.classify(ext);
        if let Some(d) = detail_override {
            cls.quality = d;
        }
        let preset_code = cls.preset_code();
        let is_aa = cls.is_anti_aliased();
        self.run_pipeline_with_preset(
            cls.use_fixed_palette,
            cls.palette_num_colors,
            is_aa,
            preset_code,
            true,
        );
        cls
    }

    pub fn run_pipeline(&mut self, use_fixed_palette: bool, num_colors: usize, is_aa: bool) {
        self.run_pipeline_with_preset(
            use_fixed_palette,
            num_colors,
            is_aa,
            if is_aa { 4 } else { 2 },
            false,
        );
    }

    pub fn run_pipeline_with_preset(
        &mut self,
        use_fixed_palette: bool,
        num_colors: usize,
        is_aa: bool,
        preset_code: usize,
        run_classify_prng_pass: bool,
    ) {
        reset_my_prng_vm(1);
        if (self.settings.transparency_mode == 1 || self.settings.transparency_mode == 2)
            && is_transparent(&self.raw_img)
        {
            let bg = self.settings.background_color.to_color4_u8();
            self.work_img = flatten(&self.raw_img, bg);
        } else {
            self.work_img = self.raw_img.clone();
        }
        self.edge_image.update(&self.work_img);
        if run_classify_prng_pass {
            let _ = self.load_preset(9);
            self.palette_finder.initialize();
            self.palette_finder
                .find_peaks(&self.work_img, &self.edge_image, is_aa);
            self.palette_finder
                .compute_all_palettes(12, &self.work_img, &self.edge_image, is_aa);
        }
        let (seg_params, sub_params, smooth_params, bez_params) = self.load_preset(preset_code);
        self.palette = self.palette_finder.execute(
            use_fixed_palette,
            num_colors,
            &self.work_img,
            &self.edge_image,
            is_aa,
        );
        let mut pseg = if !use_fixed_palette || is_aa {
            init_pixel_segmentation_quadtree(&self.work_img, &self.palette, seg_params.lambda_pre)
        } else {
            init_pixel_segmentation(&self.work_img, &self.palette)
        };
        if !use_fixed_palette || is_aa {
            run_over_segmentation(&mut pseg, &self.work_img, &seg_params, is_aa);
        }
        if !use_fixed_palette && !pseg.segments.is_empty() {
            self.palette.clear();
            for s in &mut pseg.segments {
                let uc = s.mean_color.to_u8();
                s.palette_idx = self.palette.add_or_get_index(uc) as i32;
            }
            pseg.palette = self.palette.clone();
        }
        if is_aa {
            run_subpixel_segmentation(
                &mut pseg,
                &self.work_img,
                &mut self.palette,
                &sub_params,
                use_fixed_palette,
                true,
            );
        }
        let seg_px: Vec<usize> = pseg.segments.iter().map(|s| s.num_pixels).collect();
        self.vector_image = trace_boundaries_ex(&pseg, is_aa);
        if is_aa {
            smooth_contours_aa(
                &mut self.vector_image,
                &seg_px,
                &smooth_params,
                &self.work_img,
                &pseg.seg_map,
                &self.palette,
            );
        } else {
            smooth_contours(&mut self.vector_image, &seg_px, &smooth_params);
        }
        fit_contours_ex(&mut self.vector_image, &bez_params);
        self.exporter_settings
            .set_num_vector_shapes(self.vector_image.regions.len());
    }

    pub fn export_svg_string(&self) -> String {
        export_svg(
            &self.vector_image,
            (self.work_img.width(), self.work_img.height()),
            &self.exporter_settings,
        )
    }

    pub fn export_eps_string(&self) -> String {
        export_eps(
            &self.vector_image,
            (self.work_img.width(), self.work_img.height()),
            &self.exporter_settings,
        )
    }

    pub fn export_ai_string(&self) -> String {
        export_ai(
            &self.vector_image,
            (self.work_img.width(), self.work_img.height()),
            &self.exporter_settings,
        )
    }

    pub fn export_pdf_bytes(&self) -> Vec<u8> {
        export_pdf(
            &self.vector_image,
            (self.work_img.width(), self.work_img.height()),
            &self.exporter_settings,
        )
    }

    pub fn export_dxf_string(&self) -> String {
        export_dxf(
            &self.vector_image,
            &self.palette,
            (self.work_img.width(), self.work_img.height()),
            &self.exporter_settings,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_classifies_and_exports_sharp_two_color_image() {
        let (w, h) = (16usize, 16usize);
        let mut bgra = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                if (4..12).contains(&x) && (4..12).contains(&y) {
                    bgra.extend_from_slice(&[0, 0, 220, 255]);
                } else {
                    bgra.extend_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let mut eng = VectorEngine::default();
        eng.load_bgra(&bgra, w, h);
        let cls = eng.run_auto(".png", None);
        assert!(cls.preset_code() <= 8);
        let svg = eng.export_svg_string();
        assert!(svg.starts_with("<?xml"));
        assert!(svg.contains("</svg>"));
    }
}
