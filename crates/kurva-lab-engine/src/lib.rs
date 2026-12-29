//! End-to-end vectorization pipeline orchestration for `kurva-lab`.

use kurva_lab_color::{
    DetailLevel, EdgeImage, ImageCategory, ImageClassification, PaletteFinder,
    apply_bilateral_oklab_5x5, classify_image_type_with_ext, classify_palette_mode,
    compute_image_features, flatten, is_transparent, load_from_bgra, parse_image_type_and_quality,
    parse_palette_mode,
};
use kurva_lab_core::{
    Array2, Color4, ExporterSettings, ImageContextV2, Palette, PresetParams, VectorGraph,
    VectorImage, VmVectorizationSettings, derive_adaptive_params, detail_knob_from_code,
    geom_err_budget_for_detail, reset_my_prng_vm,
};
use kurva_lab_export::{export_ai, export_dxf, export_eps, export_pdf, export_svg};
use kurva_lab_geom::{
    BezierFitterParams, BezierSplatParams, ContourSmootherParams, build_vector_graph,
    fit_contours_ex, fit_graph_edges_adaptive, fit_region_gradients, materialize_to_vector_image,
    refine_graph_bezier_splat_v2, smooth_contours, smooth_contours_aa, smooth_graph,
    smooth_graph_aa, trace_boundaries_ex,
};
use kurva_lab_segment::{
    PixelSegmenterParams, SubPixelSegmenterParams, init_pixel_segmentation,
    init_pixel_segmentation_quadtree, run_over_segmentation, run_subpixel_segmentation,
};

use std::time::Instant;

/// Selects between the frozen `v1.1` parity pipeline and the `v2` explicit
/// shared-boundary [`VectorGraph`] pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineMode {
    #[default]
    LegacyV1_1,
    VectorGraphV2,
}

/// Per-stage wall-clock timings in milliseconds for profiling pipeline bottlenecks.
#[derive(Debug, Clone, Copy, Default)]
pub struct StageTimings {
    pub classify_ms: f64,
    pub edge_ms: f64,
    pub palette_ms: f64,
    pub pixel_seg_ms: f64,
    pub subpixel_seg_ms: f64,
    pub trace_ms: f64,
    pub graph_build_ms: f64,
    pub smooth_ms: f64,
    pub bezier_fit_ms: f64,
    pub splat_ms: f64,
    pub total_ms: f64,
}

impl StageTimings {
    pub fn format_line(&self) -> String {
        format!(
            "classify={:.2}ms edge={:.2}ms palette={:.2}ms pseg={:.2}ms subpixel={:.2}ms trace={:.2}ms graph={:.2}ms smooth={:.2}ms bezier={:.2}ms splat={:.2}ms total={:.2}ms",
            self.classify_ms,
            self.edge_ms,
            self.palette_ms,
            self.pixel_seg_ms,
            self.subpixel_seg_ms,
            self.trace_ms,
            self.graph_build_ms,
            self.smooth_ms,
            self.bezier_fit_ms,
            self.splat_ms,
            self.total_ms
        )
    }
}

struct SegStageCfg<'a> {
    use_fixed_palette: bool,
    is_aa: bool,
    seg_params: &'a PixelSegmenterParams,
    sub_params: &'a SubPixelSegmenterParams,
}

struct GeomStageCfg<'a> {
    use_fixed_palette: bool,
    is_aa: bool,
    smooth_params: &'a ContourSmootherParams,
    bez_params: &'a BezierFitterParams,
}

#[derive(Debug, Default)]
pub struct VectorEngine {
    pub raw_img: Array2<Color4<u8>>,
    pub work_img: Array2<Color4<u8>>,
    pub edge_image: EdgeImage,
    pub palette: Palette,
    pub palette_finder: PaletteFinder,
    pub vector_image: VectorImage,
    pub vector_graph: Option<VectorGraph>,
    pub engine_mode: EngineMode,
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
        if self.engine_mode == EngineMode::VectorGraphV2 && code < 9 {
            let is_aa = code >= 3;
            let is_photo = code >= 6;
            let detail_code = code % 3;
            let ctx = ImageContextV2 {
                detail: detail_knob_from_code(detail_code),
                noise_sigma: self.edge_image.noise_sigma as f64,
                width: self.work_img.width(),
                height: self.work_img.height(),
                is_aa,
                is_photo,
                max_geom_err_px: geom_err_budget_for_detail(detail_code),
            };
            let pv = derive_adaptive_params(ctx);
            self.palette_finder.cost_per_color = pv.palette.cost_per_color;
            self.palette_finder.use_16_hist_bins = pv.palette.use_16_hist_bins;
            self.palette_finder.use_26_connected_peaks = pv.palette.use_26_connected_peaks;
            let seg = PixelSegmenterParams {
                max_iterations: pv.pixel_seg.max_iterations,
                lambda_pre: pv.pixel_seg.lambda_pre,
                lambda_initial: pv.pixel_seg.lambda_initial,
                lambda_final: pv.pixel_seg.lambda_final,
                min_num_pixels: pv.pixel_seg.min_num_pixels,
                num_iter_btwn_renum: pv.pixel_seg.num_iter_btwn_renum,
                rise_fraction: pv.pixel_seg.rise_fraction,
                size_penalty_weight: pv.pixel_seg.size_penalty_weight,
                size_penalty_power: pv.pixel_seg.size_penalty_power,
                use_over_seg_diag_extr: pv.pixel_seg.use_over_seg_diag_extr,
            };
            let sub = SubPixelSegmenterParams {
                lambda_f: pv.subpixel.lambda_f,
                beach_lambda_f: pv.subpixel.beach_lambda_f,
                color_cluster_margin: pv.subpixel.color_cluster_margin,
                use_connected_24_iter: pv.subpixel.use_connected_24_iter,
                max_iter: pv.subpixel.max_iter,
                self_weight_eps: pv.subpixel.self_weight_eps,
                self_weight_penalty_low: pv.subpixel.self_weight_penalty_low,
                self_weight_penalty_high: pv.subpixel.self_weight_penalty_high,
                use_clean_v2_shadow: true,
            };
            let mut smooth = ContourSmootherParams {
                measurement_types: pv.smooth.measurement_types,
                prior_types: pv.smooth.prior_types,
                prior_strengths: pv.smooth.prior_strengths,
                length_penalty_weights: pv.smooth.length_penalty_weights,
                do_puncture_corners: pv.smooth.do_puncture_corners,
                is_enabled: pv.smooth.is_enabled,
                ..ContourSmootherParams::default()
            };
            for i in 0..3 {
                smooth.phases[i].cg_line_search_type = pv.smooth.cg_line_search_type;
                smooth.phases[i].cg_iter_for_restart = pv.smooth.cg_iter_for_restart[i];
                smooth.phases[i].cg_min_iter = pv.smooth.cg_min_iter[i];
                smooth.phases[i].cg_max_iter = pv.smooth.cg_max_iter[i];
                smooth.phases[i].cg_knock_out_count_down = pv.smooth.cg_knock_out_count_down;
                smooth.phases[i].cg_min_eps = pv.smooth.cg_min_eps;
            }
            let bez = BezierFitterParams {
                max_iterations: pv.bezier.max_iterations,
                stat_thresh_initial: pv.bezier.stat_thresh_initial,
                stat_thresh_final: pv.bezier.stat_thresh_final,
                ramp_fraction: pv.bezier.ramp_fraction,
            };
            return (seg, sub, smooth, bez);
        }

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
            use_clean_v2_shadow: false,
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
        self.run_auto_profiled(ext, detail_override).0
    }

    /// Runs full auto-classified vectorization and returns per-stage timings.
    pub fn run_auto_profiled(
        &mut self,
        ext: &str,
        detail_override: Option<DetailLevel>,
    ) -> (ImageClassification, StageTimings) {
        let t_cls = Instant::now();
        let mut cls = self.classify(ext);
        let classify_ms = t_cls.elapsed().as_secs_f64() * 1000.0;
        if let Some(d) = detail_override {
            cls.quality = d;
        }
        let preset_code = cls.preset_code();
        let is_aa = cls.is_anti_aliased();
        let mut timings = self.run_pipeline_with_preset_profiled(
            cls.use_fixed_palette,
            cls.palette_num_colors,
            is_aa,
            preset_code,
            true,
        );
        timings.classify_ms = classify_ms;
        timings.total_ms += classify_ms;
        (cls, timings)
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
        let _ = self.run_pipeline_with_preset_profiled(
            use_fixed_palette,
            num_colors,
            is_aa,
            preset_code,
            run_classify_prng_pass,
        );
    }

    fn prepare_work_image(&mut self) {
        if (self.settings.transparency_mode == 1 || self.settings.transparency_mode == 2)
            && is_transparent(&self.raw_img)
        {
            let bg = self.settings.background_color.to_color4_u8();
            self.work_img = flatten(&self.raw_img, bg);
        } else {
            self.work_img = self.raw_img.clone();
        }
    }

    fn run_segmentation_stage(
        palette: &mut Palette,
        work_img: &Array2<Color4<u8>>,
        seg_img: &Array2<Color4<u8>>,
        cfg: &SegStageCfg<'_>,
        tm: &mut StageTimings,
    ) -> kurva_lab_core::PixelSegmentation {
        let t_pseg = Instant::now();
        let mut pseg = if !cfg.use_fixed_palette || cfg.is_aa {
            init_pixel_segmentation_quadtree(seg_img, palette, cfg.seg_params.lambda_pre)
        } else {
            init_pixel_segmentation(seg_img, palette)
        };
        if !cfg.use_fixed_palette || cfg.is_aa {
            run_over_segmentation(&mut pseg, seg_img, cfg.seg_params, cfg.is_aa);
        }
        if !cfg.use_fixed_palette && !pseg.segments.is_empty() {
            palette.clear();
            for s in &mut pseg.segments {
                let uc = s.mean_color.to_u8();
                s.palette_idx = palette.add_or_get_index(uc) as i32;
            }
            pseg.palette = palette.clone();
        }
        tm.pixel_seg_ms = t_pseg.elapsed().as_secs_f64() * 1000.0;

        let t_sub = Instant::now();
        if cfg.is_aa {
            run_subpixel_segmentation(
                &mut pseg,
                work_img,
                palette,
                cfg.sub_params,
                cfg.use_fixed_palette,
                true,
            );
        }
        tm.subpixel_seg_ms = t_sub.elapsed().as_secs_f64() * 1000.0;
        pseg
    }

    fn run_v1_geometry_stage(
        &mut self,
        seg_px: &[usize],
        pseg: &kurva_lab_core::PixelSegmentation,
        is_aa: bool,
        smooth_params: &ContourSmootherParams,
        bez_params: &BezierFitterParams,
        tm: &mut StageTimings,
    ) {
        self.vector_graph = None;
        let t_smooth = Instant::now();
        if is_aa {
            smooth_contours_aa(
                &mut self.vector_image,
                seg_px,
                smooth_params,
                &self.work_img,
                &pseg.seg_map,
                &self.palette,
            );
        } else {
            smooth_contours(&mut self.vector_image, seg_px, smooth_params);
        }
        tm.smooth_ms = t_smooth.elapsed().as_secs_f64() * 1000.0;

        let t_bez = Instant::now();
        fit_contours_ex(&mut self.vector_image, bez_params);
        tm.bezier_fit_ms = t_bez.elapsed().as_secs_f64() * 1000.0;
    }

    fn run_v2_geometry_stage(
        &mut self,
        seg_px: &[usize],
        pseg: &kurva_lab_core::PixelSegmentation,
        cfg: &GeomStageCfg<'_>,
        tm: &mut StageTimings,
    ) {
        let t_graph = Instant::now();
        let mut graph = build_vector_graph(&self.vector_image, seg_px);
        tm.graph_build_ms = t_graph.elapsed().as_secs_f64() * 1000.0;

        let t_smooth = Instant::now();
        if cfg.is_aa {
            smooth_graph_aa(
                &mut graph,
                &mut self.vector_image,
                cfg.smooth_params,
                &self.work_img,
                &pseg.seg_map,
                &self.palette,
            );
        } else {
            smooth_graph(&mut graph, &mut self.vector_image, cfg.smooth_params);
        }
        tm.smooth_ms = t_smooth.elapsed().as_secs_f64() * 1000.0;

        let t_bez = Instant::now();
        let mut region_colors: Vec<Color4<u8>> =
            self.vector_image.regions.iter().map(|r| r.color).collect();
        fit_graph_edges_adaptive(&mut graph, cfg.bez_params, &region_colors);
        tm.bezier_fit_ms = t_bez.elapsed().as_secs_f64() * 1000.0;

        let t_splat = Instant::now();
        let min_dim = self.work_img.width().min(self.work_img.height());
        if min_dim > 64 {
            refine_graph_bezier_splat_v2(
                &mut graph,
                &self.work_img,
                &pseg.seg_map,
                &mut region_colors,
                cfg.is_aa,
                cfg.use_fixed_palette,
                &BezierSplatParams::default(),
            );
            for (reg, &col) in self
                .vector_image
                .regions
                .iter_mut()
                .zip(region_colors.iter())
            {
                reg.color = col;
            }
        }
        if !cfg.use_fixed_palette && cfg.is_aa && !self.vector_image.regions.is_empty() {
            const DEDUP_OKLAB_MAX_DE: f32 = 0.015;
            deduplicate_region_colors_oklab(&mut region_colors, seg_px, DEDUP_OKLAB_MAX_DE);
            self.palette.clear();
            for (reg, &col) in self
                .vector_image
                .regions
                .iter_mut()
                .zip(region_colors.iter())
            {
                reg.color = col;
                reg.palette_idx = self.palette.add_or_get_index(col) as i32;
            }
        }
        tm.splat_ms = t_splat.elapsed().as_secs_f64() * 1000.0;

        materialize_to_vector_image(&graph, &mut self.vector_image);
        self.vector_graph = Some(graph);
    }

    /// Runs the vectorization pipeline and returns per-stage wall-clock timings.
    pub fn run_pipeline_with_preset_profiled(
        &mut self,
        use_fixed_palette: bool,
        num_colors: usize,
        is_aa: bool,
        preset_code: usize,
        run_classify_prng_pass: bool,
    ) -> StageTimings {
        let t_total = Instant::now();
        let mut tm = StageTimings::default();

        reset_my_prng_vm(1);
        self.prepare_work_image();
        let t_edge = Instant::now();
        let noise_sigma = match self.engine_mode {
            EngineMode::LegacyV1_1 => {
                self.edge_image.update(&self.work_img);
                0.0_f32
            }
            EngineMode::VectorGraphV2 => self.edge_image.update_oklab_adaptive(&self.work_img),
        };
        tm.edge_ms = t_edge.elapsed().as_secs_f64() * 1000.0;

        let t_pal = Instant::now();
        let (seg_params, mut sub_params, smooth_params, bez_params) = self.load_preset(preset_code);
        sub_params.use_clean_v2_shadow = self.engine_mode == EngineMode::VectorGraphV2;
        let _ = run_classify_prng_pass;
        // Clean digital logos (σ_n < 0.2 * Oklab JND) skip bilateral denoising to preserve crisp corners.
        const CLEAN_NOISE_SKIP_SIGMA: f32 = 0.004;
        const BILATERAL_SIGMA_S: f32 = 1.2; // 5x5 kernel half-width 2 / 1.65
        const BILATERAL_SIGMA_R_LEGACY: f32 = 0.035;
        let use_bilateral = (!use_fixed_palette
            || (self.engine_mode == EngineMode::VectorGraphV2 && is_aa))
            && self.work_img.width().min(self.work_img.height()) > 64;
        let (apply_bilateral, sigma_r) = match self.engine_mode {
            EngineMode::LegacyV1_1 => (use_bilateral, BILATERAL_SIGMA_R_LEGACY),
            EngineMode::VectorGraphV2 => {
                let adaptive_r = (2.5_f32 * noise_sigma).clamp(0.015_f32, 0.065_f32);
                (
                    use_bilateral && noise_sigma >= CLEAN_NOISE_SKIP_SIGMA,
                    adaptive_r,
                )
            }
        };
        let seg_img_owned;
        let seg_img = if apply_bilateral {
            seg_img_owned = apply_bilateral_oklab_5x5(&self.work_img, BILATERAL_SIGMA_S, sigma_r);
            &seg_img_owned
        } else {
            &self.work_img
        };

        self.palette = self.palette_finder.execute(
            use_fixed_palette,
            num_colors,
            seg_img,
            &self.edge_image,
            is_aa,
        );
        tm.palette_ms = t_pal.elapsed().as_secs_f64() * 1000.0;

        let seg_cfg = SegStageCfg {
            use_fixed_palette,
            is_aa,
            seg_params: &seg_params,
            sub_params: &sub_params,
        };
        let pseg = Self::run_segmentation_stage(
            &mut self.palette,
            &self.work_img,
            seg_img,
            &seg_cfg,
            &mut tm,
        );

        let t_trace = Instant::now();
        let seg_px: Vec<usize> = pseg.segments.iter().map(|s| s.num_pixels).collect();
        self.vector_image = trace_boundaries_ex(&pseg, is_aa);
        tm.trace_ms = t_trace.elapsed().as_secs_f64() * 1000.0;

        match self.engine_mode {
            EngineMode::LegacyV1_1 => {
                self.run_v1_geometry_stage(
                    &seg_px,
                    &pseg,
                    is_aa,
                    &smooth_params,
                    &bez_params,
                    &mut tm,
                );
            }
            EngineMode::VectorGraphV2 => {
                let geom_cfg = GeomStageCfg {
                    use_fixed_palette,
                    is_aa,
                    smooth_params: &smooth_params,
                    bez_params: &bez_params,
                };
                self.run_v2_geometry_stage(&seg_px, &pseg, &geom_cfg, &mut tm);
            }
        }

        if self.exporter_settings.enable_gradients {
            let _ = fit_region_gradients(&mut self.vector_image, &self.work_img, &pseg.seg_map);
        }
        self.exporter_settings
            .set_num_vector_shapes(self.vector_image.regions.len());
        if self.engine_mode == EngineMode::VectorGraphV2 {
            self.exporter_settings.allow_adaptive_stroke =
                is_aa || self.vector_image.regions.len() > 8;
        }
        tm.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        tm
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

/// Deterministically merges perceptually identical region colors (`ΔE_oklab < max_de`)
/// into the largest-area canonical seed color in `(area desc, index asc)` order.
fn deduplicate_region_colors_oklab(colors: &mut [Color4<u8>], areas: &[usize], max_de: f32) {
    if colors.len() < 2 || max_de <= 0.0 {
        return;
    }
    let mut order: Vec<usize> = (0..colors.len()).collect();
    order.sort_by(|&a, &b| {
        let aa = areas.get(a).copied().unwrap_or(0);
        let ab = areas.get(b).copied().unwrap_or(0);
        ab.cmp(&aa).then_with(|| a.cmp(&b))
    });

    let max_de_sq = max_de * max_de;
    let mut seeds: Vec<(Color4<u8>, [f32; 4])> = Vec::new();
    for idx in order {
        let col = colors[idx];
        let lab = kurva_lab_core::oklab::bgra_u8_to_oklaba_f32(col);
        let mut matched: Option<Color4<u8>> = None;
        let mut best_d2 = max_de_sq;
        for &(seed_col, seed_lab) in &seeds {
            if (lab[3] - seed_lab[3]).abs() > 0.02 {
                continue;
            }
            let d2 = kurva_lab_core::oklab::oklaba_dist_sq_f32(lab, seed_lab);
            if d2 < best_d2 {
                best_d2 = d2;
                matched = Some(seed_col);
            }
        }
        if let Some(canon) = matched {
            colors[idx] = canon;
        } else {
            seeds.push((col, lab));
        }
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

    #[test]
    fn dedup_merges_one_rgb_duplicates_and_keeps_distinct_colors() {
        let mut colors = vec![
            Color4::new(40, 35, 37, 255),    // #252328 (largest black)
            Color4::new(39, 35, 38, 255),    // #262327 (±1 RGB duplicate)
            Color4::new(39, 35, 37, 255),    // #252327 (±1 RGB duplicate)
            Color4::new(45, 122, 238, 255),  // orange
            Color4::new(200, 232, 255, 255), // cream
        ];
        let areas = [5000usize, 800, 300, 4000, 9000];
        deduplicate_region_colors_oklab(&mut colors, &areas, 0.015);
        assert_eq!(colors[0], colors[1]);
        assert_eq!(colors[0], colors[2]);
        assert_ne!(colors[0], colors[3]);
        assert_ne!(colors[3], colors[4]);
    }
}
