//! End-to-end vectorization pipeline orchestration for `kurva-lab`.

use kurva_lab_color::{EdgeImage, PaletteFinder, flatten, is_transparent, load_from_bgra};
use kurva_lab_core::{
    Array2, Color4, ExporterSettings, Palette, PresetParams, VectorImage, VmVectorizationSettings,
    reset_my_prng_vm,
};
use kurva_lab_export::{export_ai, export_dxf, export_eps, export_pdf, export_svg};
use kurva_lab_geom::{
    BezierFitterParams, ContourSmootherParams, fit_contours_ex, smooth_contours,
    smooth_contours_aa, trace_boundaries_ex,
};
use kurva_lab_segment::{PixelSegmenterParams, init_pixel_segmentation, run_over_segmentation};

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
            lambda_initial: p.get_f64("Segmenter::lambda_initial", 0.001),
            lambda_final: p.get_f64("Segmenter::lambda_final", 0.05),
            min_num_pixels: p.get_i32("Segmenter::min_num_pixels", 4).max(0) as usize,
            num_iter_btwn_renum: p.get_i32("Segmenter::num_iter_btwn_renum", 10).max(1) as usize,
            rise_fraction: p.get_f64("Segmenter::rise_fraction", 0.5),
            size_penalty_weight: p.get_f64("Segmenter::size_penalty_weight", 0.0),
            size_penalty_power: p.get_f64("Segmenter::size_penalty_power", 1.0),
            use_over_seg_diag_extr: p.get_i32("Segmenter::use_over_seg_diag_extr", 1) != 0,
        };
        let smooth = ContourSmootherParams::from_preset(&p);
        let bez = BezierFitterParams {
            max_iterations: p.get_i32("BezierFitter::max_iterations", 10).max(0) as usize,
            stat_thresh_initial: p.get_f64("BezierFitter::stat_thresh_initial", 0.0001),
            stat_thresh_final: p.get_f64("BezierFitter::stat_thresh_final", 0.5),
            ramp_fraction: 0.5,
        };
        (seg, smooth, bez)
    }

    pub fn run_pipeline(&mut self, use_fixed_palette: bool, num_colors: usize, is_aa: bool) {
        reset_my_prng_vm(1);
        let (seg_params, smooth_params, bez_params) = self.load_preset(if is_aa { 4 } else { 2 });
        if (self.settings.transparency_mode == 1 || self.settings.transparency_mode == 2)
            && is_transparent(&self.raw_img)
        {
            let bg = self.settings.background_color.to_color4_u8();
            self.work_img = flatten(&self.raw_img, bg);
        } else {
            self.work_img = self.raw_img.clone();
        }
        self.edge_image.update(&self.work_img);
        self.palette = self.palette_finder.execute(
            use_fixed_palette,
            num_colors,
            &self.work_img,
            &self.edge_image,
            is_aa,
        );
        let mut pseg = init_pixel_segmentation(&self.work_img, &self.palette);
        if !use_fixed_palette || is_aa {
            run_over_segmentation(&mut pseg, &self.work_img, &seg_params, is_aa);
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
