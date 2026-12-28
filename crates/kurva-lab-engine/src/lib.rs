//! End-to-end vectorization pipeline orchestration for `kurva-lab`.

use kurva_lab_color::{EdgeImage, PaletteFinder, flatten, is_transparent, load_from_bgra};
use kurva_lab_core::{
    Array2, Color4, ExporterSettings, Palette, PresetParams, VectorImage, VmVectorizationSettings,
    reset_my_prng_vm,
};
use kurva_lab_export::export_svg;
use kurva_lab_geom::{fit_contours, trace_boundaries};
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

    pub fn load_preset(&mut self, code: usize) -> PixelSegmenterParams {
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

        PixelSegmenterParams {
            max_iterations: p.get_i32("Segmenter::max_iterations", 10).max(0) as usize,
            lambda_initial: p.get_f64("Segmenter::lambda_initial", 0.001),
            lambda_final: p.get_f64("Segmenter::lambda_final", 0.05),
            min_num_pixels: p.get_i32("Segmenter::min_num_pixels", 4).max(0) as usize,
            num_iter_btwn_renum: p.get_i32("Segmenter::num_iter_btwn_renum", 10).max(1) as usize,
            rise_fraction: p.get_f64("Segmenter::rise_fraction", 0.5),
            size_penalty_weight: p.get_f64("Segmenter::size_penalty_weight", 0.0),
            size_penalty_power: p.get_f64("Segmenter::size_penalty_power", 1.0),
            use_over_seg_diag_extr: p.get_i32("Segmenter::use_over_seg_diag_extr", 1) != 0,
        }
    }

    pub fn run_pipeline(&mut self, use_fixed_palette: bool, num_colors: usize, is_aa: bool) {
        reset_my_prng_vm(1);
        let seg_params = self.load_preset(if is_aa { 4 } else { 1 });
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
        self.vector_image = trace_boundaries(&pseg);
        fit_contours(&mut self.vector_image, 0.25);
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
}
