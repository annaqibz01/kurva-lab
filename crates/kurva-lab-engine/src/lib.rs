//! End-to-end vectorization pipeline orchestration for `kurva-lab`.

use kurva_lab_color::{EdgeImage, PaletteFinder, flatten, is_transparent, load_from_bgra};
use kurva_lab_core::{
    Array2, Color4, ExporterSettings, Palette, VectorImage, VmVectorizationSettings,
    reset_my_prng_vm,
};
use kurva_lab_export::export_svg;
use kurva_lab_geom::{fit_contours, trace_boundaries};
use kurva_lab_segment::init_pixel_segmentation;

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

    pub fn run_pipeline(&mut self, use_fixed_palette: bool, num_colors: usize, is_aa: bool) {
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
        self.palette = self.palette_finder.execute(
            use_fixed_palette,
            num_colors,
            &self.work_img,
            &self.edge_image,
            is_aa,
        );
        let pseg = init_pixel_segmentation(&self.work_img, &self.palette);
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
