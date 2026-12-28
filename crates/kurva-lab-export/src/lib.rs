//! Vector format exporters (SVG, EPS, AI, PDF, DXF) for `kurva-lab`.

pub mod ai;
pub mod dxf;
pub mod eps;
pub mod pdf;
pub mod svg;

use kurva_lab_core::{Color4, ExporterSettings, VectorImage};

pub use ai::export_ai;
pub use dxf::export_dxf;
pub use eps::export_eps;
pub use pdf::export_pdf;
pub use svg::export_svg;

/// Groups visible regions by RGBA color in **first-seen order** (matching `groupRegionsByColor()`).
///
/// Regions with alpha `<= alpha_threshold` are skipped (`10` for SVG/PDF, `50` for EPS/AI/DXF).
pub fn group_regions_by_color(
    vi: &VectorImage,
    settings: &ExporterSettings,
    alpha_threshold: u8,
) -> Vec<(Color4<u8>, Vec<usize>)> {
    let mut groups: Vec<(Color4<u8>, Vec<usize>)> = Vec::new();
    for (rid, reg) in vi.regions.iter().enumerate() {
        if !settings.is_shape_visible(rid) || reg.color.d[3] <= alpha_threshold {
            continue;
        }
        if let Some((_, list)) = groups.iter_mut().find(|(c, _)| *c == reg.color) {
            list.push(rid);
        } else {
            groups.push((reg.color, vec![rid]));
        }
    }
    groups
}
