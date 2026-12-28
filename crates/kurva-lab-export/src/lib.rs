//! Vector format exporters (SVG, EPS, AI, PDF, DXF) for `kurva-lab`.

pub mod ai;
pub mod dxf;
pub mod eps;
pub mod pdf;
pub mod svg;
pub mod z_order;

use kurva_lab_core::{Color4, ExporterSettings, VectorImage};

pub use ai::export_ai;
pub use dxf::export_dxf;
pub use eps::export_eps;
pub use pdf::export_pdf;
pub use svg::{adaptive_stroke_width, export_svg};
pub use z_order::compute_non_semantic_z_order;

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

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::Region;

    #[test]
    fn groups_by_first_seen_color_and_filters_alpha() {
        let mut vi = VectorImage::default();
        let red = Color4::new(0, 0, 255, 255);
        let blue = Color4::new(255, 0, 0, 255);
        let hidden = Color4::new(0, 255, 0, 5);
        vi.regions.push(Region {
            id: 0,
            color: red,
            ..Region::default()
        });
        vi.regions.push(Region {
            id: 1,
            color: hidden,
            ..Region::default()
        });
        vi.regions.push(Region {
            id: 2,
            color: blue,
            ..Region::default()
        });
        vi.regions.push(Region {
            id: 3,
            color: red,
            ..Region::default()
        });
        let settings = ExporterSettings::default();
        let groups = group_regions_by_color(&vi, &settings, 10);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0], (red, vec![0, 3]));
        assert_eq!(groups[1], (blue, vec![2]));
    }
}
