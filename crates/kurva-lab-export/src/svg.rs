//! Exact SVG writer matching `SvgWriter` and `Exporter::emitRegion` in `exporters.cpp`.

use std::fmt::Write;

use kurva_lab_core::{Color4, CurveReference, ExporterSettings, Vec2, VectorImage};

use crate::{compute_non_semantic_z_order, group_regions_by_color};

fn hex_rgb(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0])
}

fn hex_rgba(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0], c.d[3])
}

/// Computes an adaptive same-color stroke width that seals SVG anti-aliasing
/// conflation seams across desktop and mobile viewports without bleeding tiny icons.
///
/// - Tiny assets (`min_dim <= 64`): `0.0` (no adaptive stroke; keeps integer-aligned edges crisp)
/// - Larger assets: `(min_dim / 900.0).clamp(0.35, 1.50)` (e.g. `1086px -> 1.207`)
#[inline]
pub fn adaptive_stroke_width(width: usize, height: usize) -> f64 {
    let min_dim = width.min(height) as f64;
    if min_dim <= 64.0 {
        0.0
    } else {
        (min_dim / 900.0).clamp(0.35, 1.50)
    }
}

fn format_stroke_attrs(
    rgb: &str,
    settings: &ExporterSettings,
    width: usize,
    height: usize,
) -> String {
    if settings.shape_stroking_mode != 0 {
        return String::new();
    }
    let effective_width = if settings.stroke_width <= 0.0 {
        adaptive_stroke_width(width, height)
    } else {
        settings.stroke_width
    };
    if effective_width <= 0.0 {
        return String::new();
    }
    let width_str = format!("{effective_width:.3}");
    if settings.stroke_round_join {
        format!(" stroke=\"#{rgb}\" stroke-width=\"{width_str}\" stroke-linejoin=\"round\"")
    } else {
        format!(" stroke=\"#{rgb}\" stroke-width=\"{width_str}\"")
    }
}

/// Renders `vi` to an SVG 1.1 byte string (LF endings).
///
/// When `settings.use_z_order_stacking` is `false`, output is byte-identical
/// to the legacy `v1.1` grouped writer. When `true`, regions are emitted
/// bottom-to-top in deterministic non-semantic z-order as solid underlayers
/// (no compound hole cutouts).
pub fn export_svg(
    vi: &VectorImage,
    pt_size: (usize, usize),
    settings: &ExporterSettings,
) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n\
<!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 1.1//EN\" \"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd\">\n\
<svg width=\"{}pt\" height=\"{}pt\" viewBox=\"0 0 {} {}\" version=\"1.1\" xmlns=\"http://www.w3.org/2000/svg\">",
        pt_size.0, pt_size.1, vi.width, vi.height
    );

    if settings.use_z_order_stacking {
        let order = compute_non_semantic_z_order(vi, settings, 10);
        out.push_str("\n<g id=\"stacked\">");
        for rid in order {
            let color = vi.regions[rid].color;
            let rgb = hex_rgb(color);
            let op = if color.d[3] > 250 {
                "1.00".to_string()
            } else {
                format!("{:.2}", color.d[3] as f64 / 255.0)
            };
            let stroke_attrs = format_stroke_attrs(&rgb, settings, vi.width, vi.height);
            let _ = write!(
                out,
                "\n<path fill=\"#{rgb}\"{stroke_attrs} opacity=\"{op}\" d=\""
            );
            // Solid underlayer: do not cut compound holes inside parent shapes.
            emit_region_path(vi, rid, false, &mut out);
            out.push_str(" Z\" />");
        }
        out.push_str("\n</g>");
    } else {
        let use_compound = settings.cake_stack_mode == 1 || settings.cake_stack_mode == 2;
        let groups = group_regions_by_color(vi, settings, 10);
        for (color, region_ids) in groups {
            let _ = write!(out, "\n<g id=\"#{}\">", hex_rgba(color));
            let rgb = hex_rgb(color);
            let op = if color.d[3] > 250 {
                "1.00".to_string()
            } else {
                format!("{:.2}", color.d[3] as f64 / 255.0)
            };
            let stroke_attrs = format_stroke_attrs(&rgb, settings, vi.width, vi.height);
            for rid in region_ids {
                let _ = write!(
                    out,
                    "\n<path fill=\"#{rgb}\"{stroke_attrs} opacity=\"{op}\" d=\""
                );
                emit_region_path(vi, rid, use_compound, &mut out);
                out.push_str(" Z\" />");
            }
            out.push_str("\n</g>");
        }
    }
    out.push_str("\n</svg>\n");
    out
}

fn emit_region_path(vi: &VectorImage, rid: usize, use_compound: bool, out: &mut String) {
    let reg = &vi.regions[rid];
    write_curve_refs(vi, &reg.curve_refs, false, out);
    if use_compound {
        for &ch in &reg.children {
            if let Some(child_reg) = vi.regions.get(ch) {
                write_curve_refs(vi, &child_reg.curve_refs, true, out);
            }
        }
    }
}

fn write_curve_refs(vi: &VectorImage, refs: &[CurveReference], reverse: bool, out: &mut String) {
    if refs.is_empty() {
        return;
    }
    let mut first = true;
    let iter: Box<dyn Iterator<Item = &CurveReference>> = if reverse {
        Box::new(refs.iter().rev())
    } else {
        Box::new(refs.iter())
    };
    for cr in iter {
        if cr.curve_type == 0 {
            let mut p0 = vi.nodes[cr.start_node as usize].pos;
            let mut p1 = vi.nodes[cr.end_node as usize].pos;
            if reverse {
                std::mem::swap(&mut p0, &mut p1);
            }
            write_line(out, p0, p1, first);
        } else if let Some(bez) = vi.bezier_curves.get(cr.index as usize) {
            let rev = (cr.curve_type == 2) != reverse;
            let cp = if rev {
                [bez.cp[3], bez.cp[2], bez.cp[1], bez.cp[0]]
            } else {
                bez.cp
            };
            write_curve(out, &cp, first);
        }
        first = false;
    }
}

#[inline]
fn point_to_line_dist_sq(p: Vec2<f64>, a: Vec2<f64>, b: Vec2<f64>) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-18 {
        let ex = p.x - a.x;
        let ey = p.y - a.y;
        ex * ex + ey * ey
    } else {
        let cross = (p.x - a.x) * dy - (p.y - a.y) * dx;
        (cross * cross) / len_sq
    }
}

fn write_line(out: &mut String, p0: Vec2<f64>, p1: Vec2<f64>, move_to: bool) {
    if move_to {
        let _ = write!(out, " M {:.2} {:.2}", p0.x, p0.y);
    }
    if (p1.y - p0.y).abs() < 0.005 {
        let _ = write!(out, " H {:.2}", p1.x);
    } else if (p1.x - p0.x).abs() < 0.005 {
        let _ = write!(out, " V {:.2}", p1.y);
    } else {
        let _ = write!(out, " L {:.2} {:.2}", p1.x, p1.y);
    }
}

fn write_curve(out: &mut String, cp: &[Vec2<f64>; 4], move_to: bool) {
    const COLLINEAR_TOL_SQ: f64 = 0.02 * 0.02;
    if point_to_line_dist_sq(cp[1], cp[0], cp[3]) <= COLLINEAR_TOL_SQ
        && point_to_line_dist_sq(cp[2], cp[0], cp[3]) <= COLLINEAR_TOL_SQ
    {
        write_line(out, cp[0], cp[3], move_to);
        return;
    }
    if move_to {
        let _ = write!(out, " M {:.2} {:.2}", cp[0].x, cp[0].y);
    }
    let _ = write!(
        out,
        " C {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
        cp[1].x, cp[1].y, cp[2].x, cp[2].y, cp[3].x, cp[3].y
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_stroke_disabled_for_tiny_assets() {
        assert_eq!(adaptive_stroke_width(16, 16), 0.0);
        assert_eq!(adaptive_stroke_width(64, 128), 0.0);

        let settings = ExporterSettings {
            shape_stroking_mode: 0,
            stroke_width: 0.0,
            stroke_round_join: true,
            ..ExporterSettings::default()
        };
        assert_eq!(format_stroke_attrs("000000", &settings, 16, 16), "");
    }

    #[test]
    fn adaptive_stroke_kept_for_larger_assets() {
        assert!((adaptive_stroke_width(128, 128) - 0.35).abs() < 1e-12);
        assert!((adaptive_stroke_width(1086, 1448) - (1086.0 / 900.0)).abs() < 1e-12);
        assert!((adaptive_stroke_width(2000, 2000) - 1.50).abs() < 1e-12);

        let settings = ExporterSettings {
            shape_stroking_mode: 0,
            stroke_width: 0.0,
            stroke_round_join: true,
            ..ExporterSettings::default()
        };
        assert_eq!(
            format_stroke_attrs("000000", &settings, 128, 128),
            " stroke=\"#000000\" stroke-width=\"0.350\" stroke-linejoin=\"round\""
        );
    }

    #[test]
    fn explicit_stroke_width_overrides_tiny_asset_guard() {
        let settings = ExporterSettings {
            shape_stroking_mode: 0,
            stroke_width: 0.5,
            stroke_round_join: false,
            ..ExporterSettings::default()
        };
        assert_eq!(
            format_stroke_attrs("ff0000", &settings, 16, 16),
            " stroke=\"#ff0000\" stroke-width=\"0.500\""
        );
    }

    #[test]
    fn mixed_line_and_collinear_cubic_demotion() {
        let mut s = String::new();
        write_line(&mut s, Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), true);
        write_line(&mut s, Vec2::new(10.0, 0.0), Vec2::new(10.0, 5.0), false);
        write_line(&mut s, Vec2::new(10.0, 5.0), Vec2::new(2.0, 1.0), false);
        assert_eq!(s, " M 0.00 0.00 H 10.00 V 5.00 L 2.00 1.00");

        let mut sc = String::new();
        let cp = [
            Vec2::new(0.0, 0.0),
            Vec2::new(3.0, 0.01),
            Vec2::new(6.0, -0.01),
            Vec2::new(9.0, 0.0),
        ];
        write_curve(&mut sc, &cp, true);
        assert_eq!(sc, " M 0.00 0.00 H 9.00");
    }
}
