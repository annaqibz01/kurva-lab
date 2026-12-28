//! Exact SVG writer matching `SvgWriter` and `Exporter::emitRegion` in `exporters.cpp`.

use std::fmt::Write;

use kurva_lab_core::{Color4, CurveReference, ExporterSettings, Vec2, VectorImage};

use crate::group_regions_by_color;

fn hex_rgb(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0])
}

fn hex_rgba(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0], c.d[3])
}

/// Renders `vi` to an exact SVG 1.1 byte string (LF endings).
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
        for rid in region_ids {
            if settings.shape_stroking_mode == 0 {
                let _ = write!(
                    out,
                    "\n<path fill=\"#{rgb}\" stroke=\"#{rgb}\" stroke-width=\"0.09375\" opacity=\"{op}\" d=\""
                );
            } else {
                let _ = write!(out, "\n<path fill=\"#{rgb}\" opacity=\"{op}\" d=\"");
            }
            emit_region_path(vi, rid, use_compound, &mut out);
            out.push_str(" Z\" />");
        }
        out.push_str("\n</g>");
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

fn write_line(out: &mut String, p0: Vec2<f64>, p1: Vec2<f64>, move_to: bool) {
    if move_to {
        let _ = write!(out, " M {:.2} {:.2}", p0.x, p0.y);
    }
    let _ = write!(out, " L {:.2} {:.2}", p1.x, p1.y);
}

fn write_curve(out: &mut String, cp: &[Vec2<f64>; 4], move_to: bool) {
    if move_to {
        let _ = write!(out, " M {:.2} {:.2}", cp[0].x, cp[0].y);
    }
    let _ = write!(
        out,
        " C {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
        cp[1].x, cp[1].y, cp[2].x, cp[2].y, cp[3].x, cp[3].y
    );
}
