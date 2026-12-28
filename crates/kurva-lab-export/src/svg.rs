//! Exact SVG writer matching `SvgWriter` in `exporters.cpp`.

use std::fmt::Write;

use kurva_lab_core::{Color4, ExporterSettings, Vec2, VectorImage};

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

    let groups = group_regions_by_color(vi, settings, 10);
    for (color, region_ids) in groups {
        let _ = write!(out, "\n<g id=\"#{}\">", hex_rgba(color));
        let rgb = hex_rgb(color);
        let op = if color.d[3] > 250 {
            "1.00".to_string()
        } else {
            format!("{:.2}", color.d[3] as f64 / 255.0)
        };
        if settings.shape_stroking_mode == 0 {
            let _ = write!(
                out,
                "\n<path fill=\"#{rgb}\" stroke=\"#{rgb}\" stroke-width=\"0.09375\" opacity=\"{op}\" d=\""
            );
        } else {
            let _ = write!(out, "\n<path fill=\"#{rgb}\" opacity=\"{op}\" d=\"");
        }
        for rid in region_ids {
            write_region_path(vi, rid, &mut out);
        }
        out.push_str(" Z\" />\n</g>");
    }
    out.push_str("\n</svg>\n");
    out
}

fn write_region_path(vi: &VectorImage, rid: usize, out: &mut String) {
    let reg = &vi.regions[rid];
    let mut started = false;
    if reg.curve_refs.is_empty() {
        let n = reg.node_indices.len();
        if n < 2 {
            return;
        }
        for i in 0..n {
            let p0 = vi.nodes[reg.node_indices[i]].pos;
            let p1 = vi.nodes[reg.node_indices[(i + 1) % n]].pos;
            write_line(out, p0, p1, &mut started);
        }
        return;
    }

    for cr in &reg.curve_refs {
        if cr.curve_type == 0 {
            let p0 = vi.nodes[cr.start_node as usize].pos;
            let p1 = vi.nodes[cr.end_node as usize].pos;
            write_line(out, p0, p1, &mut started);
        } else if let Some(bez) = vi.bezier_curves.get(cr.index as usize) {
            let cp = if cr.curve_type == 2 {
                [bez.cp[3], bez.cp[2], bez.cp[1], bez.cp[0]]
            } else {
                bez.cp
            };
            write_curve(out, &cp, &mut started);
        }
    }
}

fn write_line(out: &mut String, p0: Vec2<f64>, p1: Vec2<f64>, started: &mut bool) {
    if !*started {
        let _ = write!(out, " M {:.2} {:.2}", p0.x, p0.y);
        *started = true;
    }
    let _ = write!(out, " L {:.2} {:.2}", p1.x, p1.y);
}

fn write_curve(out: &mut String, cp: &[Vec2<f64>; 4], started: &mut bool) {
    if !*started {
        let _ = write!(out, " M {:.2} {:.2}", cp[0].x, cp[0].y);
        *started = true;
    }
    let _ = write!(
        out,
        " C {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
        cp[1].x, cp[1].y, cp[2].x, cp[2].y, cp[3].x, cp[3].y
    );
}
