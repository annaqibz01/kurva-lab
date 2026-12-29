//! Exact SVG writer matching `SvgWriter` and `Exporter::emitRegion` in `exporters.cpp`.

use std::fmt::Write;

use kurva_lab_core::{Color4, CurveReference, ExporterSettings, RegionGradient, Vec2, VectorImage};

use crate::{compute_non_semantic_z_order, group_regions_by_color};

fn hex_rgb(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0])
}

fn hex_rgba(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0], c.d[3])
}

/// Writes `<defs>` containing `userSpaceOnUse` 2-stop or 3-stop gradients.
/// Returns `true` if any gradient was emitted.
fn write_gradient_defs(vi: &VectorImage, out: &mut String) -> bool {
    let mut has_any = false;
    for (rid, reg) in vi.regions.iter().enumerate() {
        let Some(grad) = reg.gradient else {
            continue;
        };
        if !has_any {
            out.push_str("\n<defs>");
            has_any = true;
        }
        match grad {
            RegionGradient::Linear {
                x1,
                y1,
                x2,
                y2,
                c0,
                mid,
                c1,
            } => {
                let _ = write!(
                    out,
                    "\n<linearGradient id=\"g{rid}\" gradientUnits=\"userSpaceOnUse\" x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\"><stop offset=\"0%\" stop-color=\"#{}\"/>",
                    hex_rgb(c0),
                );
                if let Some((t, cm)) = mid {
                    let _ = write!(
                        out,
                        "<stop offset=\"{:.0}%\" stop-color=\"#{}\"/>",
                        (t * 100.0).clamp(1.0, 99.0),
                        hex_rgb(cm)
                    );
                }
                let _ = write!(
                    out,
                    "<stop offset=\"100%\" stop-color=\"#{}\"/></linearGradient>",
                    hex_rgb(c1)
                );
            }
            RegionGradient::Radial {
                cx,
                cy,
                r,
                c0,
                mid,
                c1,
            } => {
                let _ = write!(
                    out,
                    "\n<radialGradient id=\"g{rid}\" gradientUnits=\"userSpaceOnUse\" cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r:.2}\"><stop offset=\"0%\" stop-color=\"#{}\"/>",
                    hex_rgb(c0),
                );
                if let Some((t, cm)) = mid {
                    let _ = write!(
                        out,
                        "<stop offset=\"{:.0}%\" stop-color=\"#{}\"/>",
                        (t * 100.0).clamp(1.0, 99.0),
                        hex_rgb(cm)
                    );
                }
                let _ = write!(
                    out,
                    "<stop offset=\"100%\" stop-color=\"#{}\"/></radialGradient>",
                    hex_rgb(c1)
                );
            }
        }
    }
    if has_any {
        out.push_str("\n</defs>");
    }
    has_any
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
    path_alpha: u8,
    settings: &ExporterSettings,
    width: usize,
    height: usize,
) -> String {
    if settings.shape_stroking_mode != 0 {
        return String::new();
    }
    let effective_width = if settings.stroke_width <= 0.0 {
        if !settings.allow_adaptive_stroke || path_alpha <= 250 {
            return String::new();
        }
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
    let has_grads = settings.enable_gradients && write_gradient_defs(vi, &mut out);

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
            let is_grad = has_grads && vi.regions[rid].gradient.is_some();
            if is_grad {
                let _ = write!(out, "\n<path fill=\"url(#g{rid})\" opacity=\"{op}\" d=\"");
            } else {
                let stroke_attrs =
                    format_stroke_attrs(&rgb, color.d[3], settings, vi.width, vi.height);
                let _ = write!(
                    out,
                    "\n<path fill=\"#{rgb}\"{stroke_attrs} opacity=\"{op}\" d=\""
                );
            }
            // Solid underlayer: do not cut compound holes inside parent shapes.
            let tol_sq = settings.max_geom_err_px * settings.max_geom_err_px;
            emit_region_path(vi, rid, false, tol_sq, &mut out);
            out.push_str("Z\" />");
        }
        out.push_str("\n</g>");
    } else {
        let use_compound = settings.cake_stack_mode == 1 || settings.cake_stack_mode == 2;
        let tol_sq = settings.max_geom_err_px * settings.max_geom_err_px;
        let groups = group_regions_by_color(vi, settings, 10);
        for (color, region_ids) in groups {
            let _ = write!(out, "\n<g id=\"#{}\">", hex_rgba(color));
            let rgb = hex_rgb(color);
            let op = if color.d[3] > 250 {
                "1.00".to_string()
            } else {
                format!("{:.2}", color.d[3] as f64 / 255.0)
            };
            let stroke_attrs = format_stroke_attrs(&rgb, color.d[3], settings, vi.width, vi.height);
            for rid in region_ids {
                let is_grad = has_grads && vi.regions[rid].gradient.is_some();
                if is_grad {
                    let _ = write!(out, "\n<path fill=\"url(#g{rid})\" opacity=\"{op}\" d=\"");
                } else {
                    let _ = write!(
                        out,
                        "\n<path fill=\"#{rgb}\"{stroke_attrs} opacity=\"{op}\" d=\""
                    );
                }
                emit_region_path(vi, rid, use_compound, tol_sq, &mut out);
                out.push_str("Z\" />");
            }
            out.push_str("\n</g>");
        }
    }
    out.push_str("\n</svg>\n");
    out
}

fn emit_region_path(
    vi: &VectorImage,
    rid: usize,
    use_compound: bool,
    tol_sq: f64,
    out: &mut String,
) {
    let reg = &vi.regions[rid];
    write_curve_refs(vi, &reg.curve_refs, false, tol_sq, out);
    if use_compound {
        for &ch in &reg.children {
            if let Some(child_reg) = vi.regions.get(ch) {
                write_curve_refs(vi, &child_reg.curve_refs, true, tol_sq, out);
            }
        }
    }
}

#[inline]
fn to_q(v: f64) -> i64 {
    if v.is_finite() {
        (v * 100.0).round() as i64
    } else {
        0
    }
}

/// Appends a quantized `1/100 px` coordinate without trailing `.00`/`0` or `-0`.
/// Omits the separator space when `q < 0` or immediately after a command letter.
#[inline]
fn fmt_q(out: &mut String, q: i64, need_space: bool) {
    if need_space && q >= 0 {
        out.push(' ');
    }
    if q == 0 {
        out.push('0');
        return;
    }
    if q < 0 {
        out.push('-');
    }
    let abs = q.unsigned_abs();
    let int_part = abs / 100;
    let frac = abs % 100;
    let _ = write!(out, "{int_part}");
    if frac != 0 {
        out.push('.');
        if frac < 10 {
            out.push('0');
            let _ = write!(out, "{frac}");
        } else if frac.is_multiple_of(10) {
            let _ = write!(out, "{}", frac / 10);
        } else {
            let _ = write!(out, "{frac}");
        }
    }
}

/// Integer-quantized cursor (`1/100 px`) preventing floating-point drift across relative SVG commands.
#[derive(Debug, Clone, Copy, Default)]
struct PathCursor {
    cx: i64,
    cy: i64,
    last_cmd: u8,
}

impl PathCursor {
    fn move_to(&mut self, out: &mut String, p0: Vec2<f64>) {
        let qx = to_q(p0.x);
        let qy = to_q(p0.y);
        out.push('M');
        fmt_q(out, qx, false);
        fmt_q(out, qy, true);
        self.cx = qx;
        self.cy = qy;
        self.last_cmd = b'M';
    }

    fn write_cmd(&mut self, out: &mut String, cmd: u8) -> bool {
        if self.last_cmd == cmd {
            true // Omitting repeated command letter; first positive number needs a space.
        } else {
            out.push(cmd as char);
            self.last_cmd = cmd;
            false
        }
    }

    fn line_to(&mut self, out: &mut String, p0: Vec2<f64>, p1: Vec2<f64>, is_move: bool) {
        if is_move {
            self.move_to(out, p0);
        }
        let tx = to_q(p1.x);
        let ty = to_q(p1.y);
        let dx = tx - self.cx;
        let dy = ty - self.cy;
        if dx == 0 && dy == 0 {
            return;
        }
        if dy == 0 {
            let sp = self.write_cmd(out, b'h');
            fmt_q(out, dx, sp);
        } else if dx == 0 {
            let sp = self.write_cmd(out, b'v');
            fmt_q(out, dy, sp);
        } else {
            let sp = self.write_cmd(out, b'l');
            fmt_q(out, dx, sp);
            fmt_q(out, dy, true);
        }
        self.cx = tx;
        self.cy = ty;
    }

    fn curve_to(
        &mut self,
        out: &mut String,
        cp: &[Vec2<f64>; 4],
        collinear_tol_sq: f64,
        is_move: bool,
    ) {
        if point_to_line_dist_sq(cp[1], cp[0], cp[3]) <= collinear_tol_sq
            && point_to_line_dist_sq(cp[2], cp[0], cp[3]) <= collinear_tol_sq
        {
            self.line_to(out, cp[0], cp[3], is_move);
            return;
        }
        if is_move {
            self.move_to(out, cp[0]);
        }
        let q1x = to_q(cp[1].x);
        let q1y = to_q(cp[1].y);
        let q2x = to_q(cp[2].x);
        let q2y = to_q(cp[2].y);
        let q3x = to_q(cp[3].x);
        let q3y = to_q(cp[3].y);

        let sp = self.write_cmd(out, b'c');
        fmt_q(out, q1x - self.cx, sp);
        fmt_q(out, q1y - self.cy, true);
        fmt_q(out, q2x - self.cx, true);
        fmt_q(out, q2y - self.cy, true);
        fmt_q(out, q3x - self.cx, true);
        fmt_q(out, q3y - self.cy, true);
        self.cx = q3x;
        self.cy = q3y;
    }
}

fn write_curve_refs(
    vi: &VectorImage,
    refs: &[CurveReference],
    reverse: bool,
    collinear_tol_sq: f64,
    out: &mut String,
) {
    if refs.is_empty() {
        return;
    }
    let mut cursor = PathCursor::default();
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
            cursor.line_to(out, p0, p1, first);
        } else if let Some(bez) = vi.bezier_curves.get(cr.index as usize) {
            let rev = (cr.curve_type == 2) != reverse;
            let cp = if rev {
                [bez.cp[3], bez.cp[2], bez.cp[1], bez.cp[0]]
            } else {
                bez.cp
            };
            cursor.curve_to(out, &cp, collinear_tol_sq, first);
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
        assert_eq!(format_stroke_attrs("000000", 255, &settings, 16, 16), "");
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
            format_stroke_attrs("000000", 255, &settings, 128, 128),
            " stroke=\"#000000\" stroke-width=\"0.350\" stroke-linejoin=\"round\""
        );
        // Semi-transparent paths skip adaptive stroke to avoid alpha-blended halo bloat.
        assert_eq!(format_stroke_attrs("803200", 128, &settings, 128, 128), "");
        let sharp_settings = ExporterSettings {
            allow_adaptive_stroke: false,
            ..settings
        };
        assert_eq!(
            format_stroke_attrs("143cb4", 255, &sharp_settings, 128, 128),
            ""
        );
    }

    #[test]
    fn explicit_stroke_width_overrides_tiny_asset_guard() {
        let settings = ExporterSettings {
            shape_stroking_mode: 0,
            stroke_width: 0.5,
            stroke_round_join: false,
            allow_adaptive_stroke: false,
            ..ExporterSettings::default()
        };
        assert_eq!(
            format_stroke_attrs("ff0000", 128, &settings, 16, 16),
            " stroke=\"#ff0000\" stroke-width=\"0.500\""
        );
    }

    #[test]
    fn mixed_line_and_collinear_cubic_demotion() {
        let mut s = String::new();
        let mut cur = PathCursor::default();
        cur.line_to(&mut s, Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), true);
        cur.line_to(&mut s, Vec2::new(10.0, 0.0), Vec2::new(10.0, 5.0), false);
        cur.line_to(&mut s, Vec2::new(10.0, 5.0), Vec2::new(2.0, 1.0), false);
        assert_eq!(s, "M0 0h10v5l-8-4");

        let mut sc = String::new();
        let mut cur2 = PathCursor::default();
        let cp = [
            Vec2::new(0.0, 0.0),
            Vec2::new(3.0, 0.01),
            Vec2::new(6.0, -0.01),
            Vec2::new(9.0, 0.0),
        ];
        cur2.curve_to(&mut sc, &cp, 0.02 * 0.02, true);
        assert_eq!(sc, "M0 0h9");
    }

    #[test]
    fn compact_relative_formatting_no_drift() {
        let mut s = String::new();
        let mut cur = PathCursor::default();
        let c1 = [
            Vec2::new(1.234, 2.501),
            Vec2::new(2.234, 3.501),
            Vec2::new(3.234, 3.501),
            Vec2::new(4.234, 2.501),
        ];
        let c2 = [
            Vec2::new(4.234, 2.501),
            Vec2::new(5.234, 1.501),
            Vec2::new(6.234, 1.501),
            Vec2::new(7.234, 2.501),
        ];
        cur.curve_to(&mut s, &c1, 0.02 * 0.02, true);
        cur.curve_to(&mut s, &c2, 0.02 * 0.02, false);
        // Repeated `c` is elided, decimals trimmed, no `-0`, and integer cursor stays exact.
        assert_eq!(s, "M1.23 2.5c1 1 2 1 3 0 1-1 2-1 3 0");
        assert_eq!((cur.cx, cur.cy), (723, 250));
    }
}
