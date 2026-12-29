//! Exact EPS writer matching `EpsWriter` in `exporters.cpp`.

use std::fmt::Write;

use kurva_lab_core::{Color4, CurveReference, ExporterSettings, INV_255_F32, Vec2, VectorImage};

use crate::group_regions_by_color;

fn pt_flip(p: Vec2<f64>, im: (usize, usize), pt: (usize, usize)) -> (f64, f64) {
    let x = pt.0 as f64 * p.x / im.0 as f64;
    let y = (im.1 as f64 - p.y) * pt.1 as f64 / im.1 as f64;
    (x, y)
}

/// Renders `vi` to an EPS 3.0 string (LF endings).
pub fn export_eps(
    vi: &VectorImage,
    pt_size: (usize, usize),
    settings: &ExporterSettings,
) -> String {
    let mut out = String::new();
    let im = (vi.width, vi.height);
    let verbose = settings.eps_compatibility_mode == 1;

    let _ = write!(
        out,
        "%!PS-Adobe-3.0 EPSF-3.0\n\
%%CreationDate: Mon Dec 28 00:00:00 2026\n\
%%LanguageLevel: 3\n\
%%BoundingBox: 0 0 {} {}\n\
%%EndComments\n",
        pt_size.0, pt_size.1
    );
    if !verbose {
        let _ = write!(
            out,
            "/mt {{ moveto }} def\n\
/ct {{ curveto }} def\n\
/lt {{ lineto }} def\n\
/np {{ newpath }} def\n\
/cp {{ closepath }} def\n\
/sc {{ setrgbcolor }} def\n\
/er {{ gsave fill grestore {} setlinewidth stroke }} def\n\
/lw {{ setlinewidth }} def\n",
            kurva_lab_core::LEGACY_SEAM_STROKE_PX
        );
    }

    let use_compound = settings.cake_stack_mode == 1 || settings.cake_stack_mode == 2;
    let groups = group_regions_by_color(vi, settings, 50);
    for (color, region_ids) in groups {
        out.push_str(if verbose { "newpath\n" } else { "np\n" });
        for rid in region_ids {
            let reg = &vi.regions[rid];
            write_curve_refs(vi, &reg.curve_refs, false, im, pt_size, verbose, &mut out);
            if use_compound {
                for &ch in &reg.children {
                    if let Some(child_reg) = vi.regions.get(ch) {
                        write_curve_refs(
                            vi,
                            &child_reg.curve_refs,
                            true,
                            im,
                            pt_size,
                            verbose,
                            &mut out,
                        );
                    }
                }
            }
        }
        write_paint_block(&mut out, settings, color);
    }
    out.push_str("%%EOF\n");
    out
}

fn write_paint_block(out: &mut String, settings: &ExporterSettings, c: Color4<u8>) {
    let verbose = settings.eps_compatibility_mode == 1;
    let rf = (c.d[2] as f32 * INV_255_F32) as f64;
    let gf = (c.d[1] as f32 * INV_255_F32) as f64;
    let bf = (c.d[0] as f32 * INV_255_F32) as f64;
    out.push_str(if verbose { "closepath\n" } else { "cp\n" });
    let _ = writeln!(
        out,
        "{rf:.3} {gf:.3} {bf:.3}{}",
        if verbose { " setrgbcolor" } else { " sc" }
    );
    if settings.shape_stroking_mode == 0 {
        if verbose {
            let _ = writeln!(
                out,
                "gsave fill grestore {} setlinewidth stroke",
                kurva_lab_core::LEGACY_SEAM_STROKE_PX
            );
        } else {
            out.push_str("er\n");
        }
    } else {
        out.push_str("fill\n");
    }
}

fn write_curve_refs(
    vi: &VectorImage,
    refs: &[CurveReference],
    reverse: bool,
    im: (usize, usize),
    pt: (usize, usize),
    verbose: bool,
    out: &mut String,
) {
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
            let (x0, y0) = pt_flip(p0, im, pt);
            let (x1, y1) = pt_flip(p1, im, pt);
            if first {
                let _ = writeln!(
                    out,
                    "{x0:.2} {y0:.2}{}",
                    if verbose { " moveto" } else { " mt" }
                );
            }
            let _ = writeln!(
                out,
                "{x1:.2} {y1:.2}{}",
                if verbose { " lineto" } else { " lt" }
            );
        } else if let Some(bez) = vi.bezier_curves.get(cr.index as usize) {
            let rev = (cr.curve_type == 2) != reverse;
            let cp = if rev {
                [bez.cp[3], bez.cp[2], bez.cp[1], bez.cp[0]]
            } else {
                bez.cp
            };
            let (x0, y0) = pt_flip(cp[0], im, pt);
            let (x1, y1) = pt_flip(cp[1], im, pt);
            let (x2, y2) = pt_flip(cp[2], im, pt);
            let (x3, y3) = pt_flip(cp[3], im, pt);
            if first {
                let _ = writeln!(
                    out,
                    "{x0:.2} {y0:.2}{}",
                    if verbose { " moveto" } else { " mt" }
                );
            }
            let _ = writeln!(
                out,
                "{x1:.2} {y1:.2} {x2:.2} {y2:.2} {x3:.2} {y3:.2}{}",
                if verbose { " curveto" } else { " ct" }
            );
        }
        first = false;
    }
}
