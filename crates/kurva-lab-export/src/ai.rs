//! Exact Adobe Illustrator (AI5) writer matching `AiWriter` in `exporters.cpp`.

use std::fmt::Write;

use kurva_lab_core::{CurveReference, ExporterSettings, INV_255_F32, Vec2, VectorImage};

use crate::group_regions_by_color;

fn pt_flip(p: Vec2<f64>, im: (usize, usize), pt: (usize, usize)) -> (f64, f64) {
    let x = pt.0 as f64 * p.x / im.0 as f64;
    let y = (im.1 as f64 - p.y) * pt.1 as f64 / im.1 as f64;
    (x, y)
}

/// Renders `vi` to an exact AI5 byte string (LF endings, preserves `%%AI3_PaperRect:0 0W H` quirk).
pub fn export_ai(vi: &VectorImage, pt_size: (usize, usize), settings: &ExporterSettings) -> String {
    let mut out = String::new();
    let im = (vi.width, vi.height);
    let _ = write!(
        out,
        "%!PS-Adobe-3.0\n\
%%Creator: GNU libplot drawing library 4.1\n\
%%For: (Unknown) (Unknown)\n\
%%Title: (Untitled)\n\
%%CreationDate: \n\
%%BoundingBox: 0 0 {0} {1}\n\
%%HiResBoundingBox: 0.0000 0.0000 {2:.2} {3:.2}\n\
%%DocumentProcessColors: Cyan Magenta Yellow Black\n\
%%DocumentFonts: \n\
%%DocumentNeededResources: procset Adobe_level2_AI5 1.0 0\n\
%%+ procset Adobe_typography_AI5 1.0 0\n\
%%+ procset Adobe_Illustrator_AI6_vars Adobe_Illustrator_AI6\n\
%%+ procset Adobe_Illustrator_AI5 1.0 0\n\
%AI5_FileFormat 3\n\
%AI3_ColorUsage: Color\n\
%AI7_ImageSettings: 0\n\
%AI3_DocumentPreview: None\n\
%AI5_ArtSize: {0} {1}\n\
%AI5_RulerUnits: 0\n\
%AI5_ArtFlags: 1 0 0 1 0 0 1 1 0\n\
%AI5_TargetResolution: 800\n\
%AI5_NumLayers: 1\n\
%AI5_OpenViewLayers: 7\n\
%%PageOrigin:0 0\n\
%%AI3_PaperRect:0 0{0} {1}\n\
%%AI3_Margin:0 0 0 0\n\
%AI7_GridSettings: 72 8 72 8 1 0 0.8 0.8 0.8 0.9 0.9 0.9\n\
%%EndComments\n\
%%BeginProlog\n\
%%IncludeResource: procset Adobe_level2_AI5 1.0 0\n\
%%IncludeResource: procset Adobe_typography_AI5 1.0 0\n\
%%IncludeResource: procset Adobe_Illustrator_AI6_vars Adobe_Illustrator_AI6\n\
%%IncludeResource: procset Adobe_Illustrator_AI5 1.0 0\n\
%%EndProlog\n\
%%BeginSetup\n\
Adobe_level2_AI5 /initialize get exec\n\
Adobe_Illustrator_AI5_vars Adobe_Illustrator_AI5 Adobe_typography_AI5 /initialize get exec\n\
Adobe_ColorImage_AI6 /initialize get exec\n\
Adobe_Illustrator_AI5 /initialize get exec\n\
%%EndSetup\n\
%AI5_BeginLayer\n\
1 1 1 1 0 0 0 79 128 255 Lb\n\
(Layer 1) Ln\n\
10.43 M\n\
0.09375 w\n\
[] 0.0000 d\n",
        im.0, im.1, im.0 as f64, im.1 as f64
    );

    let paint_op = if settings.shape_stroking_mode == 0 {
        "b\n"
    } else {
        "f\n"
    };
    let use_compound = settings.cake_stack_mode == 1 || settings.cake_stack_mode == 2;
    let groups = group_regions_by_color(vi, settings, 50);

    for (color, region_ids) in groups {
        out.push_str("u\n");
        let rf = (color.d[2] as f32 * INV_255_F32) as f64;
        let gf = (color.d[1] as f32 * INV_255_F32) as f64;
        let bf = (color.d[0] as f32 * INV_255_F32) as f64;
        for rid in region_ids {
            let reg = &vi.regions[rid];
            let has_holes = use_compound && !reg.children.is_empty();
            let _ = writeln!(out, "{rf:.3} {gf:.3} {bf:.3} Xa");
            if settings.shape_stroking_mode == 0 {
                let _ = writeln!(out, "{rf:.3} {gf:.3} {bf:.3} XA");
            }
            if has_holes {
                out.push_str("u\n*u\n");
            }
            write_curve_refs(
                vi,
                &reg.curve_refs,
                false,
                false,
                paint_op,
                im,
                pt_size,
                &mut out,
            );
            if has_holes {
                for &ch in &reg.children {
                    if let Some(child_reg) = vi.regions.get(ch) {
                        write_curve_refs(
                            vi,
                            &child_reg.curve_refs,
                            true,
                            true,
                            paint_op,
                            im,
                            pt_size,
                            &mut out,
                        );
                    }
                }
            }
            out.push_str(paint_op);
            if has_holes {
                out.push_str("*U\nU\n");
            }
        }
        out.push_str("U\n");
    }

    out.push_str(
        "LB\n\
%AI5_EndLayer--\n\
%%PageTrailer\n\
gsave annotatepage grestore showpage\n\
%%Trailer\n\
Adobe_Illustrator_AI5 /terminate get exec\n\
Adobe_ColorImage_AI6 /terminate get exec\n\
Adobe_typography_AI5 /terminate get exec\n\
Adobe_level2_AI5 /terminate get exec\n\
%%EOF\n",
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn write_curve_refs(
    vi: &VectorImage,
    refs: &[CurveReference],
    reverse: bool,
    emit_end_before_first: bool,
    paint_op: &str,
    im: (usize, usize),
    pt: (usize, usize),
    out: &mut String,
) {
    let mut first = true;
    let iter: Box<dyn Iterator<Item = &CurveReference>> = if reverse {
        Box::new(refs.iter().rev())
    } else {
        Box::new(refs.iter())
    };
    for cr in iter {
        if first && emit_end_before_first {
            out.push_str(paint_op);
        }
        if cr.curve_type == 0 {
            let mut p0 = vi.nodes[cr.start_node as usize].pos;
            let mut p1 = vi.nodes[cr.end_node as usize].pos;
            if reverse {
                std::mem::swap(&mut p0, &mut p1);
            }
            let (x0, y0) = pt_flip(p0, im, pt);
            let (x1, y1) = pt_flip(p1, im, pt);
            if first {
                let _ = writeln!(out, "{x0:.2} {y0:.2} m");
            }
            let _ = writeln!(out, "{x1:.2} {y1:.2} L");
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
                let _ = writeln!(out, "{x0:.2} {y0:.2} m");
            }
            let _ = writeln!(out, "{x1:.2} {y1:.2} {x2:.2} {y2:.2} {x3:.2} {y3:.2}  C");
        }
        first = false;
    }
}
