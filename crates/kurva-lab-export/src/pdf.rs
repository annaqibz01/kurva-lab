//! Exact PDF 1.4 writer matching `CompatiblePdfWriter` in `exporters.cpp` (CRLF + binary quirks).

use std::fmt::Write as _;

use kurva_lab_core::{CurveReference, ExporterSettings, INV_255_F32, Vec2, VectorImage};

use crate::group_regions_by_color;

fn pt_flip(p: Vec2<f64>, im: (usize, usize), pt: (usize, usize)) -> (f64, f64) {
    let x = pt.0 as f64 * p.x / im.0 as f64;
    let y = (im.1 as f64 - p.y) * pt.1 as f64 / im.1 as f64;
    (x, y)
}

/// Formats a float like C++ `defaultfloat` with `setprecision(3)` (3 significant digits).
fn fmt_g3(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    let exp = v.abs().log10().floor() as i32;
    let decimals = (2 - exp).max(0) as usize;
    let s = format!("{v:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// Renders `vi` to an exact raw PDF 1.4 byte vector (CRLF endings, 9-byte comment, 28 NUL bytes).
pub fn export_pdf(
    vi: &VectorImage,
    pt_size: (usize, usize),
    settings: &ExporterSettings,
) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let mut offsets = [0usize; 20];
    let im = (vi.width, vi.height);
    let mut cur_alpha = 255u8;
    let mut used_alphas = [false; 256];

    buf.extend_from_slice(b"%PDF-1.4\r\n");
    buf.extend_from_slice(b"%\xc3\x87\xc3\xac\xc2\x8f\xc2\xa2\r\n");

    offsets[5] = buf.len();
    buf.extend_from_slice(b"5 0 obj\r\n<</Length 6 0 R>>\r\nstream\r\n");
    let stream_start = buf.len();
    let stroke_line = format!("{} w\r\n", kurva_lab_core::LEGACY_SEAM_STROKE_PX);
    buf.extend_from_slice(stroke_line.as_bytes());

    let mut content = String::new();
    let paint_op = if settings.shape_stroking_mode == 0 {
        "b\r\n"
    } else {
        "f\r\n"
    };
    let use_compound = settings.cake_stack_mode == 1 || settings.cake_stack_mode == 2;
    let groups = group_regions_by_color(vi, settings, 10);
    let mut first_region = true;

    for (color, region_ids) in groups {
        for rid in region_ids {
            let rf = (color.d[2] as f32 * INV_255_F32) as f64;
            let gf = (color.d[1] as f32 * INV_255_F32) as f64;
            let bf = (color.d[0] as f32 * INV_255_F32) as f64;
            if first_region {
                let _ = write!(
                    content,
                    "{} {} {} RG\r\n",
                    fmt_g3(rf),
                    fmt_g3(gf),
                    fmt_g3(bf)
                );
                let _ = write!(
                    content,
                    "{} {} {} rg\r\n",
                    fmt_g3(rf),
                    fmt_g3(gf),
                    fmt_g3(bf)
                );
                first_region = false;
            } else {
                let _ = write!(content, "{rf:.3} {gf:.3} {bf:.3} RG\r\n");
                let _ = write!(content, "{rf:.3} {gf:.3} {bf:.3} rg\r\n");
            }
            if color.d[3] != cur_alpha {
                cur_alpha = color.d[3];
                used_alphas[cur_alpha as usize] = true;
                let _ = write!(content, "/Vmt{cur_alpha} gs\r\n");
            }
            let reg = &vi.regions[rid];
            write_curve_refs(vi, &reg.curve_refs, false, im, pt_size, &mut content);
            if use_compound {
                for &ch in &reg.children {
                    if let Some(child_reg) = vi.regions.get(ch) {
                        write_curve_refs(
                            vi,
                            &child_reg.curve_refs,
                            true,
                            im,
                            pt_size,
                            &mut content,
                        );
                    }
                }
            }
        }
        content.push_str(paint_op);
    }

    buf.extend_from_slice(content.as_bytes());
    let stream_len = (buf.len() - stream_start) + 1;
    buf.extend_from_slice(b"\r\nendstream\r\nendobj\r\n");

    offsets[6] = buf.len();
    buf.extend_from_slice(format!("6 0 obj\r\n{stream_len}\r\nendobj\r\n").as_bytes());

    offsets[4] = buf.len();
    buf.extend_from_slice(
        format!(
            "4 0 obj\r\n<</Type/Page/MediaBox [0 0 {} {}]\r\n/Parent 3 0 R\r\n/Resources<</ProcSet[/PDF]\r\n/ExtGState 8 0 R\r\n>>\r\n/Contents 5 0 R\r\n>>\r\nendobj\r\n",
            im.0, im.1
        )
        .as_bytes(),
    );

    offsets[3] = buf.len();
    buf.extend_from_slice(
        b"3 0 obj\r\n<< /Type /Pages /Kids [\r\n4 0 R\r\n] /Count 1\r\n>>\r\nendobj\r\n",
    );

    offsets[1] = buf.len();
    buf.extend_from_slice(b"1 0 obj\r\n<</Type /Catalog /Pages 3 0 R\r\n>>\r\nendobj\r\n");

    offsets[7] = buf.len();
    buf.extend_from_slice(b"7 0 obj\r\n<</Type/ExtGState\r\n/OPM 1>>endobj\r\n");

    offsets[8] = buf.len();
    buf.extend_from_slice(b"8 0 obj\r\n<</R7\r\n7 0 R\r\n");
    for (a, &used) in used_alphas.iter().enumerate() {
        if used {
            let af = (a as f32 / 255.0_f32) as f64;
            buf.extend_from_slice(format!("/Vmt{a} <</CA {af:.3}/ca {af:.3}>>\r\n").as_bytes());
        }
    }
    buf.extend_from_slice(b">>endobj\r\n");

    offsets[2] = buf.len();
    buf.extend_from_slice(b"2 0 obj\r\n");
    buf.extend_from_slice(&[0u8; 28]);
    buf.extend_from_slice(b"\r\n>>endobj\r\n");

    let xref_off = buf.len();
    buf.extend_from_slice(b"xref\r\n0 9\r\n0000000000 65535 f\r\n");
    for &off in &offsets[1..=8] {
        buf.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\r\n<< /Size 10 /Root 1 0 R /Info 2 0 R\r\n>>\r\nstartxref\r\n{xref_off}\r\n%%EOF\r\n"
        )
        .as_bytes(),
    );
    buf
}

fn write_curve_refs(
    vi: &VectorImage,
    refs: &[CurveReference],
    reverse: bool,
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
        if cr.curve_type == 0 {
            let mut p0 = vi.nodes[cr.start_node as usize].pos;
            let mut p1 = vi.nodes[cr.end_node as usize].pos;
            if reverse {
                std::mem::swap(&mut p0, &mut p1);
            }
            let (x0, y0) = pt_flip(p0, im, pt);
            let (x1, y1) = pt_flip(p1, im, pt);
            if first {
                let _ = write!(out, "{x0:.2} {y0:.2} m\r\n");
            }
            let _ = write!(out, "{x1:.2} {y1:.2} l\r\n");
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
                let _ = write!(out, "{x0:.2} {y0:.2} m\r\n");
            }
            let _ = write!(out, "{x1:.2} {y1:.2} {x2:.2} {y2:.2} {x3:.2} {y3:.2} c\r\n");
        }
        first = false;
    }
}
