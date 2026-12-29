//! DXF R2000 ENTITIES section emission (LINE, SPLINE, and polyline flattening).

use kurva_lab_core::{CurveReference, Vec2, VectorImage};

use super::DxfWriter;

#[derive(Clone, Copy)]
pub(super) struct EmitCfg<'a> {
    pub im: (usize, usize),
    pub pt: (usize, usize),
    pub dxf_mode: i32,
    pub layer: &'a str,
}

fn inch_flip(p: Vec2<f64>, im: (usize, usize), pt: (usize, usize)) -> (f64, f64) {
    let iw72 = (im.0 as i32).wrapping_mul(72);
    let ih72 = (im.1 as i32).wrapping_mul(72);
    let x = pt.0 as f64 * p.x / iw72 as f64;
    let y = (im.1 as f64 - p.y) * pt.1 as f64 / ih72 as f64;
    (x, y)
}

pub(super) fn emit_dxf_refs(
    dw: &mut DxfWriter,
    vi: &VectorImage,
    refs: &[CurveReference],
    reverse: bool,
    cfg: EmitCfg<'_>,
) {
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
            let (x0, y0) = inch_flip(p0, cfg.im, cfg.pt);
            let (x1, y1) = inch_flip(p1, cfg.im, cfg.pt);
            dw.write_line(x0, y0, x1, y1, cfg.layer);
        } else if let Some(bez) = vi.bezier_curves.get(cr.index as usize) {
            let rev = (cr.curve_type == 2) != reverse;
            let cp = if rev {
                [bez.cp[3], bez.cp[2], bez.cp[1], bez.cp[0]]
            } else {
                bez.cp
            };
            if cfg.dxf_mode == 1 || cfg.dxf_mode == 2 {
                emit_dxf_polyline(dw, &cp, reverse, cfg);
            } else {
                let pts = [
                    inch_flip(cp[0], cfg.im, cfg.pt),
                    inch_flip(cp[1], cfg.im, cfg.pt),
                    inch_flip(cp[2], cfg.im, cfg.pt),
                    inch_flip(cp[3], cfg.im, cfg.pt),
                ];
                dw.write_spline(&pts, cfg.layer);
            }
        }
    }
}

fn emit_dxf_polyline(dw: &mut DxfWriter, cp: &[Vec2<f64>; 4], reverse: bool, cfg: EmitCfg<'_>) {
    const DXF_FLATTEN_TOL_FAST: f64 = 0.002;
    const DXF_FLATTEN_TOL_FINE: f64 = 0.0005;
    let thresh = if cfg.dxf_mode == 1 {
        DXF_FLATTEN_TOL_FAST
    } else {
        DXF_FLATTEN_TOL_FINE
    };
    let lp = if reverse {
        [cp[3], cp[2], cp[1], cp[0]]
    } else {
        *cp
    };
    let mut s = [Vec2::new(0.0, 0.0); 30];
    let mut keep = [true; 30];
    for (i, sp) in s.iter_mut().enumerate() {
        let t = i as f64 / 29.0;
        let u = 1.0 - t;
        let (u2, t2) = (u * u, t * t);
        let (uuu, ttt) = (u2 * u, t2 * t);
        let (b1, b2) = ((t * 3.0) * u2, (t2 * 3.0) * u);
        sp.x = ((uuu * lp[0].x + b1 * lp[1].x) + b2 * lp[2].x) + ttt * lp[3].x;
        sp.y = ((uuu * lp[0].y + b1 * lp[1].y) + b2 * lp[2].y) + ttt * lp[3].y;
    }
    let mut err = 0.0;
    for k in 2..=29 {
        let ddx = (s[k].x - s[k - 1].x) - (s[k - 1].x - s[k - 2].x);
        let ddy = (s[k].y - s[k - 1].y) - (s[k - 1].y - s[k - 2].y);
        err = err + ddy * ddy + ddx * ddx;
        if err >= thresh {
            keep[k - 1] = true;
            err = 0.0;
        } else {
            keep[k - 1] = false;
        }
    }
    let mut prev = cp[0];
    if !reverse {
        for i in 1..=29 {
            if keep[i] {
                let (x0, y0) = inch_flip(prev, cfg.im, cfg.pt);
                let (x1, y1) = inch_flip(s[i], cfg.im, cfg.pt);
                dw.write_line(x0, y0, x1, y1, cfg.layer);
                prev = s[i];
            }
        }
    } else {
        for i in (0..=28).rev() {
            if keep[i] {
                let (x0, y0) = inch_flip(prev, cfg.im, cfg.pt);
                let (x1, y1) = inch_flip(s[i], cfg.im, cfg.pt);
                dw.write_line(x0, y0, x1, y1, cfg.layer);
                prev = s[i];
            }
        }
    }
}
