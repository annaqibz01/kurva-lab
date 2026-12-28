//! Generative model pixel coverage & exact float32 potential accumulation.

use kurva_lab_core::{Color4, Vec2};

/// Clips a polygon against an axis-aligned half-plane (Sutherland-Hodgman).
fn clip_half_plane(poly: &[Vec2<f64>], axis: usize, bound: f64, keep_ge: bool) -> Vec<Vec2<f64>> {
    let mut out = Vec::new();
    let n = poly.len();
    if n == 0 {
        return out;
    }
    let val = |p: Vec2<f64>| if axis == 0 { p.x } else { p.y };
    let inside = |p: Vec2<f64>| {
        if keep_ge {
            val(p) >= bound
        } else {
            val(p) <= bound
        }
    };
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ia = inside(a);
        let ib = inside(b);
        if ia && ib {
            out.push(b);
        } else if ia || ib {
            let denom = val(b) - val(a);
            let t = if denom.abs() > 1e-15 {
                (bound - val(a)) / denom
            } else {
                0.0
            };
            let inter = a.add(b.sub(a).scale(t));
            out.push(inter);
            if ib {
                out.push(b);
            }
        }
    }
    out
}

/// Computes exact polygon area clipped to unit pixel `[px, px+1] x [py, py+1]`.
pub fn compute_polygon_pixel_area(poly: &[Vec2<f64>], px: i32, py: i32) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let p = clip_half_plane(poly, 0, px as f64, true);
    let p = clip_half_plane(&p, 0, (px + 1) as f64, false);
    let p = clip_half_plane(&p, 1, py as f64, true);
    let p = clip_half_plane(&p, 1, (py + 1) as f64, false);
    if p.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for i in 0..p.len() {
        let a = p[i];
        let b = p[(i + 1) % p.len()];
        area2 += a.x * b.y - b.x * a.y;
    }
    0.5 * area2.abs()
}

/// Exact float32 channel-wise squared error matching `GenerativeModel::findPotentialExact`.
/// Order: `f3*f3 + f1*f1 + f0*f0 + f2*f2` in `f32`, then cast to `f64`.
#[inline]
pub fn pixel_potential_exact(rendered: Color4<f32>, target: Color4<f32>) -> f64 {
    let f0 = rendered.d[0] - target.d[0];
    let f1 = rendered.d[1] - target.d[1];
    let f2 = rendered.d[2] - target.d[2];
    let f3 = rendered.d[3] - target.d[3];
    (f3 * f3 + f1 * f1 + f0 * f0 + f2 * f2) as f64
}
