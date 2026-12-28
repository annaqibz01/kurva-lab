//! Hybrid Shared-Edge Local Bezier Splatting for `VectorGraph v2`.
//!
//! Pure-CPU differentiable vector-graphics refinement pass operating once per
//! unique [`SharedEdge`]. Keeps junction/corner endpoints (`cp[0]`, `cp[3]`)
//! strictly pinned so topology stays watertight (`100.0`), while optimizing
//! interior control points (`cp[1]`, `cp[2]`) directly against the original
//! unfiltered image in perceptual Oklab space using analytical soft-SDF
//! coverage gradients.

use kurva_lab_core::{
    Array2, Color4, CubicBezier2, EdgePrimitive, SharedEdge, Vec2, VectorGraph, oklab,
};
use rayon::prelude::*;

/// Configuration for [`refine_graph_bezier_splat`].
#[derive(Debug, Clone, Copy)]
pub struct BezierSplatParams {
    /// Narrow-band radius (pixels) around each cubic curve.
    pub band_radius: f64,
    /// Soft anti-aliasing sigmoid temperature `tau` (pixels).
    pub softness_tau: f64,
    /// Maximum optimization iterations per cubic segment.
    pub max_iters: usize,
    /// Maximum radial displacement of `cp[1]` / `cp[2]` from initial fit (pixels).
    pub max_disp: f64,
    /// L2 regularization anchoring `cp[1]`, `cp[2]` to the initial curve fit.
    pub reg_weight: f64,
    /// Minimum Oklab ΔE between adjacent faces required to optimize an edge.
    pub min_delta_e: f32,
    /// Minimum chord length (pixels) between `cp[0]` and `cp[3]`.
    pub min_chord_len: f64,
}

impl Default for BezierSplatParams {
    fn default() -> Self {
        Self {
            band_radius: 2.0,
            softness_tau: 0.45,
            max_iters: 6,
            max_disp: 1.25,
            reg_weight: 0.02,
            min_delta_e: 0.015,
            min_chord_len: 2.5,
        }
    }
}

#[inline]
fn eval_cubic_pt(cp: &[Vec2<f64>; 4], t: f64) -> Vec2<f64> {
    let omt = 1.0 - t;
    let b0 = omt * omt * omt;
    let b1 = 3.0 * omt * omt * t;
    let b2 = 3.0 * omt * t * t;
    let b3 = t * t * t;
    Vec2::new(
        b0 * cp[0].x + b1 * cp[1].x + b2 * cp[2].x + b3 * cp[3].x,
        b0 * cp[0].y + b1 * cp[1].y + b2 * cp[2].y + b3 * cp[3].y,
    )
}

#[inline]
fn approx_control_poly_len(cp: &[Vec2<f64>; 4]) -> f64 {
    cp[1].sub(cp[0]).norm() + cp[2].sub(cp[1]).norm() + cp[3].sub(cp[2]).norm()
}

/// Samples a cubic into `m` polyline segments with unit **right** normals
/// `n_right = (-ty, tx) / |t|` matching screen coordinates (`+x` right, `+y` down),
/// where `right_face` lies on the `d > 0` side and `left_face` on the `d < 0` side.
fn sample_cubic_polyline(
    cp: &[Vec2<f64>; 4],
    m: usize,
    pts: &mut Vec<Vec2<f64>>,
    normals: &mut Vec<Vec2<f64>>,
) {
    pts.clear();
    normals.clear();
    pts.reserve(m + 1);
    normals.reserve(m);
    let inv_m = 1.0 / m as f64;
    for j in 0..=m {
        pts.push(eval_cubic_pt(cp, j as f64 * inv_m));
    }
    for j in 0..m {
        let tx = pts[j + 1].x - pts[j].x;
        let ty = pts[j + 1].y - pts[j].y;
        let len = (tx * tx + ty * ty).sqrt();
        if len > 1e-9 {
            let inv = 1.0 / len;
            normals.push(Vec2::new(-ty * inv, tx * inv));
        } else {
            normals.push(Vec2::new(0.0, 0.0));
        }
    }
}

#[inline]
fn min_dist_sq_to_polyline(px: f64, py: f64, pts: &[Vec2<f64>]) -> f64 {
    let mut best = f64::INFINITY;
    for seg in pts.windows(2) {
        let ax = seg[0].x;
        let ay = seg[0].y;
        let dx = seg[1].x - ax;
        let dy = seg[1].y - ay;
        let len_sq = dx * dx + dy * dy;
        let u = if len_sq > 1e-18 {
            ((px - ax) * dx + (py - ay) * dy) / len_sq
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let qx = ax + u * dx;
        let qy = ay + u * dy;
        let ex = px - qx;
        let ey = py - qy;
        let d2 = ex * ex + ey * ey;
        if d2 < best {
            best = d2;
        }
    }
    best
}

#[derive(Clone, Copy)]
struct BandSample {
    x: f64,
    y: f64,
    target: [f32; 4],
}

#[derive(Default)]
struct SplatScratch {
    pts: Vec<Vec2<f64>>,
    normals: Vec<Vec2<f64>>,
    band: Vec<BandSample>,
}

#[inline]
fn clamp_radial(p: Vec2<f64>, p0: Vec2<f64>, max_disp: f64) -> Vec2<f64> {
    let dx = p.x - p0.x;
    let dy = p.y - p0.y;
    let d2 = dx * dx + dy * dy;
    let md2 = max_disp * max_disp;
    if d2 > md2 && d2 > 1e-18 {
        let s = max_disp / d2.sqrt();
        Vec2::new(p0.x + dx * s, p0.y + dy * s)
    } else {
        p
    }
}

/// Evaluates the soft-SDF Oklab energy and (optionally) analytical gradient w.r.t. `(cp[1], cp[2])`.
#[allow(clippy::too_many_arguments)]
fn eval_energy_and_grad(
    cp: &[Vec2<f64>; 4],
    cp1_0: Vec2<f64>,
    cp2_0: Vec2<f64>,
    m: usize,
    band: &[BandSample],
    c_left: [f32; 4],
    delta_c: [f32; 4],
    params: &BezierSplatParams,
    pts: &mut Vec<Vec2<f64>>,
    normals: &mut Vec<Vec2<f64>>,
    compute_grad: bool,
) -> (f64, Vec2<f64>, Vec2<f64>) {
    sample_cubic_polyline(cp, m, pts, normals);
    let inv_m = 1.0 / m as f64;
    let inv_tau = 1.0 / params.softness_tau.max(1e-4);

    let mut energy = 0.0_f64;
    let mut g1 = Vec2::new(0.0, 0.0);
    let mut g2 = Vec2::new(0.0, 0.0);

    for sample in band {
        let mut best_d2 = f64::INFINITY;
        let mut best_d = 0.0_f64;
        let mut best_t = 0.0_f64;
        let mut best_n = Vec2::new(0.0, 0.0);

        for (k, n) in normals.iter().enumerate() {
            if n.x == 0.0 && n.y == 0.0 {
                continue;
            }
            let a = pts[k];
            let b = pts[k + 1];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len_sq = dx * dx + dy * dy;
            let u = if len_sq > 1e-18 {
                ((sample.x - a.x) * dx + (sample.y - a.y) * dy) / len_sq
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let ex = sample.x - (a.x + u * dx);
            let ey = sample.y - (a.y + u * dy);
            let d2 = ex * ex + ey * ey;
            if d2 < best_d2 {
                best_d2 = d2;
                best_d = ex * n.x + ey * n.y;
                best_t = (k as f64 + u) * inv_m;
                best_n = *n;
            }
        }

        let z = (best_d * inv_tau).clamp(-16.0, 16.0);
        let alpha = 1.0 / (1.0 + (-z).exp());
        let af = alpha as f32;

        let e0 = (c_left[0] + af * delta_c[0] - sample.target[0]) as f64;
        let e1 = (c_left[1] + af * delta_c[1] - sample.target[1]) as f64;
        let e2 = (c_left[2] + af * delta_c[2] - sample.target[2]) as f64;
        let e3 = (c_left[3] + af * delta_c[3] - sample.target[3]) as f64;
        energy += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;

        if compute_grad {
            let dot_ed = e0 * delta_c[0] as f64
                + e1 * delta_c[1] as f64
                + e2 * delta_c[2] as f64
                + e3 * delta_c[3] as f64;
            let dalpha_dd = alpha * (1.0 - alpha) * inv_tau;
            let dl_dd = 2.0 * dot_ed * dalpha_dd;
            let omt = 1.0 - best_t;
            let b1 = 3.0 * omt * omt * best_t;
            let b2 = 3.0 * omt * best_t * best_t;
            // d = (p - B(t*)) . n  =>  d(d)/dB = -n
            let w1 = dl_dd * b1;
            let w2 = dl_dd * b2;
            g1.x -= best_n.x * w1;
            g1.y -= best_n.y * w1;
            g2.x -= best_n.x * w2;
            g2.y -= best_n.y * w2;
        }
    }

    let r1x = cp[1].x - cp1_0.x;
    let r1y = cp[1].y - cp1_0.y;
    let r2x = cp[2].x - cp2_0.x;
    let r2y = cp[2].y - cp2_0.y;
    let rw = params.reg_weight;
    energy += rw * (r1x * r1x + r1y * r1y + r2x * r2x + r2y * r2y);
    if compute_grad {
        let two_rw = 2.0 * rw;
        g1.x += two_rw * r1x;
        g1.y += two_rw * r1y;
        g2.x += two_rw * r2x;
        g2.y += two_rw * r2y;
    }

    (energy, g1, g2)
}

#[allow(clippy::too_many_arguments)]
fn refine_single_cubic(
    curve: &mut CubicBezier2,
    w: usize,
    h: usize,
    oklab_img: &[[f32; 4]],
    c_left: [f32; 4],
    delta_c: [f32; 4],
    params: &BezierSplatParams,
    scratch: &mut SplatScratch,
) {
    let chord = curve.cp[3].sub(curve.cp[0]).norm();
    if chord < params.min_chord_len {
        return;
    }

    let cp1_0 = curve.cp[1];
    let cp2_0 = curve.cp[2];
    let mut cur_cp = curve.cp;

    let m = (approx_control_poly_len(&cur_cp).ceil() as usize).clamp(8, 32);
    sample_cubic_polyline(&cur_cp, m, &mut scratch.pts, &mut scratch.normals);

    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &scratch.pts {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }

    let pad = params.band_radius;
    let x0 = (min_x - pad).floor().max(0.0) as usize;
    let y0 = (min_y - pad).floor().max(0.0) as usize;
    let x1 = (max_x + pad).ceil().min(w as f64) as usize;
    let y1 = (max_y + pad).ceil().min(h as f64) as usize;
    let r2 = pad * pad;

    scratch.band.clear();
    for y in y0..y1 {
        let py = y as f64 + 0.5;
        let row = y * w;
        for x in x0..x1 {
            let px = x as f64 + 0.5;
            if min_dist_sq_to_polyline(px, py, &scratch.pts) <= r2 {
                scratch.band.push(BandSample {
                    x: px,
                    y: py,
                    target: oklab_img[row + x],
                });
            }
        }
    }

    if scratch.band.len() < 4 {
        return;
    }

    let (init_energy, mut g1, mut g2) = eval_energy_and_grad(
        &cur_cp,
        cp1_0,
        cp2_0,
        m,
        &scratch.band,
        c_left,
        delta_c,
        params,
        &mut scratch.pts,
        &mut scratch.normals,
        true,
    );
    let mut cur_energy = init_energy;

    const BASE_STEPS: [f64; 4] = [0.35, 0.18, 0.09, 0.04];

    for iter in 0..params.max_iters {
        let g_norm = (g1.x * g1.x + g1.y * g1.y + g2.x * g2.x + g2.y * g2.y).sqrt();
        if g_norm < 1e-6 || !g_norm.is_finite() {
            break;
        }
        let inv_g = 1.0 / g_norm;
        let d1 = Vec2::new(-g1.x * inv_g, -g1.y * inv_g);
        let d2 = Vec2::new(-g2.x * inv_g, -g2.y * inv_g);
        let iter_decay = 1.0 / (1.0 + 0.2 * iter as f64);

        let mut accepted = false;
        let mut next_cp = cur_cp;
        let mut next_energy = cur_energy;

        for &base_step in &BASE_STEPS {
            let step = base_step * iter_decay;
            let cand1 = clamp_radial(
                Vec2::new(cur_cp[1].x + step * d1.x, cur_cp[1].y + step * d1.y),
                cp1_0,
                params.max_disp,
            );
            let cand2 = clamp_radial(
                Vec2::new(cur_cp[2].x + step * d2.x, cur_cp[2].y + step * d2.y),
                cp2_0,
                params.max_disp,
            );
            let cand_cp = [cur_cp[0], cand1, cand2, cur_cp[3]];
            let (cand_e, _, _) = eval_energy_and_grad(
                &cand_cp,
                cp1_0,
                cp2_0,
                m,
                &scratch.band,
                c_left,
                delta_c,
                params,
                &mut scratch.pts,
                &mut scratch.normals,
                false,
            );
            if cand_e < cur_energy - 1e-6 {
                next_cp = cand_cp;
                next_energy = cand_e;
                accepted = true;
                break;
            }
        }

        if !accepted {
            break;
        }

        cur_cp = next_cp;
        cur_energy = next_energy;
        if iter + 1 < params.max_iters {
            let (_, ng1, ng2) = eval_energy_and_grad(
                &cur_cp,
                cp1_0,
                cp2_0,
                m,
                &scratch.band,
                c_left,
                delta_c,
                params,
                &mut scratch.pts,
                &mut scratch.normals,
                true,
            );
            g1 = ng1;
            g2 = ng2;
        }
    }

    if cur_energy < init_energy - 1e-6 {
        curve.cp[1] = cur_cp[1];
        curve.cp[2] = cur_cp[2];
        curve.get_coefficients();
    }
}

fn refine_single_edge(
    edge: &mut SharedEdge,
    w: usize,
    h: usize,
    oklab_img: &[[f32; 4]],
    face_oklab: &[[f32; 4]],
    params: &BezierSplatParams,
    scratch: &mut SplatScratch,
) {
    if edge.is_border || edge.left_face < 0 || edge.right_face < 0 {
        return;
    }
    let (Some(&c_left), Some(&c_right)) = (
        face_oklab.get(edge.left_face as usize),
        face_oklab.get(edge.right_face as usize),
    ) else {
        return;
    };
    let min_d2 = params.min_delta_e * params.min_delta_e;
    if oklab::oklaba_dist_sq_f32(c_left, c_right) < min_d2 {
        return;
    }
    let delta_c = [
        c_right[0] - c_left[0],
        c_right[1] - c_left[1],
        c_right[2] - c_left[2],
        c_right[3] - c_left[3],
    ];

    for seg in &mut edge.fitted_segments {
        if let EdgePrimitive::Cubic { curve, .. } = seg {
            refine_single_cubic(curve, w, h, oklab_img, c_left, delta_c, params, scratch);
        }
    }
}

/// Refines fitted [`EdgePrimitive::Cubic`] interior control points (`cp[1]`, `cp[2]`)
/// once per unique [`SharedEdge`] against the original unfiltered `src_img` in Oklab space.
pub fn refine_graph_bezier_splat(
    graph: &mut VectorGraph,
    src_img: &Array2<Color4<u8>>,
    region_colors: &[Color4<u8>],
    params: &BezierSplatParams,
) {
    let w = src_img.width();
    let h = src_img.height();
    let n_px = w * h;
    if n_px == 0 || graph.edges.is_empty() || region_colors.is_empty() {
        return;
    }

    let src_data = src_img.data();
    let oklab_img: Vec<[f32; 4]> = if n_px >= 65_536 {
        src_data
            .par_iter()
            .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
            .collect()
    } else {
        src_data
            .iter()
            .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
            .collect()
    };

    let face_oklab: Vec<[f32; 4]> = region_colors
        .iter()
        .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
        .collect();

    if graph.edges.len() >= 16 {
        graph.edges.par_iter_mut().for_each_init(
            SplatScratch::default,
            |scratch, edge| {
                refine_single_edge(edge, w, h, &oklab_img, &face_oklab, params, scratch);
            },
        );
    } else {
        let mut scratch = SplatScratch::default();
        for edge in &mut graph.edges {
            refine_single_edge(edge, w, h, &oklab_img, &face_oklab, params, &mut scratch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{EdgeId, HalfEdgeId, NodeId};

    fn make_edge(left_face: i32, right_face: i32, is_border: bool, curve: CubicBezier2) -> SharedEdge {
        SharedEdge {
            id: EdgeId(0),
            start_node: NodeId(0),
            end_node: NodeId(1),
            nodes: vec![NodeId(0), NodeId(1)],
            step_lengths: vec![1, 1],
            right_face,
            left_face,
            half_edges: [HalfEdgeId(0), HalfEdgeId(1)],
            fitted_segments: vec![EdgePrimitive::Cubic {
                curve,
                start_node: NodeId(0),
                end_node: NodeId(1),
            }],
            is_border,
            is_closed_loop: false,
            corner_flags: Vec::new(),
        }
    }

    fn render_aa_arc(w: usize, h: usize, left: Color4<u8>, right: Color4<u8>) -> Array2<Color4<u8>> {
        let mut img = Array2::new(w, h);
        let cl = oklab::bgra_u8_to_oklaba_f32(left);
        let cr = oklab::bgra_u8_to_oklaba_f32(right);
        let tau = 0.45_f64;
        // True curve runs left-to-right from (2, 10) to (22, 10) bowing DOWN (+y = right_face) by ~3 px.
        let true_cp = [
            Vec2::new(2.0, 10.0),
            Vec2::new(9.0, 14.0),
            Vec2::new(15.0, 14.0),
            Vec2::new(22.0, 10.0),
        ];
        let mut pts = Vec::new();
        let mut normals = Vec::new();
        sample_cubic_polyline(&true_cp, 32, &mut pts, &mut normals);

        for y in 0..h {
            for x in 0..w {
                let px = x as f64 + 0.5;
                let py = y as f64 + 0.5;
                let mut best_d2 = f64::INFINITY;
                let mut best_d = 0.0_f64;
                for (k, n) in normals.iter().enumerate() {
                    let a = pts[k];
                    let b = pts[k + 1];
                    let dx = b.x - a.x;
                    let dy = b.y - a.y;
                    let l2 = dx * dx + dy * dy;
                    let u = (((px - a.x) * dx + (py - a.y) * dy) / l2).clamp(0.0, 1.0);
                    let ex = px - (a.x + u * dx);
                    let ey = py - (a.y + u * dy);
                    let d2 = ex * ex + ey * ey;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_d = ex * n.x + ey * n.y;
                    }
                }
                let alpha = (1.0 / (1.0 + (-(best_d / tau).clamp(-16.0, 16.0)).exp())) as f32;
                let lab = [
                    cl[0] + alpha * (cr[0] - cl[0]),
                    cl[1] + alpha * (cr[1] - cl[1]),
                    cl[2] + alpha * (cr[2] - cl[2]),
                    1.0,
                ];
                *img.get_mut(x, y) = oklab::oklaba_f32_to_bgra_f32(lab).to_u8();
            }
        }
        img
    }

    #[test]
    fn splat_improves_oklab_error_and_moves_toward_true_aa_arc() {
        let left = Color4::new(255, 255, 255, 255); // above (y < curve)
        let right = Color4::new(0, 0, 220, 255); // below (y > curve)
        let img = render_aa_arc(24, 24, left, right);

        // Start with perturbed control points slightly above true arc (y = 13.0 instead of 14.0).
        let mut init_curve = CubicBezier2 {
            cp: [
                Vec2::new(2.0, 10.0),
                Vec2::new(9.0, 13.0),
                Vec2::new(15.0, 13.0),
                Vec2::new(22.0, 10.0),
            ],
            ..CubicBezier2::default()
        };
        init_curve.get_coefficients();

        let mut graph = VectorGraph {
            width: 24,
            height: 24,
            edges: vec![make_edge(0, 1, false, init_curve)],
            ..VectorGraph::default()
        };

        let params = BezierSplatParams::default();
        refine_graph_bezier_splat(&mut graph, &img, &[left, right], &params);

        let EdgePrimitive::Cubic { curve, .. } = &graph.edges[0].fitted_segments[0] else {
            panic!("expected cubic primitive");
        };

        // Endpoints must be strictly pinned.
        assert_eq!(curve.cp[0].x, init_curve.cp[0].x);
        assert_eq!(curve.cp[0].y, init_curve.cp[0].y);
        assert_eq!(curve.cp[3].x, init_curve.cp[3].x);
        assert_eq!(curve.cp[3].y, init_curve.cp[3].y);

        // Both interior control points must move DOWN (+y) toward y = 14.0.
        assert!(
            curve.cp[1].y > init_curve.cp[1].y + 0.1,
            "expected cp1.y ({}) > init cp1.y ({})",
            curve.cp[1].y,
            init_curve.cp[1].y
        );
        assert!(
            curve.cp[2].y > init_curve.cp[2].y + 0.1,
            "expected cp2.y ({}) > init cp2.y ({})",
            curve.cp[2].y,
            init_curve.cp[2].y
        );

        // Radial displacement clamp must be respected.
        assert!(curve.cp[1].sub(init_curve.cp[1]).norm() <= params.max_disp + 1e-9);
        assert!(curve.cp[2].sub(init_curve.cp[2]).norm() <= params.max_disp + 1e-9);
    }

    #[test]
    fn splat_skips_border_and_low_contrast_edges() {
        let c0 = Color4::new(128, 128, 128, 255);
        let c1 = Color4::new(129, 129, 129, 255);
        let mut img = Array2::new(16, 16);
        img.data_mut().fill(c0);

        let mut c = CubicBezier2 {
            cp: [
                Vec2::new(2.0, 8.0),
                Vec2::new(6.0, 10.0),
                Vec2::new(10.0, 10.0),
                Vec2::new(14.0, 8.0),
            ],
            ..CubicBezier2::default()
        };
        c.get_coefficients();

        let mut graph = VectorGraph {
            width: 16,
            height: 16,
            edges: vec![
                make_edge(0, 1, true, c),  // border
                make_edge(0, 1, false, c), // low contrast
            ],
            ..VectorGraph::default()
        };

        refine_graph_bezier_splat(&mut graph, &img, &[c0, c1], &BezierSplatParams::default());

        for edge in &graph.edges {
            let EdgePrimitive::Cubic { curve, .. } = &edge.fitted_segments[0] else {
                panic!("expected cubic primitive");
            };
            assert_eq!(curve.cp[1].x, c.cp[1].x);
            assert_eq!(curve.cp[1].y, c.cp[1].y);
            assert_eq!(curve.cp[2].x, c.cp[2].x);
            assert_eq!(curve.cp[2].y, c.cp[2].y);
        }
    }
}
