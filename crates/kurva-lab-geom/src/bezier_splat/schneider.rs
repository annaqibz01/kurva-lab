//! Top-down corner-to-corner Schneider recursive cubic fitting (`is_aa`).
//!
//! Splits each unique [`kurva_lab_core::SharedEdge`] at true sharp corners and `Line`
//! primitives, samples each smooth sub-chain densely, and recursively fits the minimum
//! number of G1-continuous cubics needed to stay within a resolution-proportional error
//! budget (`clamp(ratio * min_dim, min_tol, max_tol)`).

use kurva_lab_core::{CubicBezier2, EdgePrimitive, NodeId, Vec2, VectorGraph};

use super::BezierSplatParams;
use super::merge_pass::{fit_cubic_tangent_locked, unit_vec};

/// Maximum recursion depth for top-down splitting (up to `2^10 = 1024` spans per sub-chain).
const MAX_SPLIT_DEPTH: usize = 10;

/// Target arc-length spacing (pixels) between consecutive polyline samples.
const SAMPLE_STEP_PX: f64 = 4.0;

/// Minimum samples drawn per original cubic primitive.
const MIN_SAMPLES_PER_CUBIC: usize = 4;

/// Maximum samples drawn per original cubic primitive (bounds memory on huge spans).
const MAX_SAMPLES_PER_CUBIC: usize = 32;

/// Computes the resolution-proportional geometric error tolerance in pixels.
#[inline]
pub(super) fn adaptive_schneider_tol_px(
    width: usize,
    height: usize,
    params: &BezierSplatParams,
) -> f64 {
    let min_dim = width.min(height) as f64;
    (params.schneider_tol_ratio * min_dim)
        .clamp(params.schneider_min_tol_px, params.schneider_max_tol_px)
}

/// Evaluates the maximum error and its sample index between `pts` and `curve` at `u`.
fn max_error_and_index(pts: &[Vec2<f64>], curve: &CubicBezier2, u: &[f64]) -> (f64, usize) {
    let n = pts.len();
    let mut max_sq = 0.0_f64;
    let mut split_idx = n / 2;
    for i in 1..(n - 1) {
        let q = curve.eval(u[i]);
        let d2 = q.sub(pts[i]).norm_sq();
        if d2 > max_sq {
            max_sq = d2;
            split_idx = i;
        }
    }
    (max_sq.sqrt(), split_idx)
}

/// Fallback single cubic matching endpoint tangents with standard `1/3` chord handles.
fn chord_fallback_cubic(
    p0: Vec2<f64>,
    p3: Vec2<f64>,
    t_start: Vec2<f64>,
    t_end: Vec2<f64>,
) -> CubicBezier2 {
    let h = (p3.sub(p0).norm() / 3.0).max(1e-3);
    let cp1 = Vec2::new(p0.x + t_start.x * h, p0.y + t_start.y * h);
    let cp2 = Vec2::new(p3.x - t_end.x * h, p3.y - t_end.y * h);
    let mut c = CubicBezier2 {
        cp: [p0, cp1, cp2, p3],
        coeffs: [Vec2::new(0.0, 0.0); 4],
    };
    c.get_coefficients();
    c
}

/// Recursively fits `pts` with exact endpoint- & tangent-locked cubics.
///
/// Every internal split shares the exact same unit tangent `t_mid` between the left
/// and right sub-curves, guaranteeing `G1 = 0.0°` continuity by construction.
fn fit_recursive(
    pts: &[Vec2<f64>],
    t_start: Vec2<f64>,
    t_end: Vec2<f64>,
    tol_px: f64,
    depth: usize,
    out: &mut Vec<CubicBezier2>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    if n < 4 {
        out.push(chord_fallback_cubic(pts[0], pts[n - 1], t_start, t_end));
        return;
    }

    if let Some((curve, u)) = fit_cubic_tangent_locked(pts, t_start, t_end) {
        let (max_err, split_idx) = max_error_and_index(pts, &curve, &u);
        let can_split = depth < MAX_SPLIT_DEPTH && split_idx >= 2 && split_idx + 2 < n;
        if max_err <= tol_px || !can_split {
            out.push(curve);
            return;
        }
        let t_mid = unit_vec(pts[split_idx + 1].sub(pts[split_idx - 1]))
            .or_else(|| unit_vec(pts[split_idx + 1].sub(pts[split_idx])))
            .or_else(|| unit_vec(pts[split_idx].sub(pts[split_idx - 1])))
            .unwrap_or(t_start);
        fit_recursive(&pts[..=split_idx], t_start, t_mid, tol_px, depth + 1, out);
        fit_recursive(&pts[split_idx..], t_mid, t_end, tol_px, depth + 1, out);
    } else {
        let mid = n / 2;
        if depth < MAX_SPLIT_DEPTH && mid >= 2 && mid + 2 < n {
            let t_mid = unit_vec(pts[mid + 1].sub(pts[mid - 1])).unwrap_or(t_start);
            fit_recursive(&pts[..=mid], t_start, t_mid, tol_px, depth + 1, out);
            fit_recursive(&pts[mid..], t_mid, t_end, tol_px, depth + 1, out);
        } else {
            out.push(chord_fallback_cubic(pts[0], pts[n - 1], t_start, t_end));
        }
    }
}

/// Refits a smooth run of cubic primitives into the minimum G1-continuous cubic sequence.
fn refit_cubic_run(
    run: &[(CubicBezier2, NodeId, NodeId)],
    tol_px: f64,
    out_prims: &mut Vec<EdgePrimitive>,
) {
    if run.is_empty() {
        return;
    }
    let start_node = run[0].1;
    let end_node = run[run.len() - 1].2;
    let Some(t_start) = unit_vec(run[0].0.cp[1].sub(run[0].0.cp[0]))
        .or_else(|| unit_vec(run[0].0.cp[3].sub(run[0].0.cp[0])))
    else {
        for (c, s, e) in run {
            out_prims.push(EdgePrimitive::Cubic {
                curve: *c,
                start_node: *s,
                end_node: *e,
            });
        }
        return;
    };
    let last = &run[run.len() - 1].0;
    let Some(t_end) =
        unit_vec(last.cp[3].sub(last.cp[2])).or_else(|| unit_vec(last.cp[3].sub(last.cp[0])))
    else {
        for (c, s, e) in run {
            out_prims.push(EdgePrimitive::Cubic {
                curve: *c,
                start_node: *s,
                end_node: *e,
            });
        }
        return;
    };

    // Sample all cubics in the smooth run at ~1 pt per SAMPLE_STEP_PX.
    let mut pts: Vec<Vec2<f64>> = Vec::with_capacity(run.len() * 8 + 1);
    for (ci, (c, _, _)) in run.iter().enumerate() {
        let chord = c.cp[3].sub(c.cp[0]).norm();
        let steps = ((chord / SAMPLE_STEP_PX).ceil() as usize)
            .clamp(MIN_SAMPLES_PER_CUBIC, MAX_SAMPLES_PER_CUBIC);
        let start_k = usize::from(ci > 0);
        for k in start_k..=steps {
            pts.push(c.eval(k as f64 / steps as f64));
        }
    }

    let mut fitted = Vec::with_capacity(run.len());
    fit_recursive(&pts, t_start, t_end, tol_px, 0, &mut fitted);

    for curve in fitted {
        out_prims.push(EdgePrimitive::Cubic {
            curve,
            start_node,
            end_node,
        });
    }
}

/// Top-down corner-to-corner Schneider refitting across every unique [`kurva_lab_core::SharedEdge`].
pub(super) fn refit_corner_to_corner_graph(graph: &mut VectorGraph, params: &BezierSplatParams) {
    if !params.enable_topdown_schneider {
        return;
    }
    let tol_px = adaptive_schneider_tol_px(graph.width, graph.height, params);
    let corner_cos = params.schneider_corner_cos_min;

    for edge in &mut graph.edges {
        if edge.fitted_segments.len() < 2 {
            continue;
        }
        let mut out: Vec<EdgePrimitive> = Vec::with_capacity(edge.fitted_segments.len());
        let mut run: Vec<(CubicBezier2, NodeId, NodeId)> = Vec::new();

        for prim in &edge.fitted_segments {
            match prim {
                EdgePrimitive::Line { .. } => {
                    if !run.is_empty() {
                        refit_cubic_run(&run, tol_px, &mut out);
                        run.clear();
                    }
                    out.push(prim.clone());
                }
                EdgePrimitive::Cubic {
                    curve,
                    start_node,
                    end_node,
                } => {
                    if let Some((prev, _, _)) = run.last() {
                        let u1 = unit_vec(prev.cp[3].sub(prev.cp[2]));
                        let u2 = unit_vec(curve.cp[1].sub(curve.cp[0]));
                        let is_corner = match (u1, u2) {
                            (Some(a), Some(b)) => a.dot(b) < corner_cos,
                            _ => true,
                        };
                        if is_corner {
                            refit_cubic_run(&run, tol_px, &mut out);
                            run.clear();
                        }
                    }
                    run.push((*curve, *start_node, *end_node));
                }
            }
        }
        if !run.is_empty() {
            refit_cubic_run(&run, tol_px, &mut out);
        }
        edge.fitted_segments = out;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{EdgeId, HalfEdgeId, SharedEdge};

    fn make_cubic(cp: [Vec2<f64>; 4]) -> CubicBezier2 {
        let mut c = CubicBezier2 {
            cp,
            coeffs: [Vec2::new(0.0, 0.0); 4],
        };
        c.get_coefficients();
        c
    }

    fn make_graph(w: usize, h: usize, prims: Vec<EdgePrimitive>) -> VectorGraph {
        VectorGraph {
            width: w,
            height: h,
            nodes: Vec::new(),
            edges: vec![SharedEdge {
                id: EdgeId(0),
                start_node: NodeId(0),
                end_node: NodeId(1),
                nodes: vec![NodeId(0), NodeId(1)],
                step_lengths: vec![1, 1],
                right_face: 0,
                left_face: 1,
                half_edges: [HalfEdgeId(0), HalfEdgeId(1)],
                fitted_segments: prims,
                is_border: false,
                is_closed_loop: false,
                corner_flags: Vec::new(),
            }],
            half_edges: Vec::new(),
            face_loops: Vec::new(),
            face_parent: Vec::new(),
            face_children: Vec::new(),
            face_pixel_counts: Vec::new(),
        }
    }

    #[test]
    fn resolution_tolerance_scales_and_clamps() {
        let p = BezierSplatParams::default();
        assert!((adaptive_schneider_tol_px(128, 128, &p) - 0.35).abs() < 1e-9);
        assert!((adaptive_schneider_tol_px(1024, 1024, &p) - 0.4096).abs() < 1e-9);
        assert!((adaptive_schneider_tol_px(2000, 2000, &p) - 0.80).abs() < 1e-9);
        assert!((adaptive_schneider_tol_px(8000, 8000, &p) - 1.00).abs() < 1e-9);
    }

    #[test]
    fn quarter_circle_fits_in_one_cubic_under_tol() {
        let r = 200.0_f64;
        let k = 0.552_284_749_8 * r;
        let arc = make_cubic([
            Vec2::new(r, 0.0),
            Vec2::new(r, k),
            Vec2::new(k, r),
            Vec2::new(0.0, r),
        ]);
        let (a, b, _) = arc.de_casteljau_split(0.5);
        let (a1, a2, _) = a.de_casteljau_split(0.5);
        let (b1, b2, _) = b.de_casteljau_split(0.5);
        let mut g = make_graph(
            2000,
            2000,
            vec![a1, a2, b1, b2]
                .into_iter()
                .map(|curve| EdgePrimitive::Cubic {
                    curve,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                })
                .collect(),
        );
        refit_corner_to_corner_graph(&mut g, &BezierSplatParams::default());
        assert_eq!(g.edges[0].fitted_segments.len(), 1);
    }

    #[test]
    fn sharp_l_corner_preserves_corner_split() {
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(40.0, 0.0),
            Vec2::new(60.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(60.0, 0.0),
            Vec2::new(60.0, 20.0),
            Vec2::new(60.0, 40.0),
            Vec2::new(60.0, 60.0),
        ]);
        let mut g = make_graph(
            2000,
            2000,
            vec![
                EdgePrimitive::Cubic {
                    curve: c1,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                },
                EdgePrimitive::Cubic {
                    curve: c2,
                    start_node: NodeId(1),
                    end_node: NodeId(2),
                },
            ],
        );
        refit_corner_to_corner_graph(&mut g, &BezierSplatParams::default());
        assert_eq!(g.edges[0].fitted_segments.len(), 2);
    }

    #[test]
    fn internal_splits_are_strictly_g1() {
        // Strong S-curve guarantees at least one internal recursive split.
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(30.0, 90.0),
            Vec2::new(60.0, 90.0),
            Vec2::new(90.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(90.0, 0.0),
            Vec2::new(120.0, -90.0),
            Vec2::new(150.0, -90.0),
            Vec2::new(180.0, 0.0),
        ]);
        let mut g = make_graph(
            512,
            512,
            vec![
                EdgePrimitive::Cubic {
                    curve: c1,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                },
                EdgePrimitive::Cubic {
                    curve: c2,
                    start_node: NodeId(1),
                    end_node: NodeId(2),
                },
            ],
        );
        refit_corner_to_corner_graph(&mut g, &BezierSplatParams::default());
        let prims = &g.edges[0].fitted_segments;
        assert!(prims.len() >= 2);
        for pair in prims.windows(2) {
            if let (EdgePrimitive::Cubic { curve: a, .. }, EdgePrimitive::Cubic { curve: b, .. }) =
                (&pair[0], &pair[1])
            {
                let u1 = unit_vec(a.cp[3].sub(a.cp[2])).unwrap();
                let u2 = unit_vec(b.cp[1].sub(b.cp[0])).unwrap();
                let ang = u1.dot(u2).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(ang < 0.01, "expected strict G1 split, got {ang} deg");
            }
        }
    }
}
