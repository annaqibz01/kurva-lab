//! Watertight G1 cubic-pair merging pass (inverse of De Casteljau subdivision).
//!
//! Operates strictly once per undirected [`kurva_lab_core::SharedEdge`] so adjacent
//! faces always share bit-identical merged curves and topology stays `100.0`.

use kurva_lab_core::{CubicBezier2, EdgePrimitive, Vec2, VectorGraph};

use super::BezierSplatParams;

/// Maximum number of bottom-up merge sweeps per `SharedEdge`.
const MAX_MERGE_PASSES: usize = 4;

/// Number of uniform samples per original cubic (total `2 * SAMPLES_PER_CURVE - 1` points).
const SAMPLES_PER_CURVE: usize = 9;

#[inline]
pub(super) fn unit_vec(v: Vec2<f64>) -> Option<Vec2<f64>> {
    let len = v.norm();
    if len > 1e-9 && len.is_finite() {
        Some(v.scale(1.0 / len))
    } else {
        None
    }
}

/// Exact endpoint- & tangent-locked least-squares cubic fit (`cp1 = p0 + α₁·t1`, `cp2 = p3 - α₂·t2`).
///
/// Preserves G1 continuity at both outer endpoints so merging/refitting never introduces new kinks
/// with neighboring segments, and solves a well-conditioned 2×2 system in `(α₁, α₂)`.
/// Returns `(curve, refined_params)` so callers can evaluate max error directly at `u`.
pub(super) fn fit_cubic_tangent_locked(
    pts: &[Vec2<f64>],
    t_start: Vec2<f64>,
    t_end: Vec2<f64>,
) -> Option<(CubicBezier2, Vec<f64>)> {
    let n = pts.len();
    if n < 4 {
        return None;
    }
    let p0 = pts[0];
    let p3 = pts[n - 1];

    // Cumulative chord-length parameterization in [0, 1].
    let mut u = vec![0.0_f64; n];
    let mut total = 0.0_f64;
    for i in 1..n {
        total += pts[i].sub(pts[i - 1]).norm();
        u[i] = total;
    }
    if total <= 1e-6 || !total.is_finite() {
        return None;
    }
    for val in &mut u {
        *val /= total;
    }

    let mut curve = solve_handle_lengths(&u, pts, p0, p3, t_start, t_end)?;

    // Schneider Newton re-parameterization (4 sweeps) drives error down to ~0.001 px.
    for _ in 0..4 {
        for i in 1..(n - 1) {
            let t = u[i];
            let q = curve.eval(t);
            let d1 = curve.eval_d1(t);
            let d2 = curve.eval_d2(t);
            let diff = q.sub(pts[i]);
            let num = diff.dot(d1);
            let den = d1.dot(d1) + diff.dot(d2);
            if den.abs() > 1e-12 && den.is_finite() {
                let next = (t - num / den).clamp(u[i - 1] + 1e-6, u[i + 1] - 1e-6);
                if next.is_finite() {
                    u[i] = next;
                }
            }
        }
        if let Some(refined) = solve_handle_lengths(&u, pts, p0, p3, t_start, t_end) {
            curve = refined;
        } else {
            break;
        }
    }
    Some((curve, u))
}

fn solve_handle_lengths(
    u: &[f64],
    pts: &[Vec2<f64>],
    p0: Vec2<f64>,
    p3: Vec2<f64>,
    t_start: Vec2<f64>,
    t_end: Vec2<f64>,
) -> Option<CubicBezier2> {
    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c11 = 0.0_f64;
    let mut x0 = 0.0_f64;
    let mut x1 = 0.0_f64;

    for (&t, &pt) in u.iter().zip(pts.iter()) {
        let omt = 1.0 - t;
        let b0 = omt * omt * omt;
        let b1 = 3.0 * omt * omt * t;
        let b2 = 3.0 * omt * t * t;
        let b3 = t * t * t;
        // Basis vectors along unit endpoint tangents (cp1 = p0 + α₁·t_start, cp2 = p3 - α₂·t_end).
        let a1x = b1 * t_start.x;
        let a1y = b1 * t_start.y;
        let a2x = -b2 * t_end.x;
        let a2y = -b2 * t_end.y;
        c00 += a1x * a1x + a1y * a1y;
        c01 += a1x * a2x + a1y * a2y;
        c11 += a2x * a2x + a2y * a2y;

        let b01 = b0 + b1;
        let b23 = b2 + b3;
        let tx = pt.x - (b01 * p0.x + b23 * p3.x);
        let ty = pt.y - (b01 * p0.y + b23 * p3.y);
        x0 += a1x * tx + a1y * ty;
        x1 += a2x * tx + a2y * ty;
    }

    let det = c00 * c11 - c01 * c01;
    if det.abs() <= 1e-12 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let alpha1 = (c11 * x0 - c01 * x1) * inv_det;
    let alpha2 = (c00 * x1 - c01 * x0) * inv_det;
    let chord = p3.sub(p0).norm().max(1e-6);
    if !alpha1.is_finite()
        || !alpha2.is_finite()
        || alpha1 <= 0.0
        || alpha2 <= 0.0
        || alpha1 > chord * 1.5
        || alpha2 > chord * 1.5
    {
        return None;
    }
    let cp1 = Vec2::new(p0.x + alpha1 * t_start.x, p0.y + alpha1 * t_start.y);
    let cp2 = Vec2::new(p3.x - alpha2 * t_end.x, p3.y - alpha2 * t_end.y);
    Some(make_cubic([p0, cp1, cp2, p3]))
}

#[inline]
fn make_cubic(cp: [Vec2<f64>; 4]) -> CubicBezier2 {
    let mut c = CubicBezier2 {
        cp,
        coeffs: [Vec2::new(0.0, 0.0); 4],
    };
    c.get_coefficients();
    c
}

/// Evaluates max geometric distance from sampled points to the fitted cubic using
/// a dense 32-segment polyline projection (immune to parameterization mismatch).
fn max_fit_error(pts: &[Vec2<f64>], curve: &CubicBezier2) -> f64 {
    const POLY_SEGS: usize = 32;
    let mut poly = [Vec2::new(0.0, 0.0); POLY_SEGS + 1];
    for (i, dst) in poly.iter_mut().enumerate() {
        *dst = curve.eval(i as f64 / POLY_SEGS as f64);
    }
    let mut max_err_sq = 0.0_f64;
    for &pt in pts {
        let mut best_sq = f64::INFINITY;
        for seg in poly.windows(2) {
            let a = seg[0];
            let b = seg[1];
            let ab = b.sub(a);
            let ab_sq = ab.norm_sq();
            let t = if ab_sq > 1e-12 {
                pt.sub(a).dot(ab) / ab_sq
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let proj = Vec2::new(a.x + t * ab.x, a.y + t * ab.y);
            let d2 = pt.sub(proj).norm_sq();
            if d2 < best_sq {
                best_sq = d2;
            }
        }
        if best_sq > max_err_sq {
            max_err_sq = best_sq;
        }
    }
    max_err_sq.sqrt()
}

fn try_merge_pair(
    c1: &CubicBezier2,
    c2: &CubicBezier2,
    params: &BezierSplatParams,
) -> Option<CubicBezier2> {
    // 1. Strict G1 tangent continuity guard so corners/cusps are never merged.
    let t_end1 = unit_vec(c1.cp[3].sub(c1.cp[2]))?;
    let t_start2 = unit_vec(c2.cp[1].sub(c2.cp[0]))?;
    if t_end1.dot(t_start2) < params.cubic_merge_cos_min {
        return None;
    }

    // 2. Sample both original cubics uniformly (shared junction appears once).
    let mut pts = [Vec2::new(0.0, 0.0); 2 * SAMPLES_PER_CURVE - 1];
    let denom = (SAMPLES_PER_CURVE - 1) as f64;
    for (i, dst) in pts.iter_mut().take(SAMPLES_PER_CURVE).enumerate() {
        *dst = c1.eval(i as f64 / denom);
    }
    for i in 1..SAMPLES_PER_CURVE {
        pts[SAMPLES_PER_CURVE - 1 + i] = c2.eval(i as f64 / denom);
    }

    // 3. Fit single endpoint- & tangent-locked cubic (preserves G1 at both outer endpoints).
    let t_start1 = unit_vec(c1.cp[1].sub(c1.cp[0]))?;
    let t_end2 = unit_vec(c2.cp[3].sub(c2.cp[2]))?;
    let (merged, _) = fit_cubic_tangent_locked(&pts, t_start1, t_end2)?;

    // 4. Geometric accuracy gate (closest-point polyline projection).
    let err = max_fit_error(&pts, &merged);
    if err <= params.cubic_merge_max_err_px {
        Some(merged)
    } else {
        None
    }
}

/// Bottom-up deterministic G1 cubic-pair merging across every unique [`SharedEdge`].
pub(super) fn merge_smooth_cubics_graph(graph: &mut VectorGraph, params: &BezierSplatParams) {
    if !params.enable_cubic_merge {
        return;
    }
    for edge in &mut graph.edges {
        if edge.fitted_segments.len() < 2 {
            continue;
        }
        for _ in 0..MAX_MERGE_PASSES {
            let mut merged_any = false;
            let mut out: Vec<EdgePrimitive> = Vec::with_capacity(edge.fitted_segments.len());
            let mut i = 0usize;
            while i < edge.fitted_segments.len() {
                if i + 1 < edge.fitted_segments.len()
                    && let (
                        EdgePrimitive::Cubic {
                            curve: c1,
                            start_node: s1,
                            ..
                        },
                        EdgePrimitive::Cubic {
                            curve: c2,
                            end_node: e2,
                            ..
                        },
                    ) = (&edge.fitted_segments[i], &edge.fitted_segments[i + 1])
                    && let Some(cm) = try_merge_pair(c1, c2, params)
                {
                    out.push(EdgePrimitive::Cubic {
                        curve: cm,
                        start_node: *s1,
                        end_node: *e2,
                    });
                    merged_any = true;
                    i += 2;
                    continue;
                }
                out.push(edge.fitted_segments[i].clone());
                i += 1;
            }
            edge.fitted_segments = out;
            if !merged_any || edge.fitted_segments.len() < 2 {
                break;
            }
        }
    }
}

/// Projects consecutive smooth `Cubic` handles onto a shared handle-length-weighted tangent
/// (`0.0°` kink) while leaving sharp corners (`dot < params.strict_g1_cos_min`) untouched.
pub(super) fn enforce_strict_g1_graph(graph: &mut VectorGraph, params: &BezierSplatParams) {
    if !params.enable_strict_g1 {
        return;
    }
    for edge in &mut graph.edges {
        let m = edge.fitted_segments.len();
        for i in 0..m.saturating_sub(1) {
            let (left, right) = edge.fitted_segments.split_at_mut(i + 1);
            if let (
                EdgePrimitive::Cubic { curve: c1, .. },
                EdgePrimitive::Cubic { curve: c2, .. },
            ) = (&mut left[i], &mut right[0])
            {
                let v1 = c1.cp[3].sub(c1.cp[2]);
                let v2 = c2.cp[1].sub(c2.cp[0]);
                let l1 = v1.norm();
                let l2 = v2.norm();
                if l1 <= 1e-6 || l2 <= 1e-6 {
                    continue;
                }
                let u1 = v1.scale(1.0 / l1);
                let u2 = v2.scale(1.0 / l2);
                if u1.dot(u2) < params.strict_g1_cos_min {
                    continue;
                }
                let sum = Vec2::new(u1.x * l1 + u2.x * l2, u1.y * l1 + u2.y * l2);
                let sl = sum.norm();
                if sl <= 1e-9 {
                    continue;
                }
                let t = sum.scale(1.0 / sl);
                c1.cp[2] = Vec2::new(c1.cp[3].x - t.x * l1, c1.cp[3].y - t.y * l1);
                c2.cp[1] = Vec2::new(c2.cp[0].x + t.x * l2, c2.cp[0].y + t.y * l2);
                c1.get_coefficients();
                c2.get_coefficients();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{EdgeId, HalfEdgeId, NodeId, SharedEdge};

    fn make_edge(prims: Vec<EdgePrimitive>) -> VectorGraph {
        VectorGraph {
            width: 100,
            height: 100,
            nodes: Vec::new(),
            edges: vec![SharedEdge {
                id: EdgeId(0),
                start_node: NodeId(0),
                end_node: NodeId(2),
                nodes: vec![NodeId(0), NodeId(1), NodeId(2)],
                step_lengths: vec![1, 1, 1],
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
    fn two_halves_of_smooth_cubic_merge_back_to_one() {
        let orig = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 40.0),
            Vec2::new(60.0, 40.0),
            Vec2::new(80.0, 0.0),
        ]);
        let (left, right, _) = orig.de_casteljau_split(0.5);
        let mut g = make_edge(vec![
            EdgePrimitive::Cubic {
                curve: left,
                start_node: NodeId(0),
                end_node: NodeId(1),
            },
            EdgePrimitive::Cubic {
                curve: right,
                start_node: NodeId(1),
                end_node: NodeId(2),
            },
        ]);
        merge_smooth_cubics_graph(&mut g, &BezierSplatParams::default());
        assert_eq!(g.edges[0].fitted_segments.len(), 1);
        if let EdgePrimitive::Cubic { curve, .. } = &g.edges[0].fitted_segments[0] {
            let err = curve.eval(0.5).sub(orig.eval(0.5)).norm();
            assert!(err < 0.05, "expected midpoint err < 0.05, got {err}");
        } else {
            panic!("expected Cubic primitive");
        }
    }

    #[test]
    fn sharp_corner_cubics_never_merge() {
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(15.0, 0.0),
            Vec2::new(30.0, 0.0),
            Vec2::new(40.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(40.0, 0.0),
            Vec2::new(40.0, 15.0),
            Vec2::new(40.0, 30.0),
            Vec2::new(40.0, 40.0),
        ]);
        let mut g = make_edge(vec![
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
        ]);
        merge_smooth_cubics_graph(&mut g, &BezierSplatParams::default());
        assert_eq!(g.edges[0].fitted_segments.len(), 2);
    }

    #[test]
    fn high_deviation_s_curve_stays_split() {
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 30.0),
            Vec2::new(20.0, 30.0),
            Vec2::new(30.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(30.0, 0.0),
            Vec2::new(40.0, -30.0),
            Vec2::new(50.0, -30.0),
            Vec2::new(60.0, 0.0),
        ]);
        let mut g = make_edge(vec![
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
        ]);
        merge_smooth_cubics_graph(&mut g, &BezierSplatParams::default());
        assert_eq!(g.edges[0].fitted_segments.len(), 2);
    }

    #[test]
    fn strict_g1_aligns_gentle_kink_to_zero_deg() {
        let ang = 12.0_f64.to_radians();
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(30.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0 + 10.0 * ang.cos(), 10.0 * ang.sin()),
            Vec2::new(50.0, 12.0),
            Vec2::new(60.0, 15.0),
        ]);
        let mut g = make_edge(vec![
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
        ]);
        enforce_strict_g1_graph(&mut g, &BezierSplatParams::default());
        if let (EdgePrimitive::Cubic { curve: a, .. }, EdgePrimitive::Cubic { curve: b, .. }) = (
            &g.edges[0].fitted_segments[0],
            &g.edges[0].fitted_segments[1],
        ) {
            let u1 = unit_vec(a.cp[3].sub(a.cp[2])).unwrap();
            let u2 = unit_vec(b.cp[1].sub(b.cp[0])).unwrap();
            let dot = u1.dot(u2).clamp(-1.0, 1.0);
            assert!(
                dot.acos().to_degrees() < 0.01,
                "expected G1 kink < 0.01 deg, got {}",
                dot.acos().to_degrees()
            );
        } else {
            panic!("expected two Cubic primitives");
        }
    }

    #[test]
    fn strict_g1_preserves_sharp_corner() {
        let c1 = make_cubic([
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(30.0, 0.0),
        ]);
        let c2 = make_cubic([
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0, 10.0),
            Vec2::new(30.0, 20.0),
            Vec2::new(30.0, 30.0),
        ]);
        let mut g = make_edge(vec![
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
        ]);
        enforce_strict_g1_graph(&mut g, &BezierSplatParams::default());
        if let (EdgePrimitive::Cubic { curve: a, .. }, EdgePrimitive::Cubic { curve: b, .. }) = (
            &g.edges[0].fitted_segments[0],
            &g.edges[0].fitted_segments[1],
        ) {
            let u1 = unit_vec(a.cp[3].sub(a.cp[2])).unwrap();
            let u2 = unit_vec(b.cp[1].sub(b.cp[0])).unwrap();
            assert!(u1.dot(u2).abs() < 1e-6, "sharp corner must stay 90 deg");
        } else {
            panic!("expected two Cubic primitives");
        }
    }
}
