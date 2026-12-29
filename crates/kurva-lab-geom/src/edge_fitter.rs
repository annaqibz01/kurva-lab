//! Single-pass parallel per-edge cubic Bezier fitter for [`VectorGraph`].
//!
//! Fits every unique [`SharedEdge`] **exactly once** using `rayon`, producing
//! [`EdgePrimitive::Line`] or [`EdgePrimitive::Cubic`] segments with pinned
//! junction endpoints. Adjacent faces automatically share bit-identical control
//! points through their `HalfEdge` orientation bits.

use kurva_lab_core::{
    Color4, CubicBezier2, EdgePrimitive, Node, NodeId, QuadBezier2, SharedEdge, Vec2, VectorGraph,
    oklab,
};
use rayon::prelude::*;

use crate::bezier_fitter::BezierFitterParams;

#[derive(Clone)]
struct Frag {
    start: usize,
    length: usize,
    next: Option<usize>,
    cost: f64,
    dirty: bool,
}

#[derive(Default)]
struct FitScratch {
    t: Vec<f64>,
    pts: Vec<Vec2<f64>>,
}

fn compute_data_and_time(
    nodes: &[Node],
    chain: &[NodeId],
    s: usize,
    e: usize,
    scratch: &mut FitScratch,
) {
    scratch.t.clear();
    scratch.pts.clear();
    if e <= s + 1 || e >= chain.len() {
        return;
    }
    let k = e - s - 1;
    let p0 = nodes[chain[s].0 as usize].pos;
    let p3 = nodes[chain[e].0 as usize].pos;
    scratch.t.reserve(k);
    scratch.pts.reserve(k);
    for j in 0..k {
        let pt = nodes[chain[s + 1 + j].0 as usize].pos;
        let len = if j == 0 {
            pt.sub(p0).norm()
        } else {
            scratch.t[j - 1] + pt.sub(scratch.pts[j - 1]).norm()
        };
        scratch.pts.push(pt);
        scratch.t.push(len);
    }
    let mut total_len = scratch.t[k - 1] + p3.sub(scratch.pts[k - 1]).norm();
    if total_len == 0.0 {
        total_len = 1.0;
    }
    let inv_len = 1.0 / total_len;
    for t in &mut scratch.t {
        *t *= inv_len;
    }
}

fn fit_subchain(
    nodes: &[Node],
    chain: &[NodeId],
    s: usize,
    e: usize,
    scratch: &mut FitScratch,
) -> (CubicBezier2, f64) {
    let mut curve = CubicBezier2::default();
    if e <= s || e >= chain.len() {
        return (curve, 0.0);
    }
    curve.cp[0] = nodes[chain[s].0 as usize].pos;
    curve.cp[3] = nodes[chain[e].0 as usize].pos;

    compute_data_and_time(nodes, chain, s, e, scratch);
    let t = &scratch.t;
    let pts = &scratch.pts;
    let k = pts.len();
    if k == 0 {
        return (curve, 0.0);
    }
    if k == 1 || k == 2 {
        let p0 = curve.cp[0];
        let p3 = curve.cp[3];
        curve.cp[1] = p0.scale(0.75).add(p3.scale(0.25));
        curve.cp[2] = p3.scale(0.75).add(p0.scale(0.25));
        curve.get_coefficients();
        let sse: f64 = (0..k)
            .map(|j| {
                let pred = p0.scale(1.0 - t[j]).add(p3.scale(t[j]));
                pred.sub(pts[j]).norm_sq()
            })
            .sum();
        return (curve, sse);
    }
    if k == 3 {
        let mut quad = QuadBezier2::default();
        quad.fit_data_fixed_ends(t, pts, curve.cp[0], curve.cp[3]);
        curve.coeffs[0] = quad.coeffs[0];
        curve.coeffs[1] = quad.coeffs[1];
        curve.coeffs[2] = quad.coeffs[2];
        curve.coeffs[3] = Vec2::new(0.0, 0.0);
        curve.set_coefficients();
        let sse: f64 = (0..k).map(|j| quad.eval(t[j]).sub(pts[j]).norm_sq()).sum();
        return (curve, sse);
    }
    curve.fit_data_fixed_ends(t, pts, curve.cp[0], curve.cp[3]);
    let sse: f64 = (0..k).map(|j| curve.eval(t[j]).sub(pts[j]).norm_sq()).sum();
    (curve, sse)
}

fn frag_self_cost(nodes: &[Node], chain: &[NodeId], f: &mut Frag, scratch: &mut FitScratch) -> f64 {
    if f.dirty {
        let (_, cost) = fit_subchain(nodes, chain, f.start, f.start + f.length, scratch);
        f.cost = cost;
        f.dirty = false;
    }
    f.cost
}

fn frag_dislike(
    nodes: &[Node],
    chain: &[NodeId],
    f: &mut Frag,
    ds: i32,
    de: i32,
    scratch: &mut FitScratch,
) -> f64 {
    let base = frag_self_cost(nodes, chain, f, scratch);
    let ns = (f.start as i32 + ds).max(0) as usize;
    let ne = (f.start as i32 + f.length as i32 + de).clamp(0, chain.len() as i32 - 1) as usize;
    if ne <= ns {
        return 0.0;
    }
    let (_, alt) = fit_subchain(nodes, chain, ns, ne, scratch);
    let diff = base - alt;
    if ds < de { -diff } else { diff }
}

const COLLINEAR_LINE_TOL_SQ: f64 = 0.04 * 0.04;

/// Maximum squared perpendicular distance of intermediate chain nodes from chord `(chain[s], chain[e])`.
fn max_perp_dist_sq(nodes: &[Node], chain: &[NodeId], s: usize, e: usize) -> f64 {
    if e <= s + 1 {
        return 0.0;
    }
    let p0 = nodes[chain[s].0 as usize].pos;
    let p1 = nodes[chain[e].0 as usize].pos;
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let len_sq = dx * dx + dy * dy;
    let mut max_d2 = 0.0_f64;
    for node_id in &chain[(s + 1)..e] {
        let p = nodes[node_id.0 as usize].pos;
        let d2 = if len_sq <= 1e-18 {
            let ex = p.x - p0.x;
            let ey = p.y - p0.y;
            ex * ex + ey * ey
        } else {
            let cross = (p.x - p0.x) * dy - (p.y - p0.y) * dx;
            (cross * cross) / len_sq
        };
        if d2 > max_d2 {
            max_d2 = d2;
        }
    }
    max_d2
}

/// Computes an adaptive threshold multiplier for `edge` based on perceptual Oklab ΔE
/// across its adjacent faces.
///
/// - High contrast (`ΔE >= 0.25`): `0.65×` (tighter fit for sharp silhouettes/logos)
/// - Low contrast (`ΔE <= 0.03`): `1.65×` (fewer redundant curves on subtle tone shifts)
fn edge_error_scale(edge: &SharedEdge, region_colors: &[Color4<u8>]) -> f64 {
    if region_colors.is_empty() {
        return 1.0;
    }
    let lf = edge.left_face;
    let rf = edge.right_face;
    if lf < 0 || rf < 0 {
        return 0.65;
    }
    let (Some(&cl), Some(&cr)) = (
        region_colors.get(lf as usize),
        region_colors.get(rf as usize),
    ) else {
        return 1.0;
    };
    let a = oklab::bgra_u8_to_oklaba_f32(cl);
    let b = oklab::bgra_u8_to_oklaba_f32(cr);
    let de = oklab::oklaba_dist_sq_f32(a, b).sqrt() as f64;
    let t = ((de - 0.03) / (0.25 - 0.03)).clamp(0.0, 1.0);
    1.65 + t * (0.65 - 1.65)
}

fn fit_single_edge(
    nodes: &[Node],
    edge: &SharedEdge,
    params: &BezierFitterParams,
    error_scale: f64,
) -> Vec<EdgePrimitive> {
    let chain = &edge.nodes;
    let len = chain.len();
    if len < 2 {
        return Vec::new();
    }
    if len == 2 {
        return vec![EdgePrimitive::Line {
            start_node: chain[0],
            end_node: chain[1],
        }];
    }

    let mut scratch = FitScratch::default();
    let span_len = len - 1;
    let mut frags: Vec<Frag> = (0..span_len)
        .map(|k| Frag {
            start: k,
            length: 1,
            next: if k + 1 < span_len { Some(k + 1) } else { None },
            cost: 0.0,
            dirty: true,
        })
        .collect();

    let thresh_init = params.stat_thresh_initial * error_scale;
    let thresh_final = params.stat_thresh_final * error_scale;
    let mut thresh = thresh_init;
    let mut mult = 1.0_f64;
    if thresh_init > 0.0 && thresh_final > thresh_init && params.max_iterations > 0 {
        let log_step = (thresh_final / thresh_init).ln()
            / (params.max_iterations as f64 * params.ramp_fraction);
        mult = log_step.exp();
    }

    for iter in 0..params.max_iterations {
        let mut f_idx = Some(0usize);
        while let Some(fi) = f_idx {
            let Some(f2i) = frags[fi].next else { break };
            let c1 = frag_self_cost(nodes, chain, &mut frags[fi], &mut scratch);
            let c2 = frag_self_cost(nodes, chain, &mut frags[f2i], &mut scratch);
            let merged_end = frags[fi].start + frags[fi].length + frags[f2i].length;
            let (_, cm) = fit_subchain(nodes, chain, frags[fi].start, merged_end, &mut scratch);

            if cm - (c1 + c2) < thresh {
                frags[fi].length += frags[f2i].length;
                frags[fi].next = frags[f2i].next;
                frags[fi].dirty = true;
            } else if frags[fi].length > 1
                && (frag_dislike(nodes, chain, &mut frags[f2i], -1, 0, &mut scratch)
                    - frag_dislike(nodes, chain, &mut frags[fi], 0, -1, &mut scratch)
                    < 0.0)
            {
                frags[f2i].length += 1;
                frags[f2i].start -= 1;
                frags[fi].length -= 1;
                frags[fi].dirty = true;
                frags[f2i].dirty = true;
            } else if frags[f2i].length > 1
                && (frag_dislike(nodes, chain, &mut frags[fi], 0, 1, &mut scratch)
                    - frag_dislike(nodes, chain, &mut frags[f2i], 1, 0, &mut scratch)
                    < 0.0)
            {
                frags[fi].length += 1;
                frags[f2i].length -= 1;
                frags[f2i].start += 1;
                frags[fi].dirty = true;
                frags[f2i].dirty = true;
            }
            f_idx = frags[fi].next;
        }
        if (iter as f64) < params.max_iterations as f64 * params.ramp_fraction {
            thresh *= mult;
        } else {
            thresh = thresh_final;
        }
    }

    let mut prims = Vec::new();
    let mut f_idx = Some(0usize);
    while let Some(fi) = f_idx {
        let s = frags[fi].start;
        let e = s + frags[fi].length;
        let sn = chain[s];
        let en = chain[e];
        if e <= s + 1 || max_perp_dist_sq(nodes, chain, s, e) <= COLLINEAR_LINE_TOL_SQ {
            prims.push(EdgePrimitive::Line {
                start_node: sn,
                end_node: en,
            });
        } else {
            let (curve, _) = fit_subchain(nodes, chain, s, e, &mut scratch);
            prims.push(EdgePrimitive::Cubic {
                curve,
                start_node: sn,
                end_node: en,
            });
        }
        f_idx = frags[fi].next;
    }

    prims
}

/// Fits every unique [`SharedEdge`] in `graph` **exactly once** with uniform error budget.
pub fn fit_graph_edges(graph: &mut VectorGraph, params: &BezierFitterParams) {
    fit_graph_edges_adaptive(graph, params, &[]);
}

/// Fits every unique [`SharedEdge`] in `graph` **exactly once** (parallelized via `rayon`
/// when `edges.len() >= 16`) using an adaptive Oklab ΔE error budget per boundary contrast
/// and demoting collinear sub-chains to [`EdgePrimitive::Line`].
pub fn fit_graph_edges_adaptive(
    graph: &mut VectorGraph,
    params: &BezierFitterParams,
    region_colors: &[Color4<u8>],
) {
    let nodes = &graph.nodes;
    if graph.edges.len() >= 16 {
        graph.edges.par_iter_mut().for_each(|edge| {
            let scale = edge_error_scale(edge, region_colors);
            edge.fitted_segments = fit_single_edge(nodes, edge, params, scale);
        });
    } else {
        for edge in &mut graph.edges {
            let scale = edge_error_scale(edge, region_colors);
            edge.fitted_segments = fit_single_edge(nodes, edge, params, scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph_builder::{build_vector_graph, materialize_to_vector_image};
    use kurva_lab_core::{ContourElement, Region, VectorImage};

    fn make_node(x: f64, y: f64, node_type: i32) -> Node {
        let mut nd = Node::new();
        nd.pos = Vec2::new(x, y);
        nd.init_pos = nd.pos;
        nd.node_type = node_type;
        nd
    }

    fn make_ce(nb: i32) -> ContourElement {
        ContourElement {
            neighbor_region: nb,
            step_length: 1,
            flags: 0,
        }
    }

    #[test]
    fn shared_edge_fitted_once_shares_bit_identical_curve() {
        // Two regions sharing a curved 6-node interior boundary.
        let mut nodes = vec![
            make_node(0.0, 0.0, 3), // 0
            make_node(4.0, 0.0, 3), // 1
            make_node(8.0, 0.0, 3), // 2
            make_node(0.0, 5.0, 3), // 3
            make_node(4.0, 5.0, 3), // 4
            make_node(8.0, 5.0, 3), // 5
        ];
        // Interior curved chain nodes 6..=9
        nodes.push(make_node(4.6, 1.0, 0)); // 6
        nodes.push(make_node(5.0, 2.0, 0)); // 7
        nodes.push(make_node(5.0, 3.0, 0)); // 8
        nodes.push(make_node(4.6, 4.0, 0)); // 9

        let mut vi = VectorImage {
            width: 8,
            height: 5,
            nodes,
            regions: vec![
                Region {
                    id: 0,
                    node_indices: vec![0, 1, 6, 7, 8, 9, 4, 3],
                    contour_elements: vec![
                        make_ce(-1),
                        make_ce(1),
                        make_ce(1),
                        make_ce(1),
                        make_ce(1),
                        make_ce(1),
                        make_ce(-1),
                        make_ce(-1),
                    ],
                    ..Region::default()
                },
                Region {
                    id: 1,
                    node_indices: vec![1, 2, 5, 4, 9, 8, 7, 6],
                    contour_elements: vec![
                        make_ce(-1),
                        make_ce(-1),
                        make_ce(-1),
                        make_ce(0),
                        make_ce(0),
                        make_ce(0),
                        make_ce(0),
                        make_ce(0),
                    ],
                    ..Region::default()
                },
            ],
            ..VectorImage::default()
        };

        let mut graph = build_vector_graph(&vi, &[20, 20]);
        fit_graph_edges(&mut graph, &BezierFitterParams::default());
        materialize_to_vector_image(&graph, &mut vi);

        // Exactly one fitted cubic curve shared across both faces with opposite directions.
        assert_eq!(vi.bezier_curves.len(), 1);
        let r0_c = vi.regions[0]
            .curve_refs
            .iter()
            .find(|cr| cr.curve_type != 0)
            .expect("region 0 cubic");
        let r1_c = vi.regions[1]
            .curve_refs
            .iter()
            .find(|cr| cr.curve_type != 0)
            .expect("region 1 cubic");
        assert_eq!(r0_c.index, r1_c.index);
        assert_ne!(r0_c.curve_type, r1_c.curve_type);
        assert_eq!(r0_c.start_node, r1_c.end_node);
        assert_eq!(r0_c.end_node, r1_c.start_node);
    }

    #[test]
    fn collinear_chain_emits_line_primitive() {
        let nodes = vec![
            make_node(0.0, 0.0, 3),
            make_node(2.0, 0.0, 0),
            make_node(4.0, 0.0, 0),
            make_node(6.0, 0.0, 3),
        ];
        let edge = SharedEdge {
            id: kurva_lab_core::EdgeId(0),
            start_node: NodeId(0),
            end_node: NodeId(3),
            nodes: vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3)],
            step_lengths: vec![1; 4],
            right_face: 0,
            left_face: 1,
            half_edges: [kurva_lab_core::HalfEdgeId(0), kurva_lab_core::HalfEdgeId(1)],
            fitted_segments: Vec::new(),
            is_border: false,
            is_closed_loop: false,
            corner_flags: Vec::new(),
        };
        let prims = fit_single_edge(&nodes, &edge, &BezierFitterParams::default(), 1.0);
        assert_eq!(prims.len(), 1);
        assert!(matches!(prims[0], EdgePrimitive::Line { .. }));
    }

    #[test]
    fn adaptive_error_budget_tighter_on_high_contrast_edge() {
        let edge = SharedEdge {
            id: kurva_lab_core::EdgeId(0),
            start_node: NodeId(0),
            end_node: NodeId(1),
            nodes: vec![NodeId(0), NodeId(1)],
            step_lengths: vec![1; 2],
            right_face: 0,
            left_face: 1,
            half_edges: [kurva_lab_core::HalfEdgeId(0), kurva_lab_core::HalfEdgeId(1)],
            fitted_segments: Vec::new(),
            is_border: false,
            is_closed_loop: false,
            corner_flags: Vec::new(),
        };
        let high_contrast = [Color4::new(0, 0, 0, 255), Color4::new(255, 255, 255, 255)];
        let low_contrast = [
            Color4::new(128, 128, 128, 255),
            Color4::new(130, 130, 130, 255),
        ];
        let s_hi = edge_error_scale(&edge, &high_contrast);
        let s_lo = edge_error_scale(&edge, &low_contrast);
        assert!(s_hi < s_lo, "expected s_hi ({s_hi}) < s_lo ({s_lo})");
        assert!((s_hi - 0.65).abs() < 1e-6);
        assert!((s_lo - 1.65).abs() < 1e-6);
    }
}
