//! Per-edge LM refinement, Line<->Cubic promotion/demotion, and De Casteljau split proposals.

use kurva_lab_core::{
    Array2, Color4, CubicBezier2, EdgePrimitive, Node, NodeId, PixelMap, SharedEdge, Vec2,
    VectorGraph,
};
use rayon::prelude::*;

use super::BezierSplatParams;
use super::band::{BandInput, EdgeContrast, SplatScratch, extract_band_samples};
use super::color_solve::{EdgeColorTerm, accumulate_edge_color_term};
use super::math::{
    approx_control_poly_len, de_casteljau_split, make_cubic, make_line_cubic,
    max_handle_chord_dist, mdl_cost,
};
use super::solver::{LmCtx, LmOutcome, run_lm_5x5_on_band};

/// Candidate De Casteljau split produced by a parallel edge worker (deferred NodeId).
pub(super) struct SplitProposal {
    edge_idx: usize,
    prim_idx: usize,
    start_node: NodeId,
    end_node: NodeId,
    mid_pos: Vec2<f64>,
    left: CubicBezier2,
    right: CubicBezier2,
    excess_mse: f64,
}

struct EdgePassOutput {
    proposals: Vec<SplitProposal>,
    color_term: Option<EdgeColorTerm>,
}

/// Read-only context shared across parallel edge workers.
#[derive(Clone, Copy)]
pub(super) struct EdgeStageCtx<'a> {
    pub src_img: &'a Array2<Color4<u8>>,
    pub seg_map: &'a PixelMap,
    pub face_oklab: &'a [[f32; 4]],
    pub face_parent: &'a [i32],
    pub is_aa: bool,
    pub allow_topology_ops: bool,
    pub collect_color_terms: bool,
    pub max_lm_iters: usize,
    pub use_par: bool,
    pub params: &'a BezierSplatParams,
}

#[derive(Clone, Copy)]
struct PrimCtx<'a> {
    stage: EdgeStageCtx<'a>,
    edge_idx: usize,
    prim_idx: usize,
    band_inp: BandInput<'a>,
    init_tau: f64,
}

fn handle_line_prim(
    pctx: PrimCtx<'_>,
    nodes: &[Node],
    seg: &mut EdgePrimitive,
    color_term: &mut Option<EdgeColorTerm>,
    scratch: &mut SplatScratch,
) {
    let EdgePrimitive::Line {
        start_node,
        end_node,
    } = *seg
    else {
        return;
    };
    let p0 = nodes[start_node.0 as usize].pos;
    let p3 = nodes[end_node.0 as usize].pos;
    let chord = p3.sub(p0).norm();
    let params = pctx.stage.params;
    if !pctx.stage.allow_topology_ops
        || !params.enable_line_promotion
        || chord < params.line_promote_min_len
    {
        return;
    }

    let init_cubic = make_line_cubic(p0, p3);
    let m = (chord.ceil() as usize).clamp(8, 32);
    if !extract_band_samples(
        &init_cubic.cp,
        m,
        pctx.band_inp,
        &mut scratch.pts,
        &mut scratch.normals,
        &mut scratch.band,
    ) {
        return;
    }

    let band = std::mem::take(&mut scratch.band);
    let lm_ctx = LmCtx {
        init_cp: init_cubic.cp,
        init_tau: pctx.init_tau,
        max_iters: pctx.stage.max_lm_iters,
        band: &band,
        params,
    };
    let lm = run_lm_5x5_on_band(lm_ctx, scratch);
    if let Some(ct) = color_term.as_mut() {
        accumulate_edge_color_term(
            ct,
            pctx.stage.src_img,
            &band,
            scratch,
            pctx.band_inp.contrast.d_ok_sq,
            (1.0 / lm.tau) as f32,
        );
    }

    let should_promote = if params.use_mdl_decisions {
        let n_eff = lm.weight_sum;
        let mdl_line = mdl_cost(n_eff, lm.init_data_mse, 0.0, params.mdl_lambda);
        let mdl_cubic = mdl_cost(n_eff, lm.final_data_mse, 4.0, params.mdl_lambda);
        lm.improved && mdl_cubic < mdl_line
    } else {
        let promote_thresh = if pctx.stage.is_aa {
            params.line_promote_rms_thresh
        } else {
            params.line_promote_rms_thresh * 1.25
        };
        lm.init_data_mse.sqrt() > promote_thresh
            && lm.improved
            && lm.final_data_mse <= lm.init_data_mse * 0.75
    };
    if should_promote {
        *seg = EdgePrimitive::Cubic {
            curve: make_cubic(lm.cp),
            start_node,
            end_node,
        };
    }
    scratch.band = band;
}

fn evaluate_split_candidate(
    pctx: PrimCtx<'_>,
    cp: &[Vec2<f64>; 4],
    lm: LmOutcome,
    start_node: NodeId,
    end_node: NodeId,
    scratch: &mut SplatScratch,
) -> Option<SplitProposal> {
    let params = pctx.stage.params;
    let chord = cp[3].sub(cp[0]).norm();
    let split_thresh = if pctx.stage.is_aa {
        params.split_rms_thresh
    } else {
        params.split_rms_thresh * 1.25
    };
    if !pctx.stage.allow_topology_ops
        || !params.enable_de_casteljau_split
        || chord < params.split_min_chord
        || (!params.use_mdl_decisions && lm.final_data_mse.sqrt() <= split_thresh)
    {
        return None;
    }

    let (left0, right0, mid_pos) = de_casteljau_split(cp, lm.worst_t.clamp(0.22, 0.78));
    let mut mse_sum = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let mut left_out = left0;
    let mut right_out = right0;

    for (idx, sub_cp) in [left0, right0].into_iter().enumerate() {
        let sm = (approx_control_poly_len(&sub_cp).ceil() as usize).clamp(8, 24);
        if !extract_band_samples(
            &sub_cp,
            sm,
            pctx.band_inp,
            &mut scratch.pts,
            &mut scratch.normals,
            &mut scratch.sub_band,
        ) {
            continue;
        }
        let sub_band = std::mem::take(&mut scratch.sub_band);
        let sub_lm = run_lm_5x5_on_band(
            LmCtx {
                init_cp: sub_cp,
                init_tau: lm.tau,
                max_iters: 4,
                band: &sub_band,
                params,
            },
            scratch,
        );
        mse_sum += sub_lm.final_data_mse * sub_lm.weight_sum;
        w_sum += sub_lm.weight_sum;
        if idx == 0 {
            left_out = sub_lm.cp;
        } else {
            right_out = sub_lm.cp;
        }
        scratch.sub_band = sub_band;
    }

    if w_sum <= 1e-6 {
        return None;
    }
    let split_mse = mse_sum / w_sum;
    let accept_split = if params.use_mdl_decisions {
        let n_single = lm.weight_sum;
        let mdl_single = mdl_cost(n_single, lm.final_data_mse, 4.0, params.mdl_lambda);
        let mdl_split = mdl_cost(n_single, split_mse, 10.0, params.mdl_lambda);
        split_mse < lm.final_data_mse && mdl_split < mdl_single
    } else {
        split_mse <= lm.final_data_mse * (1.0 - params.split_min_rel_gain)
    };
    if !accept_split {
        return None;
    }
    Some(SplitProposal {
        edge_idx: pctx.edge_idx,
        prim_idx: pctx.prim_idx,
        start_node,
        end_node,
        mid_pos,
        left: make_cubic(left_out),
        right: make_cubic(right_out),
        excess_mse: (lm.final_data_mse - split_mse) * lm.weight_sum,
    })
}

fn handle_cubic_prim(
    pctx: PrimCtx<'_>,
    seg: &mut EdgePrimitive,
    color_term: &mut Option<EdgeColorTerm>,
    proposals: &mut Vec<SplitProposal>,
    scratch: &mut SplatScratch,
) {
    let EdgePrimitive::Cubic {
        curve,
        start_node,
        end_node,
    } = seg
    else {
        return;
    };
    let (sn, en) = (*start_node, *end_node);
    let params = pctx.stage.params;
    if curve.cp[3].sub(curve.cp[0]).norm() < params.min_chord_len {
        return;
    }
    let m = (approx_control_poly_len(&curve.cp).ceil() as usize).clamp(8, 32);
    if !extract_band_samples(
        &curve.cp,
        m,
        pctx.band_inp,
        &mut scratch.pts,
        &mut scratch.normals,
        &mut scratch.band,
    ) {
        return;
    }

    let band = std::mem::take(&mut scratch.band);
    let lm = run_lm_5x5_on_band(
        LmCtx {
            init_cp: curve.cp,
            init_tau: pctx.init_tau,
            max_iters: pctx.stage.max_lm_iters,
            band: &band,
            params,
        },
        scratch,
    );
    if lm.improved {
        curve.cp = lm.cp;
        curve.get_coefficients();
    }
    if let Some(ct) = color_term.as_mut() {
        accumulate_edge_color_term(
            ct,
            pctx.stage.src_img,
            &band,
            scratch,
            pctx.band_inp.contrast.d_ok_sq,
            (1.0 / lm.tau) as f32,
        );
    }

    let cp_after = curve.cp;
    let proposed = evaluate_split_candidate(pctx, &cp_after, lm, sn, en, scratch);
    let was_split = proposed.is_some();
    if let Some(prop) = proposed {
        proposals.push(prop);
    }
    // Demote straight cubics to Line to reclaim SVG bytes.
    if pctx.stage.allow_topology_ops
        && !was_split
        && params.enable_cubic_demotion
        && max_handle_chord_dist(&cp_after) <= params.cubic_demote_chord_tol
    {
        *seg = EdgePrimitive::Line {
            start_node: sn,
            end_node: en,
        };
    }
    scratch.band = band;
}

pub(super) fn resolve_effective_faces(
    edge: &SharedEdge,
    face_parent: &[i32],
) -> Option<(i32, i32)> {
    if !edge.is_border && edge.left_face >= 0 && edge.right_face >= 0 {
        return Some((edge.left_face, edge.right_face));
    }
    if !edge.is_closed_loop {
        return None;
    }
    match (edge.left_face, edge.right_face) {
        (l, r) if l < 0 && r >= 0 => {
            let parent = face_parent.get(r as usize).copied().unwrap_or(-1);
            (parent >= 0).then_some((parent, r))
        }
        (l, r) if r < 0 && l >= 0 => {
            let parent = face_parent.get(l as usize).copied().unwrap_or(-1);
            (parent >= 0).then_some((l, parent))
        }
        _ => None,
    }
}

fn process_edge_pass(
    edge_idx: usize,
    edge: &mut SharedEdge,
    nodes: &[Node],
    stage: EdgeStageCtx<'_>,
    scratch: &mut SplatScratch,
) -> EdgePassOutput {
    let mut out = EdgePassOutput {
        proposals: Vec::new(),
        color_term: None,
    };
    let Some((eff_left, eff_right)) = resolve_effective_faces(edge, stage.face_parent) else {
        return out;
    };
    let (lf, rf) = (eff_left as usize, eff_right as usize);
    let (Some(&cl_ok), Some(&cr_ok)) = (stage.face_oklab.get(lf), stage.face_oklab.get(rf)) else {
        return out;
    };
    let contrast = EdgeContrast::from_faces(cl_ok, cr_ok);
    if contrast.d_ok_sq < stage.params.min_delta_e * stage.params.min_delta_e {
        return out;
    }

    let init_tau = if stage.is_aa {
        stage.params.init_tau_aa
    } else {
        stage.params.init_tau_photo
    };
    let band_inp = BandInput {
        src_img: stage.src_img,
        seg_map: stage.seg_map,
        left_face: eff_left,
        right_face: eff_right,
        contrast,
        is_aa: stage.is_aa,
        params: stage.params,
    };
    let mut color_term = stage
        .collect_color_terms
        .then(|| EdgeColorTerm::new(lf, rf));

    for (prim_idx, seg) in edge.fitted_segments.iter_mut().enumerate() {
        let pctx = PrimCtx {
            stage,
            edge_idx,
            prim_idx,
            band_inp,
            init_tau,
        };
        match seg {
            EdgePrimitive::Line { .. } => {
                handle_line_prim(pctx, nodes, seg, &mut color_term, scratch);
            }
            EdgePrimitive::Cubic { .. } => {
                handle_cubic_prim(pctx, seg, &mut color_term, &mut out.proposals, scratch);
            }
        }
    }
    out.color_term = color_term;
    out
}

pub(super) fn run_edge_stage(
    graph: &mut VectorGraph,
    stage: EdgeStageCtx<'_>,
) -> (Vec<SplitProposal>, Vec<EdgeColorTerm>) {
    let nodes = &graph.nodes;
    let outputs: Vec<EdgePassOutput> = if stage.use_par {
        graph
            .edges
            .par_iter_mut()
            .enumerate()
            .map_init(SplatScratch::default, |scratch, (ei, edge)| {
                process_edge_pass(ei, edge, nodes, stage, scratch)
            })
            .collect()
    } else {
        let mut scratch = SplatScratch::default();
        graph
            .edges
            .iter_mut()
            .enumerate()
            .map(|(ei, edge)| process_edge_pass(ei, edge, nodes, stage, &mut scratch))
            .collect()
    };

    let mut proposals = Vec::new();
    let mut color_terms = Vec::new();
    for mut o in outputs {
        proposals.append(&mut o.proposals);
        if let Some(ct) = o.color_term {
            color_terms.push(ct);
        }
    }
    (proposals, color_terms)
}

pub(super) fn apply_split_proposals(graph: &mut VectorGraph, mut proposals: Vec<SplitProposal>) {
    if proposals.is_empty() {
        return;
    }
    let max_splits = (graph.edges.len() / 2).max(32);
    proposals.sort_by(|a, b| {
        b.excess_mse
            .total_cmp(&a.excess_mse)
            .then_with(|| a.edge_idx.cmp(&b.edge_idx))
            .then_with(|| a.prim_idx.cmp(&b.prim_idx))
    });
    proposals.truncate(max_splits);

    // Apply per edge in reverse prim_idx order so earlier indices stay valid.
    proposals.sort_by(|a, b| {
        a.edge_idx
            .cmp(&b.edge_idx)
            .then_with(|| b.prim_idx.cmp(&a.prim_idx))
    });
    for prop in proposals {
        let mid_id = NodeId(graph.nodes.len() as u32);
        let mut nd = Node::new();
        nd.pos = prop.mid_pos;
        nd.init_pos = prop.mid_pos;
        nd.node_type = 0;
        graph.nodes.push(nd);

        let segs = &mut graph.edges[prop.edge_idx].fitted_segments;
        if prop.prim_idx < segs.len() {
            segs[prop.prim_idx] = EdgePrimitive::Cubic {
                curve: prop.left,
                start_node: prop.start_node,
                end_node: mid_id,
            };
            segs.insert(
                prop.prim_idx + 1,
                EdgePrimitive::Cubic {
                    curve: prop.right,
                    start_node: mid_id,
                    end_node: prop.end_node,
                },
            );
        }
    }
}
