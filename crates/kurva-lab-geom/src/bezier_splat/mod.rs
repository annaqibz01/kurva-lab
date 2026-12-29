//! Sparse Planar Hybrid Shared-Edge Local Bezier Splatting v2 for `VectorGraph v2`.
//!
//! Pure-CPU differentiable vector-graphics refinement operating once per unique
//! [`kurva_lab_core::SharedEdge`] with watertight topology (`100.0`).
//!
//! Key stages:
//! - **Phase 1**: Lazy per-band color conversion (no `W*H` allocation), Rank-1
//!   Oklab coverage projection, Cauchy IRLS outlier rejection, anisotropic pixel
//!   footprint `w(theta)`, warm-started analytic Newton closest point, selective
//!   mixed-pixel edge gating, and `5x5` Levenberg-Marquardt over `(cp[1], cp[2], tau)`
//!   backed by AVX2 `f32x8` accumulation (`simd::splat_accum_5x5`).
//! - **Phase 2**: `Line <-> Cubic` promotion/demotion, budget-capped De Casteljau
//!   subdivision with deferred deterministic `NodeId` allocation, internal seam
//!   `G1` tangent coupling, and global alternating color solve (continuous-tone only,
//!   alpha-safe).
//! - **Phase 3**: Parallel-proposal / deterministic-commit sub-pixel junction
//!   relaxation with incident-face signed-area inversion guard.

mod band;
mod color_solve;
mod edge_pass;
mod math;
mod merge_pass;
mod schneider;
mod seam_junc;
mod solver;

#[cfg(test)]
mod tests;

use kurva_lab_core::{Array2, Color4, PixelMap, VectorGraph, oklab};

use crate::edge_smoother::compute_all_face_areas_fast;

use color_solve::solve_global_region_colors;
use edge_pass::{EdgeStageCtx, apply_split_proposals, run_edge_stage};
use seam_junc::{JunctionCtx, SeamCtx, relax_internal_seams_g1, relax_junctions};

/// Configuration for [`refine_graph_bezier_splat_v2`].
#[derive(Debug, Clone, Copy)]
pub struct BezierSplatParams {
    // Phase 1: LM + anisotropic learnable tau + IRLS + selective gating
    pub band_radius: f64,
    pub init_tau_aa: f64,
    pub init_tau_photo: f64,
    pub min_tau: f64,
    pub max_tau: f64,
    pub max_lm_iters: usize,
    pub max_disp: f64,
    pub reg_weight: f64,
    pub tau_reg_weight: f64,
    pub min_delta_e: f32,
    pub min_chord_len: f64,
    pub min_mixed_frac: f32,
    pub cauchy_sigma: f32,
    pub stop_step_px: f64,

    // Phase 2: Adaptive topology, seam G1, and joint color solve
    pub enable_line_promotion: bool,
    pub line_promote_min_len: f64,
    pub line_promote_rms_thresh: f64,
    pub enable_cubic_demotion: bool,
    pub cubic_demote_chord_tol: f64,
    pub enable_de_casteljau_split: bool,
    pub split_min_chord: f64,
    pub split_rms_thresh: f64,
    pub split_min_rel_gain: f64,
    pub enable_seam_g1: bool,
    pub seam_max_disp: f64,
    pub enable_joint_color: bool,
    pub color_solve_rounds: usize,

    // Phase 3: Sub-pixel junction relaxation
    pub enable_junction_relax: bool,
    pub junction_max_disp: f64,

    // Phase 3 differentiators: MDL curve selection & analytic box-filter seam G1 coverage
    pub use_mdl_decisions: bool,
    pub mdl_lambda: f64,
    pub use_box_filter_seam_g1: bool,

    // Phase 7: watertight G1 cubic-pair merging pass (inverse of De Casteljau split)
    pub enable_cubic_merge: bool,
    pub cubic_merge_cos_min: f64,
    pub cubic_merge_max_err_px: f64,

    // Phase 8: strict G1 tangent lock across smooth non-corner cubic junctions
    pub enable_strict_g1: bool,
    pub strict_g1_cos_min: f64,

    // Phase 9: top-down corner-to-corner Schneider recursive cubic fitting (is_aa)
    pub enable_topdown_schneider: bool,
    pub schneider_tol_ratio: f64,
    pub schneider_min_tol_px: f64,
    pub schneider_max_tol_px: f64,
    pub schneider_corner_cos_min: f64,

    // Phase 10: sample fairing, wide-window tangents & global G2 clamped cubic spline (is_aa)
    pub schneider_fair_iters: usize,
    pub schneider_tangent_window: usize,
    pub enable_global_g2: bool,
}

impl Default for BezierSplatParams {
    fn default() -> Self {
        Self {
            band_radius: 2.0,
            init_tau_aa: 1.50,
            init_tau_photo: 1.80,
            min_tau: 0.85,
            max_tau: 2.80,
            max_lm_iters: 6,
            max_disp: 1.25,
            reg_weight: 0.04,
            tau_reg_weight: 0.01,
            min_delta_e: 0.018,
            min_chord_len: 2.5,
            min_mixed_frac: 0.04,
            cauchy_sigma: 0.08,
            stop_step_px: 0.005,

            enable_line_promotion: true,
            line_promote_min_len: 4.5,
            line_promote_rms_thresh: 0.22,
            enable_cubic_demotion: true,
            cubic_demote_chord_tol: 0.03,
            enable_de_casteljau_split: true,
            split_min_chord: 9.0,
            split_rms_thresh: 0.22,
            split_min_rel_gain: 0.25,
            // Enabled by default via analytic box-filter coverage proxy (logo_aa: 30.37 dB vs 30.38 dB
            // off; eliminates the -0.18..-0.92 dB regression seen with the old smoothstep proxy).
            enable_seam_g1: true,
            seam_max_disp: 0.50,
            enable_joint_color: true,
            color_solve_rounds: 2,

            enable_junction_relax: true,
            junction_max_disp: 0.55,

            use_mdl_decisions: true,
            mdl_lambda: 0.5,
            use_box_filter_seam_g1: true,

            enable_cubic_merge: true,
            cubic_merge_cos_min: 0.94,
            cubic_merge_max_err_px: 0.35,

            enable_strict_g1: true,
            strict_g1_cos_min: 0.9063, // cos(25°)

            enable_topdown_schneider: true,
            schneider_tol_ratio: 0.0004,
            schneider_min_tol_px: 0.35,
            schneider_max_tol_px: 1.00,
            schneider_corner_cos_min: 0.8660, // cos(30°)

            schneider_fair_iters: 6,
            schneider_tangent_window: 4,
            enable_global_g2: true,
        }
    }
}

/// Runs Sparse Planar Hybrid Shared-Edge Local Bezier Splatting v2 on `graph`.
pub fn refine_graph_bezier_splat_v2(
    graph: &mut VectorGraph,
    src_img: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    region_colors: &mut [Color4<u8>],
    is_aa: bool,
    use_fixed_palette: bool,
    params: &BezierSplatParams,
) {
    let n_px = src_img.width() * src_img.height();
    if n_px == 0 || graph.edges.is_empty() || region_colors.is_empty() {
        return;
    }

    let orig_oklab: Vec<[f32; 4]> = region_colors
        .iter()
        .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
        .collect();
    let mut face_oklab = orig_oklab.clone();
    let run_color =
        params.enable_joint_color && !use_fixed_palette && params.color_solve_rounds > 0;
    let use_par = graph.edges.len() >= 16 && n_px >= 16_384;

    let face_parent = graph.face_parent.clone();
    // Phase 1 + Phase 2a: 5x5 LM splat + Line<->Cubic + De Casteljau split proposals.
    let (proposals, color_terms) = run_edge_stage(
        graph,
        EdgeStageCtx {
            src_img,
            seg_map,
            face_oklab: &face_oklab,
            face_parent: &face_parent,
            is_aa,
            allow_topology_ops: true,
            collect_color_terms: run_color,
            max_lm_iters: params.max_lm_iters,
            use_par,
            params,
        },
    );
    apply_split_proposals(graph, proposals);

    // Phase 2b: Pixel-gated internal seam G1 tangent smoothing (AA only, gentle kinks).
    relax_internal_seams_g1(
        graph,
        SeamCtx {
            src_img,
            seg_map,
            face_oklab: &face_oklab,
            face_parent: &face_parent,
            is_aa,
            params,
        },
    );

    // Phase 3: Sub-pixel junction relaxation with incident-face area guard.
    if params.enable_junction_relax {
        let mut init_areas = vec![0.0_f64; graph.face_loops.len()];
        compute_all_face_areas_fast(graph, &mut init_areas);
        relax_junctions(
            graph,
            JunctionCtx {
                src_img,
                seg_map,
                face_oklab: &face_oklab,
                init_areas: &init_areas,
                is_aa,
                params,
            },
        );
    }

    // Phase 2c: Global alternating color solve (continuous-tone / non-fixed palette only).
    if run_color {
        let mut cur_terms = color_terms;
        for round in 0..params.color_solve_rounds {
            let max_de = solve_global_region_colors(
                src_img,
                seg_map,
                region_colors,
                &orig_oklab,
                &cur_terms,
            );
            if max_de <= 0.005 || round + 1 >= params.color_solve_rounds {
                break;
            }
            face_oklab = region_colors
                .iter()
                .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
                .collect();
            let (_, next_terms) = run_edge_stage(
                graph,
                EdgeStageCtx {
                    src_img,
                    seg_map,
                    face_oklab: &face_oklab,
                    face_parent: &face_parent,
                    is_aa,
                    allow_topology_ops: false,
                    collect_color_terms: true,
                    max_lm_iters: 3,
                    use_par,
                    params,
                },
            );
            cur_terms = next_terms;
        }
    }

    // Phase 4: Top-down corner-to-corner Schneider refit + strict G1 on AA curves;
    // keep conservative pairwise merging for sharp binary & continuous-tone photo edges.
    if is_aa && params.enable_topdown_schneider {
        schneider::refit_corner_to_corner_graph(graph, params);
        merge_pass::enforce_strict_g1_graph(graph, params);
    } else {
        merge_pass::merge_smooth_cubics_graph(graph, params);
        if is_aa {
            merge_pass::enforce_strict_g1_graph(graph, params);
        }
    }
}

/// Backward-compatible wrapper preserving the v1 signature (geometry-only refinement).
pub fn refine_graph_bezier_splat(
    graph: &mut VectorGraph,
    src_img: &Array2<Color4<u8>>,
    region_colors: &[Color4<u8>],
    params: &BezierSplatParams,
) {
    let mut colors = region_colors.to_vec();
    let empty_seg = PixelMap::default();
    refine_graph_bezier_splat_v2(graph, src_img, &empty_seg, &mut colors, true, true, params);
}
