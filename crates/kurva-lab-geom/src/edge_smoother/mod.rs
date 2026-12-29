//! Deduplicated per-edge CG contour smoother with fold-over / area-inversion guard.
//!
//! Evaluates curvature/angular priors **once per undirected [`kurva_lab_core::SharedEdge`]**
//! instead of scanning both adjacent faces, and protects non-degenerate faces from area
//! inversion during line search.

mod cg;
mod corners;
mod priors;
mod taubin;

#[cfg(test)]
mod tests;

use kurva_lab_core::{Array2, Color4, Palette, PixelMap, VectorGraph, VectorImage};

use crate::contour_smoother::ContourSmootherParams;
use crate::exact_gm::ExactGmEngine;
use crate::graph_builder::sync_nodes_to_vector_image;

use cg::{CgBuffers, CgPhaseCtx, run_cg_phase_graph};
use corners::puncture_corners_graph;
use priors::GmCtx;
pub use taubin::{TaubinParams, taubin_smooth_graph};

/// Non-AA per-edge contour smoother operating directly on [`VectorGraph`].
pub fn smooth_graph(graph: &mut VectorGraph, vi: &mut VectorImage, params: &ContourSmootherParams) {
    for nd in &mut graph.nodes {
        nd.pos = nd.init_pos;
    }
    smooth_graph_inner(graph, vi, params, None);
}

/// AA-capable per-edge contour smoother operating directly on [`VectorGraph`].
pub fn smooth_graph_aa(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    params: &ContourSmootherParams,
    src: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    pal: &Palette,
) {
    // Reuse AA sub-pixel initialization on `vi`, then copy initialized positions to `graph`.
    let mut init_params = params.clone();
    init_params.is_enabled = [0, 0, 0];
    crate::contour_smoother::smooth_contours_aa(
        vi,
        &graph.face_pixel_counts,
        &init_params,
        src,
        seg_map,
        pal,
    );
    for (dst, src_nd) in graph.nodes.iter_mut().zip(vi.nodes.iter()) {
        dst.pos = src_nd.pos;
    }
    let mut gm = ExactGmEngine::new();
    let mut ctx = GmCtx {
        gm: &mut gm,
        src,
        seg_map,
    };
    smooth_graph_inner(graph, vi, params, Some(&mut ctx));
}

pub(super) fn sync_state_to_graph(graph: &mut VectorGraph, state: &mut [f64]) {
    let w = graph.width as f64;
    let h = graph.height as f64;
    for (i, nd) in graph.nodes.iter_mut().enumerate() {
        nd.pos.x = state[i * 2];
        nd.pos.y = state[i * 2 + 1];
        if nd.init_pos.x <= 0.0 {
            nd.pos.x = 0.0;
        } else if nd.init_pos.x >= w {
            nd.pos.x = w;
        }
        if nd.init_pos.y <= 0.0 {
            nd.pos.y = 0.0;
        } else if nd.init_pos.y >= h {
            nd.pos.y = h;
        }
        if (nd.flags & 0x04) != 0 {
            nd.pos.x = nd.pos.x.clamp(0.01, w - 0.01);
            nd.pos.y = nd.pos.y.clamp(0.01, h - 0.01);
        }
        state[i * 2] = nd.pos.x;
        state[i * 2 + 1] = nd.pos.y;
    }
}

/// Computes signed areas for all faces in a **single pass** over `graph.edges`.
pub(crate) fn compute_all_face_areas_fast(graph: &VectorGraph, out: &mut [f64]) {
    out.fill(0.0);
    for edge in &graph.edges {
        let m = edge.nodes.len();
        if m < 2 {
            continue;
        }
        let mut edge_sum = 0.0_f64;
        for k in 0..(m - 1) {
            let p0 = graph.nodes[edge.nodes[k].0 as usize].pos;
            let p1 = graph.nodes[edge.nodes[k + 1].0 as usize].pos;
            edge_sum += p0.x * p1.y - p1.x * p0.y;
        }
        if edge.right_face >= 0 && (edge.right_face as usize) < out.len() {
            out[edge.right_face as usize] += edge_sum;
        }
        if edge.left_face >= 0 && (edge.left_face as usize) < out.len() {
            out[edge.left_face as usize] -= edge_sum;
        }
    }
    for a in out.iter_mut() {
        *a *= 0.5;
    }
}

/// Returns `true` if any face with `|initial_area| >= 0.5` flipped sign (inverted).
pub(super) fn has_area_inversion_fast(
    graph: &VectorGraph,
    init_areas: &[f64],
    area_buf: &mut [f64],
) -> bool {
    compute_all_face_areas_fast(graph, area_buf);
    for (&a0, &a1) in init_areas.iter().zip(area_buf.iter()) {
        if a0.abs() >= 0.5 && a1 * a0 <= 0.0 {
            return true;
        }
    }
    false
}

fn smooth_graph_inner(
    graph: &mut VectorGraph,
    vi: &mut VectorImage,
    params: &ContourSmootherParams,
    mut gm_ctx: Option<&mut GmCtx<'_>>,
) {
    let n_nodes = graph.nodes.len();
    if n_nodes < 1 {
        return;
    }
    let n_faces = graph.face_loops.len();
    let mut init_areas = vec![0.0_f64; n_faces];
    compute_all_face_areas_fast(graph, &mut init_areas);
    let mut area_buf = vec![0.0_f64; n_faces];

    let mut state = vec![0.0_f64; n_nodes * 2];
    let mut grad = vec![0.0_f64; n_nodes * 2];
    let mut dir = vec![0.0_f64; n_nodes * 2];
    let mut backup = vec![0.0_f64; n_nodes * 2];

    for (i, nd) in graph.nodes.iter_mut().enumerate() {
        nd.state_offset = (i * 2) as i32;
        state[i * 2] = nd.pos.x;
        state[i * 2 + 1] = nd.pos.y;
    }

    for phase in 0..3 {
        if params.is_enabled[phase] == 0 {
            continue;
        }
        let ctx = CgPhaseCtx {
            params,
            phase,
            opt: &params.phases[phase],
        };
        let mut buf = CgBuffers {
            init_areas: &init_areas,
            area_buf: &mut area_buf,
            state: &mut state,
            grad: &mut grad,
            dir: &mut dir,
            backup: &mut backup,
        };
        run_cg_phase_graph(graph, vi, ctx, &mut buf, gm_ctx.as_deref_mut());
        if params.do_puncture_corners[phase] != 0 {
            puncture_corners_graph(graph);
        }
    }

    taubin_smooth_graph(
        graph,
        &init_areas,
        &mut area_buf,
        &TaubinParams::for_canvas(graph.width, graph.height),
    );
    sync_nodes_to_vector_image(graph, vi);
}
