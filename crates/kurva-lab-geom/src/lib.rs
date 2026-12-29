//! Boundary tracing, contour smoothing, and cubic Bezier fitting for `kurva-lab`.

pub mod bezier_fitter;
pub mod bezier_splat;
pub mod boundary_tracer;
pub mod contour_smoother;
pub mod corner_features;
pub mod edge_fitter;
pub mod edge_smoother;
pub mod exact_gm;
pub(crate) mod geom_util;
pub mod gradient_fit;
pub mod graph_builder;

pub use bezier_fitter::{BezierFitterParams, fit_contours, fit_contours_ex};
pub use bezier_splat::{
    BezierSplatParams, refine_graph_bezier_splat, refine_graph_bezier_splat_v2,
};
pub use boundary_tracer::{trace_boundaries, trace_boundaries_ex};
pub use contour_smoother::{
    ContourSmootherParams, dot_gg, find_displacement_potential, is_probably_punctured_node,
    node_displacement_sq, smooth_contours, smooth_contours_aa,
};
pub use corner_features::{CornerFeaturesV2, extract_corner_features_v2, is_sharp_corner_v2};
pub use edge_fitter::{fit_graph_edges, fit_graph_edges_adaptive};
pub use edge_smoother::{TaubinParams, smooth_graph, smooth_graph_aa};
pub use exact_gm::ExactGmEngine;
pub use gradient_fit::fit_region_gradients;
pub use graph_builder::{
    build_vector_graph, materialize_to_vector_image, split_graph_at_corners,
    sync_nodes_to_vector_image, sync_positions_to_vector_image,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_displacement_match_expected() {
        assert_eq!(dot_gg(&[3.0, 4.0]), 25.0);
        assert_eq!(node_displacement_sq(1.0, 2.0, 4.0, 6.0), 25.0);
    }
}
