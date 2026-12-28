//! Boundary tracing, contour smoothing, and cubic Bezier fitting for `kurva-lab`.

pub mod bezier_fitter;
pub mod boundary_tracer;
pub mod contour_smoother;

pub use bezier_fitter::{BezierFitterParams, fit_contours, fit_contours_ex};
pub use boundary_tracer::{trace_boundaries, trace_boundaries_ex};
pub use contour_smoother::{
    ContourSmootherParams, dot_gg, find_displacement_potential, is_probably_punctured_node,
    node_displacement_sq, smooth_contours,
};
