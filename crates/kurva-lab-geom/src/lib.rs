//! Boundary tracing, contour smoothing, and cubic Bezier fitting for `kurva-lab`.

pub mod bezier_fitter;
pub mod boundary_tracer;
pub mod contour_smoother;

pub use bezier_fitter::fit_contours;
pub use boundary_tracer::trace_boundaries;
pub use contour_smoother::{dot_gg, find_displacement_potential, node_displacement_sq};
