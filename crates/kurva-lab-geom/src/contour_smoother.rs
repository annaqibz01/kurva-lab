//! Contour smoothing energy & CG dot-product helpers matching `contour_smoother.cpp`.
//!
//! Preserves:
//! - `mt == 0` potential order: `my * my + mx * mx`.
//! - `dot_gg`: straight sequential summation (no compensated summation).

use kurva_lab_core::VectorImage;

/// Exact sequential dot product `sum(g[i] * g[i])` matching `Optimizer::dotGG()`.
#[inline]
pub fn dot_gg(grad: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &g in grad {
        s += g * g;
    }
    s
}

/// Exact `mt == 0` contour-smoothing potential: `my * my + mx * mx`.
#[inline]
pub fn node_displacement_sq(x: f64, y: f64, init_x: f64, init_y: f64) -> f64 {
    let mx = x - init_x;
    let my = y - init_y;
    my * my + mx * mx
}

/// Computes total prior displacement energy across all nodes (`mt == 0` ordering).
pub fn find_displacement_potential(vi: &VectorImage, prior_weight: f64) -> f64 {
    let mut total = 0.0_f64;
    for node in &vi.nodes {
        total += node_displacement_sq(node.pos.x, node.pos.y, node.init_pos.x, node.init_pos.y);
    }
    total * prior_weight
}
