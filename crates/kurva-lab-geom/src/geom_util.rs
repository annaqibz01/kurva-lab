//! Shared crate-internal geometry utilities.

use kurva_lab_core::Vec2;

/// Clamps `pos` to stay within a circle of radius `max_disp` centered at `anchor`.
#[inline]
pub(crate) fn clamp_radial(pos: Vec2<f64>, anchor: Vec2<f64>, max_disp: f64) -> Vec2<f64> {
    let dx = pos.x - anchor.x;
    let dy = pos.y - anchor.y;
    let d2 = dx * dx + dy * dy;
    let md2 = max_disp * max_disp;
    if d2 > md2 && d2 > 1e-18 {
        let s = max_disp / d2.sqrt();
        Vec2::new(anchor.x + dx * s, anchor.y + dy * s)
    } else {
        pos
    }
}
