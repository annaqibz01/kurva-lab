//! Core primitives, math, linear algebra, presets, settings, and domain types for `kurva-lab`.

pub mod linalg;
pub mod math;
pub mod presets;
pub mod settings;
pub mod simd;
pub mod types;

pub use linalg::{CubicBezier2, QuadBezier2, solve_linear_system};
pub use math::{
    Array2, Color4, INV_255_F32, INV_255_F64, Vec2, VmColor, VmPrng, my_prng_vm, my_prng_vm_state,
    reset_my_prng_vm,
};
pub use presets::{EP_PRESETS, PresetParams};
pub use settings::*;
pub use types::*;
