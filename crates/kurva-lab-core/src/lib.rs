//! Core primitives, math, linear algebra, presets, settings, and domain types for `kurva-lab`.

pub mod graph;
pub mod linalg;
pub mod math;
pub mod oklab;
pub mod presets;
pub mod presets_v2;
pub mod settings;
pub mod simd;
pub mod types;

pub use graph::{
    EdgeId, EdgePrimitive, FaceLoop, GraphTopologyReport, HalfEdge, HalfEdgeId, NodeId, SharedEdge,
    VectorGraph,
};
pub use linalg::{CubicBezier2, QuadBezier2, solve_linear_system};
pub use math::{
    Array2, Color4, INV_255_F32, INV_255_F64, Vec2, VmColor, VmPrng, my_prng_vm, my_prng_vm_state,
    reset_my_prng_vm,
};
pub use presets::{EP_PRESETS, PresetParams};
pub use presets_v2::{
    BezierFitCfgV2, ImageContextV2, PaletteCfgV2, PixelSegCfgV2, PresetV2, SmoothCfgV2,
    SubPixelCfgV2, derive_adaptive_params, detail_knob_from_code,
};
pub use settings::*;
pub use types::*;
