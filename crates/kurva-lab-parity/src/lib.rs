//! Scoring, topology validation, and visual fidelity metrics anchored against the frozen `v1.1` baseline.

pub mod scorer;

pub use scorer::{
    FixtureMetrics, ScoreBreakdown, ScoreVerdict, TopologyReport, VisualMetrics, check_topology,
    compute_visual_metrics, score_against_baseline,
};
