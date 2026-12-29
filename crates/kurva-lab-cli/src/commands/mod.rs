//! Subcommand implementations for `kurva-lab-cli`.

pub mod profile;
pub mod run;
pub mod score;

use kurva_lab_engine::{EngineMode, VectorEngine};

pub(crate) fn parse_engine_mode(val: Option<&String>) -> EngineMode {
    match val.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("v1") | Some("v1.1") | Some("legacy") => EngineMode::LegacyV1_1,
        Some("v2") | Some("graph") => EngineMode::VectorGraphV2,
        _ => {
            eprintln!("--engine requires v1|v2");
            std::process::exit(1);
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct StrokeFlags {
    pub no_stack: bool,
    pub with_stroke: bool,
    pub no_stroke: bool,
    pub stroke_width_override: Option<f64>,
}

pub(crate) fn apply_exporter_flags(eng: &mut VectorEngine, mode: EngineMode, flags: StrokeFlags) {
    if mode == EngineMode::VectorGraphV2 {
        eng.exporter_settings.use_z_order_stacking = !flags.no_stack;
        if flags.no_stroke {
            eng.exporter_settings.shape_stroking_mode = 1;
        } else {
            eng.exporter_settings.shape_stroking_mode = 0;
            eng.exporter_settings.stroke_round_join = true;
            // `0.0` triggers resolution-adaptive stroke width in `export_svg`.
            eng.exporter_settings.stroke_width = flags.stroke_width_override.unwrap_or(0.0);
        }
    } else if flags.with_stroke {
        eng.exporter_settings.shape_stroking_mode = 0;
        if let Some(sw) = flags.stroke_width_override {
            eng.exporter_settings.stroke_width = sw;
        }
    }
}
