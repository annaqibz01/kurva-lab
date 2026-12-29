//! `profile` CLI subcommand measuring per-stage wall times.

use std::path::Path;

use kurva_lab_core::VmColor;
use kurva_lab_engine::{EngineMode, VectorEngine};

use crate::io::read_bgra_with_header;

use super::parse_engine_mode;

fn synthetic_aa_bgra(w: usize, h: usize) -> Vec<u8> {
    let mut bgra = Vec::with_capacity(w * h * 4);
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
    let (r1, r2) = (w as f32 * 0.36, w as f32 * 0.18);
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
            let d = (dx * dx + dy * dy).sqrt();
            let t1 = (r1 - d + 0.5).clamp(0.0, 1.0);
            let t2 = (r2 - d + 0.5).clamp(0.0, 1.0);
            let mut c = [245.0_f32, 245.0, 245.0];
            let fg1 = [210.0_f32, 95.0, 30.0];
            let fg2 = [40.0_f32, 180.0, 245.0];
            for k in 0..3 {
                c[k] = c[k] * (1.0 - t1) + fg1[k] * t1;
                c[k] = c[k] * (1.0 - t2) + fg2[k] * t2;
            }
            bgra.push(c[0].round() as u8);
            bgra.push(c[1].round() as u8);
            bgra.push(c[2].round() as u8);
            bgra.push(255);
        }
    }
    bgra
}

pub fn run_profile(args: &[String]) {
    let mut engine_mode = EngineMode::VectorGraphV2;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--engine" {
            i += 1;
            engine_mode = parse_engine_mode(args.get(i));
        }
        i += 1;
    }

    let ref_inputs = Path::new(".refs/vector-machine-re/wine_test/inputs");
    type ProfileSpec<'a> = (&'a str, &'a str, bool, usize, bool, usize, bool, bool);
    let fixtures: [ProfileSpec<'_>; 6] = [
        (
            "logo_sharp",
            "logo_sharp.bgra",
            true,
            4,
            false,
            2,
            false,
            false,
        ),
        (
            "transparent",
            "transparent.bgra",
            false,
            0,
            false,
            2,
            false,
            false,
        ),
        (
            "transparent_flat",
            "transparent.bgra",
            false,
            0,
            false,
            2,
            false,
            true,
        ),
        (
            "tiny_edge",
            "tiny_edge.bgra",
            false,
            0,
            false,
            2,
            false,
            false,
        ),
        ("logo_aa", "logo_aa.bgra", true, 3, true, 4, true, false),
        (
            "photo_grad",
            "photo_grad.bgra",
            false,
            0,
            false,
            7,
            true,
            false,
        ),
    ];
    for (name, file, fixed, k, aa, preset, cls_prng, flat) in fixtures {
        let p = ref_inputs.join(file);
        if !p.exists() {
            continue;
        }
        let Some((w, h, bgra)) = read_bgra_with_header(&p) else {
            continue;
        };
        let mut eng = VectorEngine {
            engine_mode,
            ..Default::default()
        };
        eng.load_bgra(&bgra, w, h);
        if flat {
            eng.settings.transparency_mode = 2;
            eng.settings.background_color = VmColor::new(1.0, 1.0, 1.0, 1.0);
        }
        let tm = eng.run_pipeline_with_preset_profiled(fixed, k, aa, preset, cls_prng);
        println!("{name:16} ({w}x{h}): {}", tm.format_line());
    }
    for sz in [512usize, 1024] {
        let bgra = synthetic_aa_bgra(sz, sz);
        let mut eng = VectorEngine {
            engine_mode,
            ..Default::default()
        };
        eng.load_bgra(&bgra, sz, sz);
        let tm = eng.run_pipeline_with_preset_profiled(true, 3, true, 4, true);
        let label = format!("synth_aa_{sz}");
        println!("{label:16} ({sz}x{sz}): {}", tm.format_line());
    }
}
