//! CLI entry point for running `kurva-lab` experiments and byte-for-byte parity checks.

use std::fs;
use std::path::Path;

use kurva_lab_engine::VectorEngine;
use kurva_lab_parity::{ParityResult, compare_bytes};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("parity") {
        run_parity_check();
        return;
    }
    println!("kurva-lab ready (use `kurva-lab parity` to check golden baselines)");
}

fn run_parity_check() {
    let ref_root = Path::new(".refs/vector-machine-re/wine_test");
    if !ref_root.exists() {
        eprintln!("missing reference directory: {}", ref_root.display());
        std::process::exit(1);
    }

    let cases: [(&str, usize, usize, &str, bool, usize, bool); 5] = [
        ("logo_sharp.bgra", 128, 128, "sharp_all.svg", true, 4, false),
        ("logo_aa.bgra", 128, 128, "aa.svg", true, 2, true),
        (
            "transparent.bgra",
            64,
            64,
            "transparent.svg",
            true,
            2,
            false,
        ),
        ("tiny_edge.bgra", 32, 32, "tiny_edge.svg", true, 2, false),
        (
            "photo_grad.bgra",
            128,
            128,
            "photo_grad.svg",
            false,
            0,
            true,
        ),
    ];

    let mut passed = 0usize;
    for (input_name, w, h, expected_name, fixed, k, is_aa) in cases {
        let in_path = ref_root.join("inputs").join(input_name);
        let exp_path = ref_root.join("out").join(expected_name);
        let Ok(raw) = fs::read(&in_path) else {
            eprintln!("SKIP {expected_name}: cannot read {}", in_path.display());
            continue;
        };
        let Ok(expected) = fs::read(&exp_path) else {
            eprintln!("SKIP {expected_name}: cannot read {}", exp_path.display());
            continue;
        };
        // Normalize CRLF -> LF for SVG text parity comparison.
        let expected_lf: Vec<u8> = expected.into_iter().filter(|&b| b != b'\r').collect();

        if raw.len() < w * h * 4 {
            eprintln!("SKIP {expected_name}: unexpected size {}", raw.len());
            continue;
        }
        let mut engine = VectorEngine::default();
        engine.load_bgra(&raw[..w * h * 4], w, h);
        engine.run_pipeline(fixed, k, is_aa);
        let actual = engine.export_svg_string();
        match compare_bytes(&expected_lf, actual.as_bytes()) {
            ParityResult::ExactMatch { len } => {
                println!("PASS {expected_name} ({len} B)");
                passed += 1;
            }
            ParityResult::Mismatch {
                first_diff_offset,
                expected_len,
                actual_len,
                ..
            } => {
                println!(
                    "DIFF {expected_name}: first_diff={first_diff_offset} exp={expected_len}B act={actual_len}B"
                );
            }
        }
    }
    println!("parity summary: {passed}/{} exact SVG matches", cases.len());
}
