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

fn read_bgra_with_header(path: &Path) -> Option<(usize, usize, Vec<u8>)> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 8 {
        return None;
    }
    let w = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let h = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if w <= 0 || h <= 0 {
        return None;
    }
    let expected = (w as usize) * (h as usize) * 4;
    if bytes.len() < 8 + expected {
        return None;
    }
    Some((w as usize, h as usize, bytes[8..8 + expected].to_vec()))
}

fn run_parity_check() {
    let ref_root = Path::new(".refs/vector-machine-re/wine_test");
    if !ref_root.exists() {
        eprintln!("missing reference directory: {}", ref_root.display());
        std::process::exit(1);
    }

    let cases: [(&str, &str, bool, usize, bool); 5] = [
        ("logo_sharp.bgra", "sharp_all.svg", false, 0, false),
        ("logo_aa.bgra", "aa.svg", false, 0, true),
        ("transparent.bgra", "transparent.svg", false, 0, false),
        ("tiny_edge.bgra", "tiny_edge.svg", false, 0, false),
        ("photo_grad.bgra", "photo_grad.svg", false, 0, true),
    ];

    let mut passed = 0usize;
    for (input_name, expected_name, fixed, k, is_aa) in cases {
        let in_path = ref_root.join("inputs").join(input_name);
        let exp_path = ref_root.join("out").join(expected_name);
        let Some((w, h, bgra)) = read_bgra_with_header(&in_path) else {
            eprintln!("SKIP {expected_name}: invalid .bgra {}", in_path.display());
            continue;
        };
        let Ok(expected) = fs::read(&exp_path) else {
            eprintln!("SKIP {expected_name}: cannot read {}", exp_path.display());
            continue;
        };
        let expected_lf: Vec<u8> = expected.into_iter().filter(|&b| b != b'\r').collect();

        let mut engine = VectorEngine::default();
        engine.load_bgra(&bgra, w, h);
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
                let lo = first_diff_offset.saturating_sub(12);
                let e_hi = (first_diff_offset + 20).min(expected_len);
                let a_hi = (first_diff_offset + 20).min(actual_len);
                println!(
                    "DIFF {expected_name} ({w}x{h}): off={first_diff_offset} exp={expected_len}B act={actual_len}B\n  exp: {:?}\n  act: {:?}",
                    String::from_utf8_lossy(&expected_lf[lo..e_hi]),
                    String::from_utf8_lossy(&actual.as_bytes()[lo..a_hi])
                );
            }
        }
    }
    println!("parity summary: {passed}/{} exact SVG matches", cases.len());
}
