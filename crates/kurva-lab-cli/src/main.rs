//! CLI entry point for running `kurva-lab` experiments and byte-for-byte parity checks.

use std::fs;
use std::path::Path;

use kurva_lab_core::VmColor;
use kurva_lab_engine::VectorEngine;
use kurva_lab_parity::{ParityResult, compare_bytes};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("parity") => run_parity_check(),
        Some("run") => run_single_image(&args[2..]),
        _ => println!(
            "usage:\n  kurva-lab parity\n  kurva-lab run <input.bgra> <output.svg> <preset_code> [--fixed <k>] [--aa] [--classify-prng]"
        ),
    }
}

fn run_single_image(args: &[String]) {
    if args.len() < 3 {
        eprintln!(
            "usage: kurva-lab run <input.bgra> <output.svg> <preset_code> [--fixed <k>] [--aa] [--classify-prng]"
        );
        std::process::exit(1);
    }
    let in_path = Path::new(&args[0]);
    let out_path = Path::new(&args[1]);
    let preset_code: usize = args[2].parse().unwrap_or_else(|_| {
        eprintln!("invalid preset code: {}", args[2]);
        std::process::exit(1);
    });
    let mut use_fixed = false;
    let mut num_colors = 0usize;
    let mut is_aa = false;
    let mut classify_prng = false;
    let mut with_stroke = false;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--fixed" => {
                use_fixed = true;
                i += 1;
                num_colors = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--fixed requires an integer k");
                    std::process::exit(1);
                });
            }
            "--aa" => is_aa = true,
            "--classify-prng" => classify_prng = true,
            "--stroke" => with_stroke = true,
            other => {
                eprintln!("unknown flag: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let (w, h, bgra) = read_bgra_with_header(in_path).unwrap_or_else(|| {
        eprintln!("failed to read BGRA with header: {}", in_path.display());
        std::process::exit(1);
    });
    let t0 = std::time::Instant::now();
    let mut engine = VectorEngine::default();
    engine.load_bgra(&bgra, w, h);
    if with_stroke {
        engine.exporter_settings.shape_stroking_mode = 0;
    }
    engine.run_pipeline_with_preset(use_fixed, num_colors, is_aa, preset_code, classify_prng);
    let svg = engine.export_svg_string();
    let elapsed = t0.elapsed();
    if let Err(e) = fs::write(out_path, svg.as_bytes()) {
        eprintln!("failed to write {}: {e}", out_path.display());
        std::process::exit(1);
    }
    println!(
        "ok {}x{} preset={} fixed={} k={} aa={} shapes={} nodes={} palette={} svg={}B time={:.2?}",
        w,
        h,
        preset_code,
        use_fixed,
        num_colors,
        is_aa,
        engine.vector_image.regions.len(),
        engine.vector_image.nodes.len(),
        engine.palette.len(),
        svg.len(),
        elapsed
    );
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

fn strip_cr(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().copied().filter(|&b| b != b'\r').collect()
}

fn mask_eps_creation_date(bytes: &[u8]) -> Vec<u8> {
    let s = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(s.len());
    for line in s.split_inclusive('\n') {
        if line.starts_with("%%CreationDate:") {
            out.push_str("%%CreationDate: <MASKED>\n");
        } else {
            out.push_str(line);
        }
    }
    out.into_bytes()
}

fn check_case(name: &str, expected: &[u8], actual: &[u8], passed: &mut usize) {
    match compare_bytes(expected, actual) {
        ParityResult::ExactMatch { len } => {
            println!("PASS {name} ({len} B)");
            *passed += 1;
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
                "DIFF {name}: off={first_diff_offset} exp={expected_len}B act={actual_len}B\n  exp: {:?}\n  act: {:?}",
                String::from_utf8_lossy(&expected[lo..e_hi]),
                String::from_utf8_lossy(&actual[lo..a_hi])
            );
        }
    }
}

fn run_engine(
    ref_root: &Path,
    input_name: &str,
    fixed: bool,
    k: usize,
    is_aa: bool,
    flatten_white: bool,
) -> Option<VectorEngine> {
    let in_path = ref_root.join("inputs").join(input_name);
    let (w, h, bgra) = read_bgra_with_header(&in_path)?;
    let mut engine = VectorEngine::default();
    engine.load_bgra(&bgra, w, h);
    if flatten_white {
        engine.settings.transparency_mode = 2;
        engine.settings.background_color = VmColor::new(1.0, 1.0, 1.0, 1.0);
    }
    engine.run_pipeline(fixed, k, is_aa);
    Some(engine)
}

fn run_parity_check() {
    let ref_root = Path::new(".refs/vector-machine-re/wine_test");
    if !ref_root.exists() {
        eprintln!("missing reference directory: {}", ref_root.display());
        std::process::exit(1);
    }

    let mut passed = 0usize;
    let mut total = 0usize;

    // 1-6: logo_sharp variants (SVG, stroked SVG, EPS, abbr EPS, AI, PDF raw CRLF)
    if let Some(mut eng) = run_engine(ref_root, "logo_sharp.bgra", true, 4, false, false) {
        let out_dir = ref_root.join("out");

        // sharp_all.svg
        total += 1;
        let exp = strip_cr(&fs::read(out_dir.join("sharp_all.svg")).unwrap());
        check_case(
            "sharp_all.svg",
            &exp,
            eng.export_svg_string().as_bytes(),
            &mut passed,
        );

        // sharp_stroked.svg
        total += 1;
        eng.exporter_settings.shape_stroking_mode = 0;
        let exp = strip_cr(&fs::read(out_dir.join("sharp_stroked.svg")).unwrap());
        check_case(
            "sharp_stroked.svg",
            &exp,
            eng.export_svg_string().as_bytes(),
            &mut passed,
        );
        eng.exporter_settings.shape_stroking_mode = 1;

        // sharp_all.eps (LF + %%CreationDate masked)
        total += 1;
        let exp =
            mask_eps_creation_date(&strip_cr(&fs::read(out_dir.join("sharp_all.eps")).unwrap()));
        let act = mask_eps_creation_date(eng.export_eps_string().as_bytes());
        check_case("sharp_all.eps", &exp, &act, &mut passed);

        // sharp_eps_abbr.eps (--eps-compat 0 --shape-stroking 0)
        total += 1;
        eng.exporter_settings.eps_compatibility_mode = 0;
        eng.exporter_settings.shape_stroking_mode = 0;
        let exp = mask_eps_creation_date(&strip_cr(
            &fs::read(out_dir.join("sharp_eps_abbr.eps")).unwrap(),
        ));
        let act = mask_eps_creation_date(eng.export_eps_string().as_bytes());
        check_case("sharp_eps_abbr.eps", &exp, &act, &mut passed);
        eng.exporter_settings.eps_compatibility_mode = 1;
        eng.exporter_settings.shape_stroking_mode = 1;

        // sharp_all.ai
        total += 1;
        let exp = strip_cr(&fs::read(out_dir.join("sharp_all.ai")).unwrap());
        check_case(
            "sharp_all.ai",
            &exp,
            eng.export_ai_string().as_bytes(),
            &mut passed,
        );

        // sharp_all.pdf (RAW CRLF byte-for-byte!)
        total += 1;
        let exp = fs::read(out_dir.join("sharp_all.pdf")).unwrap();
        check_case("sharp_all.pdf", &exp, &eng.export_pdf_bytes(), &mut passed);

        // sharp_all.dxf (dxf_mode = 2 polyline)
        total += 1;
        eng.exporter_settings.dxf_mode = 2;
        let exp = strip_cr(&fs::read(out_dir.join("sharp_all.dxf")).unwrap());
        check_case(
            "sharp_all.dxf",
            &exp,
            eng.export_dxf_string().as_bytes(),
            &mut passed,
        );

        // sharp_dxf_spline.dxf (dxf_mode = 0 SPLINE)
        total += 1;
        eng.exporter_settings.dxf_mode = 0;
        let exp = strip_cr(&fs::read(out_dir.join("sharp_dxf_spline.dxf")).unwrap());
        check_case(
            "sharp_dxf_spline.dxf",
            &exp,
            eng.export_dxf_string().as_bytes(),
            &mut passed,
        );
        eng.exporter_settings.dxf_mode = 2;
    }

    // 7: transparent.svg
    if let Some(eng) = run_engine(ref_root, "transparent.bgra", false, 0, false, false) {
        total += 1;
        let exp = strip_cr(&fs::read(ref_root.join("out/transparent.svg")).unwrap());
        check_case(
            "transparent.svg",
            &exp,
            eng.export_svg_string().as_bytes(),
            &mut passed,
        );
    }

    // 8: transparent_flat.svg
    if let Some(eng) = run_engine(ref_root, "transparent.bgra", false, 0, false, true) {
        total += 1;
        let exp = strip_cr(&fs::read(ref_root.join("out/transparent_flat.svg")).unwrap());
        check_case(
            "transparent_flat.svg",
            &exp,
            eng.export_svg_string().as_bytes(),
            &mut passed,
        );
    }

    // 9: tiny_edge.svg
    if let Some(eng) = run_engine(ref_root, "tiny_edge.bgra", false, 0, false, false) {
        total += 1;
        let exp = strip_cr(&fs::read(ref_root.join("out/tiny_edge.svg")).unwrap());
        check_case(
            "tiny_edge.svg",
            &exp,
            eng.export_svg_string().as_bytes(),
            &mut passed,
        );
    }

    // 10: aa.svg (classify pre-pass -> EP_LOGO_MED_AA code 4)
    if let Some((w, h, bgra)) = read_bgra_with_header(&ref_root.join("inputs/logo_aa.bgra")) {
        total += 1;
        let mut eng = VectorEngine::default();
        eng.load_bgra(&bgra, w, h);
        eng.run_pipeline_with_preset(true, 3, true, 4, true);
        let exp = strip_cr(&fs::read(ref_root.join("out/aa.svg")).unwrap());
        check_case(
            "aa.svg",
            &exp,
            eng.export_svg_string().as_bytes(),
            &mut passed,
        );
    }

    // 11: photo_grad.svg (classify pre-pass -> EP_PHOTO_MED code 7)
    if let Some((w, h, bgra)) = read_bgra_with_header(&ref_root.join("inputs/photo_grad.bgra")) {
        total += 1;
        let mut eng = VectorEngine::default();
        eng.load_bgra(&bgra, w, h);
        eng.run_pipeline_with_preset(false, 0, false, 7, true);
        let exp = strip_cr(&fs::read(ref_root.join("out/photo_grad.svg")).unwrap());
        check_case(
            "photo_grad.svg",
            &exp,
            eng.export_svg_string().as_bytes(),
            &mut passed,
        );
    }

    println!("parity summary: {passed}/{total} exact byte-for-byte matches");
}
