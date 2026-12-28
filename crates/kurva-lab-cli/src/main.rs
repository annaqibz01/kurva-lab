//! CLI entry point for running `kurva-lab` experiments and byte-for-byte parity checks.

use std::fs;
use std::path::Path;

use kurva_lab_color::DetailLevel;
use kurva_lab_core::VmColor;
use kurva_lab_engine::VectorEngine;
use kurva_lab_parity::{ParityResult, compare_bytes};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("parity") => {
            let strict_crlf = args[2..].iter().any(|a| a == "--strict-crlf");
            run_parity_check(strict_crlf);
        }
        Some("classify") => run_classify(&args[2..]),
        Some("run") => run_single_image(&args[2..]),
        _ => println!(
            "usage:\n  kurva-lab parity [--strict-crlf]\n  kurva-lab classify <input.(bgra|png|jpg|bmp)>\n  kurva-lab run <input.(bgra|png|jpg|bmp)> <output.svg> <preset_code|auto> [--detail low|med|high] [--fixed <k>] [--aa] [--classify-prng] [--stroke]"
        ),
    }
}

fn load_input_image(path: &Path) -> Option<(usize, usize, Vec<u8>, String)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_ascii_lowercase()))
        .unwrap_or_default();
    if ext == ".bgra" {
        let (w, h, bgra) = read_bgra_with_header(path)?;
        return Some((w, h, bgra, ext));
    }
    let rgba = image::open(path).ok()?.to_rgba8();
    let w = rgba.width() as usize;
    let h = rgba.height() as usize;
    let mut bgra = rgba.into_raw();
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2); // RGBA -> BGRA
    }
    Some((w, h, bgra, ext))
}

fn run_classify(args: &[String]) {
    if args.is_empty() {
        eprintln!("usage: kurva-lab classify <input.(bgra|png|jpg|bmp)>");
        std::process::exit(1);
    }
    let in_path = Path::new(&args[0]);
    let (w, h, bgra, ext) = load_input_image(in_path).unwrap_or_else(|| {
        eprintln!("failed to load image: {}", in_path.display());
        std::process::exit(1);
    });
    let mut engine = VectorEngine::default();
    engine.load_bgra(&bgra, w, h);
    let cls = engine.classify(&ext);
    println!(
        "{} ({w}x{h}): type=\"{}\" category={:?} quality={:?} preset={} fixed={} k={} aa={}",
        in_path.display(),
        cls.image_type_tag,
        cls.category,
        cls.quality,
        cls.preset_code(),
        cls.use_fixed_palette,
        cls.palette_num_colors,
        cls.is_anti_aliased()
    );
}

fn run_single_image(args: &[String]) {
    if args.len() < 3 {
        eprintln!(
            "usage: kurva-lab run <input.(bgra|png|jpg|bmp)> <output.svg> <preset_code|auto> [--detail low|med|high] [--fixed <k>] [--aa] [--classify-prng] [--stroke]"
        );
        std::process::exit(1);
    }
    let in_path = Path::new(&args[0]);
    let out_path = Path::new(&args[1]);
    let is_auto = args[2].eq_ignore_ascii_case("auto");
    let preset_code: usize = if is_auto {
        0
    } else {
        args[2].parse().unwrap_or_else(|_| {
            eprintln!("invalid preset code: {}", args[2]);
            std::process::exit(1);
        })
    };
    let mut detail_override: Option<DetailLevel> = None;
    let mut use_fixed = false;
    let mut num_colors = 0usize;
    let mut is_aa = false;
    let mut classify_prng = false;
    let mut with_stroke = false;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--detail" => {
                i += 1;
                detail_override = match args.get(i).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("high") | Some("hig") => Some(DetailLevel::High),
                    Some("med") | Some("medium") => Some(DetailLevel::Medium),
                    Some("low") => Some(DetailLevel::Low),
                    _ => {
                        eprintln!("--detail requires low|med|high");
                        std::process::exit(1);
                    }
                };
            }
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

    let (w, h, bgra, ext) = load_input_image(in_path).unwrap_or_else(|| {
        eprintln!("failed to load image: {}", in_path.display());
        std::process::exit(1);
    });
    let t0 = std::time::Instant::now();
    let mut engine = VectorEngine::default();
    engine.load_bgra(&bgra, w, h);
    if with_stroke {
        engine.exporter_settings.shape_stroking_mode = 0;
    }
    let (used_preset, used_fixed, used_k, used_aa) = if is_auto {
        let cls = engine.run_auto(&ext, detail_override);
        (
            cls.preset_code(),
            cls.use_fixed_palette,
            cls.palette_num_colors,
            cls.is_anti_aliased(),
        )
    } else {
        engine.run_pipeline_with_preset(use_fixed, num_colors, is_aa, preset_code, classify_prng);
        (preset_code, use_fixed, num_colors, is_aa)
    };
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
        used_preset,
        used_fixed,
        used_k,
        used_aa,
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

fn to_crlf(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + bytes.len() / 16);
    let mut prev = 0u8;
    for &b in bytes {
        if b == b'\n' && prev != b'\r' {
            out.push(b'\r');
        }
        out.push(b);
        prev = b;
    }
    out
}

fn strip_cr(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().copied().filter(|&b| b != b'\r').collect()
}

fn mask_eps_creation_date(bytes: &[u8]) -> Vec<u8> {
    let s = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(s.len());
    for line in s.split_inclusive('\n') {
        if line.starts_with("%%CreationDate:") {
            let eol = if line.ends_with("\r\n") { "\r\n" } else { "\n" };
            out.push_str("%%CreationDate: <MASKED>");
            out.push_str(eol);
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

fn normalize_pair(expected_raw: &[u8], actual: &[u8], strict_crlf: bool) -> (Vec<u8>, Vec<u8>) {
    if strict_crlf {
        (expected_raw.to_vec(), to_crlf(actual))
    } else {
        (strip_cr(expected_raw), actual.to_vec())
    }
}

fn run_parity_check(strict_crlf: bool) {
    let ref_root = Path::new(".refs/vector-machine-re/wine_test");
    if !ref_root.exists() {
        eprintln!("missing reference directory: {}", ref_root.display());
        std::process::exit(1);
    }

    let mut passed = 0usize;
    let mut total = 0usize;

    // 1-8: logo_sharp variants (SVG, stroked SVG, EPS, abbr EPS, AI, PDF raw CRLF, DXF polyline/SPLINE)
    if let Some(mut eng) = run_engine(ref_root, "logo_sharp.bgra", true, 4, false, false) {
        let out_dir = ref_root.join("out");

        // sharp_all.svg
        total += 1;
        let exp_raw = fs::read(out_dir.join("sharp_all.svg")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_svg_string().as_bytes(), strict_crlf);
        check_case("sharp_all.svg", &exp, &act, &mut passed);

        // sharp_stroked.svg
        total += 1;
        eng.exporter_settings.shape_stroking_mode = 0;
        let exp_raw = fs::read(out_dir.join("sharp_stroked.svg")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_svg_string().as_bytes(), strict_crlf);
        check_case("sharp_stroked.svg", &exp, &act, &mut passed);
        eng.exporter_settings.shape_stroking_mode = 1;

        // sharp_all.eps (%%CreationDate masked)
        total += 1;
        let exp_raw = mask_eps_creation_date(&fs::read(out_dir.join("sharp_all.eps")).unwrap());
        let act_raw = mask_eps_creation_date(eng.export_eps_string().as_bytes());
        let (exp, act) = normalize_pair(&exp_raw, &act_raw, strict_crlf);
        check_case("sharp_all.eps", &exp, &act, &mut passed);

        // sharp_eps_abbr.eps (--eps-compat 0 --shape-stroking 0)
        total += 1;
        eng.exporter_settings.eps_compatibility_mode = 0;
        eng.exporter_settings.shape_stroking_mode = 0;
        let exp_raw =
            mask_eps_creation_date(&fs::read(out_dir.join("sharp_eps_abbr.eps")).unwrap());
        let act_raw = mask_eps_creation_date(eng.export_eps_string().as_bytes());
        let (exp, act) = normalize_pair(&exp_raw, &act_raw, strict_crlf);
        check_case("sharp_eps_abbr.eps", &exp, &act, &mut passed);
        eng.exporter_settings.eps_compatibility_mode = 1;
        eng.exporter_settings.shape_stroking_mode = 1;

        // sharp_all.ai
        total += 1;
        let exp_raw = fs::read(out_dir.join("sharp_all.ai")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_ai_string().as_bytes(), strict_crlf);
        check_case("sharp_all.ai", &exp, &act, &mut passed);

        // sharp_all.pdf (ALWAYS RAW CRLF byte-for-byte!)
        total += 1;
        let exp = fs::read(out_dir.join("sharp_all.pdf")).unwrap();
        check_case("sharp_all.pdf", &exp, &eng.export_pdf_bytes(), &mut passed);

        // sharp_all.dxf (dxf_mode = 2 polyline)
        total += 1;
        eng.exporter_settings.dxf_mode = 2;
        let exp_raw = fs::read(out_dir.join("sharp_all.dxf")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_dxf_string().as_bytes(), strict_crlf);
        check_case("sharp_all.dxf", &exp, &act, &mut passed);

        // sharp_dxf_spline.dxf (dxf_mode = 0 SPLINE)
        total += 1;
        eng.exporter_settings.dxf_mode = 0;
        let exp_raw = fs::read(out_dir.join("sharp_dxf_spline.dxf")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_dxf_string().as_bytes(), strict_crlf);
        check_case("sharp_dxf_spline.dxf", &exp, &act, &mut passed);
        eng.exporter_settings.dxf_mode = 2;
    }

    // 9: transparent.svg
    if let Some(eng) = run_engine(ref_root, "transparent.bgra", false, 0, false, false) {
        total += 1;
        let exp_raw = fs::read(ref_root.join("out/transparent.svg")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_svg_string().as_bytes(), strict_crlf);
        check_case("transparent.svg", &exp, &act, &mut passed);
    }

    // 10: transparent_flat.svg
    if let Some(eng) = run_engine(ref_root, "transparent.bgra", false, 0, false, true) {
        total += 1;
        let exp_raw = fs::read(ref_root.join("out/transparent_flat.svg")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_svg_string().as_bytes(), strict_crlf);
        check_case("transparent_flat.svg", &exp, &act, &mut passed);
    }

    // 11: tiny_edge.svg
    if let Some(eng) = run_engine(ref_root, "tiny_edge.bgra", false, 0, false, false) {
        total += 1;
        let exp_raw = fs::read(ref_root.join("out/tiny_edge.svg")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_svg_string().as_bytes(), strict_crlf);
        check_case("tiny_edge.svg", &exp, &act, &mut passed);
    }

    // 12: aa.svg (classify pre-pass -> EP_LOGO_MED_AA code 4)
    if let Some((w, h, bgra)) = read_bgra_with_header(&ref_root.join("inputs/logo_aa.bgra")) {
        total += 1;
        let mut eng = VectorEngine::default();
        eng.load_bgra(&bgra, w, h);
        eng.run_pipeline_with_preset(true, 3, true, 4, true);
        let exp_raw = fs::read(ref_root.join("out/aa.svg")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_svg_string().as_bytes(), strict_crlf);
        check_case("aa.svg", &exp, &act, &mut passed);
    }

    // 13: photo_grad.svg (classify pre-pass -> EP_PHOTO_MED code 7)
    if let Some((w, h, bgra)) = read_bgra_with_header(&ref_root.join("inputs/photo_grad.bgra")) {
        total += 1;
        let mut eng = VectorEngine::default();
        eng.load_bgra(&bgra, w, h);
        eng.run_pipeline_with_preset(false, 0, false, 7, true);
        let exp_raw = fs::read(ref_root.join("out/photo_grad.svg")).unwrap();
        let (exp, act) = normalize_pair(&exp_raw, eng.export_svg_string().as_bytes(), strict_crlf);
        check_case("photo_grad.svg", &exp, &act, &mut passed);
    }

    let mode = if strict_crlf {
        "strict-CRLF (EPS CreationDate masked)"
    } else {
        "LF-normalized (PDF raw CRLF, EPS CreationDate masked)"
    };
    println!("parity summary [{mode}]: {passed}/{total} exact byte-for-byte matches");
}
