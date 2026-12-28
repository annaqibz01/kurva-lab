//! CLI entry point for running `kurva-lab` experiments and byte-for-byte parity checks.

use std::fs;
use std::path::Path;

use kurva_lab_color::DetailLevel;
use kurva_lab_core::VmColor;
use kurva_lab_engine::{EngineMode, VectorEngine};
use kurva_lab_parity::{
    FixtureMetrics, ParityResult, ScoreVerdict, check_topology, compare_bytes,
    compute_visual_metrics, score_against_baseline,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("parity") => {
            let strict_crlf = args[2..].iter().any(|a| a == "--strict-crlf");
            run_parity_check(strict_crlf);
        }
        Some("classify") => run_classify(&args[2..]),
        Some("run") => run_single_image(&args[2..]),
        Some("score") => run_score(&args[2..]),
        Some("profile") => run_profile(),
        _ => println!(
            "usage:\n  kurva-lab parity [--strict-crlf]\n  kurva-lab classify <input.(bgra|png|jpg|bmp)>\n  kurva-lab run <input.(bgra|png|jpg|bmp)> <output.svg> <preset_code|auto> [--detail low|med|high] [--fixed <k>] [--aa] [--classify-prng] [--stroke]\n  kurva-lab score [--baseline <path>] [--save-baseline <path>] [--extra <file>]\n  kurva-lab profile"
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
            "usage: kurva-lab run <input.(bgra|png|jpg|bmp)> <output.svg> <preset_code|auto> [--engine v1|v2] [--detail low|med|high] [--fixed <k>] [--aa] [--classify-prng] [--no-stack] [--stroke] [--no-stroke] [--stroke-width <w>]"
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
    let mut engine_mode = EngineMode::LegacyV1_1;
    let mut detail_override: Option<DetailLevel> = None;
    let mut use_fixed = false;
    let mut num_colors = 0usize;
    let mut is_aa = false;
    let mut classify_prng = false;
    let mut no_stack = false;
    let mut with_stroke = false;
    let mut no_stroke = false;
    let mut stroke_width_override: Option<f64> = None;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--engine" => {
                i += 1;
                engine_mode = match args.get(i).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("v1") | Some("v1.1") | Some("legacy") => EngineMode::LegacyV1_1,
                    Some("v2") | Some("graph") => EngineMode::VectorGraphV2,
                    _ => {
                        eprintln!("--engine requires v1|v2");
                        std::process::exit(1);
                    }
                };
            }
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
            "--no-stack" => no_stack = true,
            "--stroke" => {
                with_stroke = true;
                no_stroke = false;
            }
            "--no-stroke" => {
                no_stroke = true;
                with_stroke = false;
            }
            "--stroke-width" => {
                with_stroke = true;
                no_stroke = false;
                i += 1;
                stroke_width_override =
                    args.get(i).and_then(|s| s.parse::<f64>().ok()).or_else(|| {
                        eprintln!("--stroke-width requires a float value");
                        std::process::exit(1);
                    });
            }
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
    let mut engine = VectorEngine {
        engine_mode,
        ..Default::default()
    };
    engine.load_bgra(&bgra, w, h);
    if engine_mode == EngineMode::VectorGraphV2 {
        engine.exporter_settings.use_z_order_stacking = !no_stack;
        if no_stroke {
            engine.exporter_settings.shape_stroking_mode = 1;
        } else {
            engine.exporter_settings.shape_stroking_mode = 0;
            engine.exporter_settings.stroke_round_join = true;
            // `0.0` triggers resolution-adaptive stroke width in `export_svg`.
            engine.exporter_settings.stroke_width = stroke_width_override.unwrap_or(0.0);
        }
    } else if with_stroke {
        engine.exporter_settings.shape_stroking_mode = 0;
        if let Some(sw) = stroke_width_override {
            engine.exporter_settings.stroke_width = sw;
        }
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

fn rasterize_svg_bgra(svg: &str, w: usize, h: usize, tag: &str) -> Option<Vec<u8>> {
    let tmp_dir = std::env::temp_dir();
    let svg_path = tmp_dir.join(format!("kurva_score_{tag}.svg"));
    let png_path = tmp_dir.join(format!("kurva_score_{tag}.png"));
    fs::write(&svg_path, svg.as_bytes()).ok()?;
    let status = std::process::Command::new("rsvg-convert")
        .arg("-w")
        .arg(w.to_string())
        .arg("-h")
        .arg(h.to_string())
        .arg("-o")
        .arg(&png_path)
        .arg(&svg_path)
        .status()
        .ok()?;
    let _ = fs::remove_file(&svg_path);
    if !status.success() {
        let _ = fs::remove_file(&png_path);
        return None;
    }
    let rgba = image::open(&png_path).ok()?.to_rgba8();
    let _ = fs::remove_file(&png_path);
    if rgba.width() as usize != w || rgba.height() as usize != h {
        return None;
    }
    let mut bgra = rgba.into_raw();
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    Some(bgra)
}

#[allow(clippy::too_many_arguments)]
fn measure_fixture(
    name: &str,
    path: &Path,
    preset_override: Option<(bool, usize, bool, usize, bool)>,
    flatten_white: bool,
    engine_mode: EngineMode,
    no_stack: bool,
    with_stroke: bool,
    no_stroke: bool,
    stroke_width_override: Option<f64>,
) -> Option<FixtureMetrics> {
    let (w, h, bgra, ext) = load_input_image(path)?;
    let t0 = std::time::Instant::now();
    let mut eng = VectorEngine {
        engine_mode,
        ..Default::default()
    };
    eng.load_bgra(&bgra, w, h);
    if engine_mode == EngineMode::VectorGraphV2 {
        eng.exporter_settings.use_z_order_stacking = !no_stack;
        if no_stroke {
            eng.exporter_settings.shape_stroking_mode = 1;
        } else {
            eng.exporter_settings.shape_stroking_mode = 0;
            eng.exporter_settings.stroke_round_join = true;
            eng.exporter_settings.stroke_width = stroke_width_override.unwrap_or(0.0);
        }
    } else if with_stroke {
        eng.exporter_settings.shape_stroking_mode = 0;
        if let Some(sw) = stroke_width_override {
            eng.exporter_settings.stroke_width = sw;
        }
    }
    if flatten_white {
        eng.settings.transparency_mode = 2;
        eng.settings.background_color = VmColor::new(1.0, 1.0, 1.0, 1.0);
    }
    let used_preset = if let Some((fixed, k, is_aa, preset_code, prng_pass)) = preset_override {
        eng.run_pipeline_with_preset(fixed, k, is_aa, preset_code, prng_pass);
        preset_code
    } else {
        eng.run_auto(&ext, None).preset_code()
    };
    let svg = eng.export_svg_string();
    let time_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let topo = check_topology(&eng.vector_image);
    let graph_ok = match &eng.vector_graph {
        Some(g) => {
            let gr = g.validate_watertight();
            if !gr.ok {
                eprintln!("warn: graph watertight check failed for {name}: {gr:?}");
            }
            gr.ok
        }
        None => true,
    };
    let mut src_bgra = Vec::with_capacity(w * h * 4);
    for px in eng.work_img.data() {
        src_bgra.extend_from_slice(&px.d);
    }
    let vis = match rasterize_svg_bgra(&svg, w, h, name) {
        Some(ren) => compute_visual_metrics(&src_bgra, &ren, w, h),
        None => {
            eprintln!("warn: rsvg-convert failed for {name}, visual metrics set to 0");
            kurva_lab_parity::VisualMetrics {
                mse: 0.0,
                psnr_db: 0.0,
                ssim: 0.0,
                mean_oklab_de: 0.0,
            }
        }
    };

    Some(FixtureMetrics {
        name: name.to_string(),
        width: w,
        height: h,
        preset: used_preset,
        time_ms,
        shapes: eng.vector_image.regions.len(),
        nodes: eng.vector_image.nodes.len(),
        curves: eng.vector_image.bezier_curves.len(),
        svg_bytes: svg.len(),
        palette_colors: eng.palette.len(),
        topology_ok: topo.ok && graph_ok,
        psnr_db: vis.psnr_db,
        ssim: vis.ssim,
        mean_oklab_de: vis.mean_oklab_de,
        mse: vis.mse,
    })
}

fn run_score(args: &[String]) {
    let mut baseline_path = Path::new("benchmarks/v1.1_baseline.tsv").to_path_buf();
    let mut save_path: Option<std::path::PathBuf> = None;
    let mut extra_paths: Vec<std::path::PathBuf> = Vec::new();
    let mut engine_mode = EngineMode::LegacyV1_1;
    let mut no_stack = false;
    let mut with_stroke = false;
    let mut no_stroke = false;
    let mut stroke_width_override: Option<f64> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    baseline_path = p.into();
                }
            }
            "--save-baseline" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    save_path = Some(p.into());
                } else {
                    save_path = Some(baseline_path.clone());
                }
            }
            "--extra" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    extra_paths.push(p.into());
                }
            }
            "--engine" => {
                i += 1;
                engine_mode = match args.get(i).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("v1") | Some("v1.1") | Some("legacy") => EngineMode::LegacyV1_1,
                    Some("v2") | Some("graph") => EngineMode::VectorGraphV2,
                    _ => {
                        eprintln!("--engine requires v1|v2");
                        std::process::exit(1);
                    }
                };
            }
            "--no-stack" => no_stack = true,
            "--stroke" => {
                with_stroke = true;
                no_stroke = false;
            }
            "--no-stroke" => {
                no_stroke = true;
                with_stroke = false;
            }
            "--stroke-width" => {
                with_stroke = true;
                no_stroke = false;
                i += 1;
                stroke_width_override =
                    args.get(i).and_then(|s| s.parse::<f64>().ok()).or_else(|| {
                        eprintln!("--stroke-width requires a float value");
                        std::process::exit(1);
                    });
            }
            other => {
                eprintln!("unknown flag for score: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    type PresetOverride = (bool, usize, bool, usize, bool);
    type FixtureSpec = (String, std::path::PathBuf, Option<PresetOverride>, bool);

    let ref_inputs = {
        let local = Path::new(".refs/vector-machine-re/wine_test/inputs");
        if local.exists() {
            local.to_path_buf()
        } else {
            Path::new("../vector-machine-re/wine_test/inputs").to_path_buf()
        }
    };
    let mut fixtures: Vec<FixtureSpec> = vec![
        (
            "logo_sharp".into(),
            ref_inputs.join("logo_sharp.bgra"),
            Some((true, 4, false, 2, false)),
            false,
        ),
        (
            "transparent".into(),
            ref_inputs.join("transparent.bgra"),
            Some((false, 0, false, 2, false)),
            false,
        ),
        (
            "transparent_flat".into(),
            ref_inputs.join("transparent.bgra"),
            Some((false, 0, false, 2, false)),
            true,
        ),
        (
            "tiny_edge".into(),
            ref_inputs.join("tiny_edge.bgra"),
            Some((false, 0, false, 2, false)),
            false,
        ),
        (
            "logo_aa".into(),
            ref_inputs.join("logo_aa.bgra"),
            Some((true, 3, true, 4, true)),
            false,
        ),
        (
            "photo_grad".into(),
            ref_inputs.join("photo_grad.bgra"),
            Some((false, 0, false, 7, true)),
            false,
        ),
    ];
    for ep in extra_paths {
        let name = ep
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("extra")
            .to_string();
        fixtures.push((name, ep, None, false));
    }

    let mut measured = Vec::new();
    for (name, path, cfg, flat) in &fixtures {
        if !path.exists() {
            eprintln!("skip missing fixture: {}", path.display());
            continue;
        }
        if let Some(m) = measure_fixture(
            name,
            path,
            *cfg,
            *flat,
            engine_mode,
            no_stack,
            with_stroke,
            no_stroke,
            stroke_width_override,
        ) {
            measured.push(m);
        }
    }

    if let Some(sp) = save_path {
        if let Some(parent) = sp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).unwrap();
        }
        let mut out = String::new();
        out.push_str("# kurva-lab frozen reference baseline (v1.1 = 100.0)\n");
        out.push_str(FixtureMetrics::TSV_HEADER);
        out.push('\n');
        for m in &measured {
            out.push_str(&m.to_tsv_line());
            out.push('\n');
        }
        fs::write(&sp, out).unwrap();
        println!(
            "saved {} baseline fixtures to {}",
            measured.len(),
            sp.display()
        );
        println!(
            "| fixture | time_ms | shapes | curves | svg_B | psnr_dB | ssim | oklab_dE | topo |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---|");
        for m in &measured {
            println!(
                "| {} | {:.2} | {} | {} | {} | {:.2} | {:.4} | {:.5} | {} |",
                m.name,
                m.time_ms,
                m.shapes,
                m.curves,
                m.svg_bytes,
                m.psnr_db,
                m.ssim,
                m.mean_oklab_de,
                if m.topology_ok { "OK" } else { "FAIL" }
            );
        }
        return;
    }

    let base_text = fs::read_to_string(&baseline_path).unwrap_or_else(|e| {
        eprintln!(
            "failed to read baseline {}: {e} (run with --save-baseline first)",
            baseline_path.display()
        );
        std::process::exit(1);
    });
    let mut base_map = std::collections::BTreeMap::new();
    for line in base_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("name\t") {
            continue;
        }
        if let Some(bm) = FixtureMetrics::from_tsv_line(trimmed) {
            base_map.insert(bm.name.clone(), bm);
        }
    }

    println!(
        "| fixture | vis(40%) | eff(20%) | topo(20%) | perf(20%) | TOTAL | psnr_dB | svg_B | time_ms | verdict |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");
    let mut sum_score = 0.0_f64;
    let mut scored_count = 0usize;
    let mut hard_fail = false;

    for m in &measured {
        if let Some(base) = base_map.get(&m.name) {
            let sb = score_against_baseline(base, m);
            if sb.verdict == ScoreVerdict::FailTopology {
                hard_fail = true;
            }
            sum_score += sb.total_score;
            scored_count += 1;
            println!(
                "| {} | {:.1} | {:.1} | {:.1} | {:.1} | **{:.1}** | {:.2} ({:+.2}) | {} ({:+}) | {:.2} | {} |",
                m.name,
                sb.visual_score,
                sb.efficiency_score,
                sb.topology_score,
                sb.perf_score,
                sb.total_score,
                m.psnr_db,
                m.psnr_db - base.psnr_db,
                m.svg_bytes,
                m.svg_bytes as isize - base.svg_bytes as isize,
                m.time_ms,
                sb.verdict.as_str()
            );
        } else {
            println!(
                "| {} | - | - | {} | - | (no baseline) | {:.2} | {} | {:.2} | NEW |",
                m.name,
                if m.topology_ok { "100.0" } else { "0.0" },
                m.psnr_db,
                m.svg_bytes,
                m.time_ms
            );
        }
    }
    if scored_count > 0 {
        println!(
            "\noverall score vs {}: **{:.2}** ({scored_count} fixtures)",
            baseline_path.display(),
            sum_score / scored_count as f64
        );
    }
    if hard_fail {
        std::process::exit(1);
    }
}

fn synthetic_aa_bgra(w: usize, h: usize) -> Vec<u8> {
    let mut bgra = Vec::with_capacity(w * h * 4);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let r1 = w as f32 * 0.36;
    let r2 = w as f32 * 0.18;
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            // Smooth 2px anti-aliased edge
            let t1 = (r1 - d + 0.5).clamp(0.0, 1.0);
            let t2 = (r2 - d + 0.5).clamp(0.0, 1.0);
            let bg = [245.0_f32, 245.0, 245.0];
            let fg1 = [210.0_f32, 95.0, 30.0];
            let fg2 = [40.0_f32, 180.0, 245.0];
            let mut c = bg;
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

fn run_profile() {
    let ref_inputs = Path::new(".refs/vector-machine-re/wine_test/inputs");
    type ProfileSpec<'a> = (&'a str, &'a str, bool, usize, bool, usize, bool, bool);
    let fixtures: [ProfileSpec<'_>; 6] = [
        ("logo_sharp", "logo_sharp.bgra", true, 4, false, 2, false, false),
        ("transparent", "transparent.bgra", false, 0, false, 2, false, false),
        ("transparent_flat", "transparent.bgra", false, 0, false, 2, false, true),
        ("tiny_edge", "tiny_edge.bgra", false, 0, false, 2, false, false),
        ("logo_aa", "logo_aa.bgra", true, 3, true, 4, true, false),
        ("photo_grad", "photo_grad.bgra", false, 0, false, 7, true, false),
    ];
    for (name, file, fixed, k, aa, preset, cls_prng, flat) in fixtures {
        let p = ref_inputs.join(file);
        if !p.exists() {
            continue;
        }
        let Some((w, h, bgra)) = read_bgra_with_header(&p) else {
            continue;
        };
        let mut eng = VectorEngine::default();
        eng.load_bgra(&bgra, w, h);
        if flat {
            eng.settings.transparency_mode = 2;
            eng.settings.background_color = VmColor::new(1.0, 1.0, 1.0, 1.0);
        }
        let tm = eng.run_pipeline_with_preset_profiled(fixed, k, aa, preset, cls_prng);
        println!("{name:16} ({w}x{h}): {}", tm.format_line());
    }
    let bgra512 = synthetic_aa_bgra(512, 512);
    let mut eng = VectorEngine::default();
    eng.load_bgra(&bgra512, 512, 512);
    let tm = eng.run_pipeline_with_preset_profiled(true, 3, true, 4, true);
    println!("synth_aa_512     (512x512): {}", tm.format_line());
    let bgra1024 = synthetic_aa_bgra(1024, 1024);
    let mut eng = VectorEngine::default();
    eng.load_bgra(&bgra1024, 1024, 1024);
    let tm = eng.run_pipeline_with_preset_profiled(true, 3, true, 4, true);
    println!("synth_aa_1024    (1024x1024): {}", tm.format_line());
}

