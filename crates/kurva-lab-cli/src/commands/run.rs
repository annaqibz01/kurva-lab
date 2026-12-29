//! `classify` and `run` CLI subcommands.

use std::fs;
use std::path::Path;

use kurva_lab_color::DetailLevel;
use kurva_lab_engine::{EngineMode, VectorEngine};

use crate::io::load_input_image;

use super::{StrokeFlags, apply_exporter_flags, parse_engine_mode};

pub fn run_classify(args: &[String]) {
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

struct RunArgs<'a> {
    in_path: &'a Path,
    out_path: &'a Path,
    is_auto: bool,
    preset_code: usize,
    engine_mode: EngineMode,
    detail_override: Option<DetailLevel>,
    use_fixed: bool,
    num_colors: usize,
    is_aa: bool,
    classify_prng: bool,
    stroke: StrokeFlags,
    gradients: bool,
}

fn parse_run_args(args: &[String]) -> RunArgs<'_> {
    if args.len() < 3 {
        eprintln!(
            "usage: kurva-lab run <input.(bgra|png|jpg|bmp)> <output.svg> <preset_code|auto> [--engine v1|v2] [--detail low|med|high] [--fixed <k>] [--aa] [--classify-prng] [--no-stack] [--stroke] [--no-stroke] [--stroke-width <w>] [--gradients]"
        );
        std::process::exit(1);
    }
    let is_auto = args[2].eq_ignore_ascii_case("auto");
    let preset_code: usize = if is_auto {
        0
    } else {
        args[2].parse().unwrap_or_else(|_| {
            eprintln!("invalid preset code: {}", args[2]);
            std::process::exit(1);
        })
    };
    let mut parsed = RunArgs {
        in_path: Path::new(&args[0]),
        out_path: Path::new(&args[1]),
        is_auto,
        preset_code,
        engine_mode: EngineMode::LegacyV1_1,
        detail_override: None,
        use_fixed: false,
        num_colors: 0,
        is_aa: false,
        classify_prng: false,
        stroke: StrokeFlags::default(),
        gradients: false,
    };
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--engine" => {
                i += 1;
                parsed.engine_mode = parse_engine_mode(args.get(i));
            }
            "--detail" => {
                i += 1;
                parsed.detail_override =
                    match args.get(i).map(|s| s.to_ascii_lowercase()).as_deref() {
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
                parsed.use_fixed = true;
                i += 1;
                parsed.num_colors = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--fixed requires an integer k");
                    std::process::exit(1);
                });
            }
            "--aa" => parsed.is_aa = true,
            "--classify-prng" => parsed.classify_prng = true,
            "--no-stack" => parsed.stroke.no_stack = true,
            "--gradients" => parsed.gradients = true,
            "--stroke" => {
                parsed.stroke.with_stroke = true;
                parsed.stroke.no_stroke = false;
            }
            "--no-stroke" => {
                parsed.stroke.no_stroke = true;
                parsed.stroke.with_stroke = false;
            }
            "--stroke-width" => {
                parsed.stroke.with_stroke = true;
                parsed.stroke.no_stroke = false;
                i += 1;
                parsed.stroke.stroke_width_override =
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
    parsed
}

pub fn run_single_image(args: &[String]) {
    let cfg = parse_run_args(args);
    let (w, h, bgra, ext) = load_input_image(cfg.in_path).unwrap_or_else(|| {
        eprintln!("failed to load image: {}", cfg.in_path.display());
        std::process::exit(1);
    });
    let t0 = std::time::Instant::now();
    let mut engine = VectorEngine {
        engine_mode: cfg.engine_mode,
        ..Default::default()
    };
    engine.load_bgra(&bgra, w, h);
    apply_exporter_flags(&mut engine, cfg.engine_mode, cfg.stroke);
    engine.exporter_settings.enable_gradients = cfg.gradients;
    let (used_preset, used_fixed, used_k, used_aa) = if cfg.is_auto {
        if cfg.use_fixed {
            let mut cls = engine.classify(&ext);
            if let Some(d) = cfg.detail_override {
                cls.quality = d;
            }
            let preset = cls.preset_code();
            let aa = cls.is_anti_aliased();
            engine.run_pipeline_with_preset(true, cfg.num_colors, aa, preset, true);
            (preset, true, cfg.num_colors, aa)
        } else {
            let cls = engine.run_auto(&ext, cfg.detail_override);
            (
                cls.preset_code(),
                cls.use_fixed_palette,
                cls.palette_num_colors,
                cls.is_anti_aliased(),
            )
        }
    } else {
        engine.run_pipeline_with_preset(
            cfg.use_fixed,
            cfg.num_colors,
            cfg.is_aa,
            cfg.preset_code,
            cfg.classify_prng,
        );
        (cfg.preset_code, cfg.use_fixed, cfg.num_colors, cfg.is_aa)
    };
    let svg = engine.export_svg_string();
    let elapsed = t0.elapsed();
    if let Err(e) = fs::write(cfg.out_path, svg.as_bytes()) {
        eprintln!("failed to write {}: {e}", cfg.out_path.display());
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
