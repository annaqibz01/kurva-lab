//! `score` CLI subcommand comparing candidates against the frozen `v1.1` baseline.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use kurva_lab_core::VmColor;
use kurva_lab_engine::{EngineMode, VectorEngine};
use kurva_lab_parity::{
    FixtureMetrics, ScoreVerdict, VisualMetrics, check_topology, compute_visual_metrics,
    score_against_baseline,
};

use crate::io::{load_input_image, rasterize_svg_bgra};

use super::{StrokeFlags, apply_exporter_flags, parse_engine_mode};

type PresetOverride = (bool, usize, bool, usize, bool);

struct FixtureSpec {
    name: String,
    path: PathBuf,
    preset_override: Option<PresetOverride>,
    flatten_white: bool,
}

struct ScoreArgs {
    baseline_path: PathBuf,
    save_path: Option<PathBuf>,
    extra_paths: Vec<PathBuf>,
    engine_mode: EngineMode,
    stroke: StrokeFlags,
}

fn parse_score_args(args: &[String]) -> ScoreArgs {
    let mut cfg = ScoreArgs {
        baseline_path: Path::new("benchmarks/v1.1_baseline.tsv").to_path_buf(),
        save_path: None,
        extra_paths: Vec::new(),
        engine_mode: EngineMode::LegacyV1_1,
        stroke: StrokeFlags::default(),
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    cfg.baseline_path = p.into();
                }
            }
            "--save-baseline" => {
                i += 1;
                cfg.save_path = Some(
                    args.get(i)
                        .map(PathBuf::from)
                        .unwrap_or_else(|| cfg.baseline_path.clone()),
                );
            }
            "--extra" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    cfg.extra_paths.push(p.into());
                }
            }
            "--engine" => {
                i += 1;
                cfg.engine_mode = parse_engine_mode(args.get(i));
            }
            "--no-stack" => cfg.stroke.no_stack = true,
            "--stroke" => {
                cfg.stroke.with_stroke = true;
                cfg.stroke.no_stroke = false;
            }
            "--no-stroke" => {
                cfg.stroke.no_stroke = true;
                cfg.stroke.with_stroke = false;
            }
            "--stroke-width" => {
                cfg.stroke.with_stroke = true;
                cfg.stroke.no_stroke = false;
                i += 1;
                cfg.stroke.stroke_width_override =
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
    cfg
}

fn measure_fixture(spec: &FixtureSpec, cfg: &ScoreArgs) -> Option<FixtureMetrics> {
    let (w, h, bgra, ext) = load_input_image(&spec.path)?;
    let t0 = std::time::Instant::now();
    let mut eng = VectorEngine {
        engine_mode: cfg.engine_mode,
        ..Default::default()
    };
    eng.load_bgra(&bgra, w, h);
    apply_exporter_flags(&mut eng, cfg.engine_mode, cfg.stroke);
    if spec.flatten_white {
        eng.settings.transparency_mode = 2;
        eng.settings.background_color = VmColor::new(1.0, 1.0, 1.0, 1.0);
    }
    let used_preset = if let Some((fixed, k, is_aa, preset_code, prng_pass)) = spec.preset_override
    {
        eng.run_pipeline_with_preset(fixed, k, is_aa, preset_code, prng_pass);
        preset_code
    } else {
        eng.run_auto(&ext, None).preset_code()
    };
    let svg = eng.export_svg_string();
    let time_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let topo = check_topology(&eng.vector_image);
    let graph_ok = eng.vector_graph.as_ref().is_none_or(|g| {
        let gr = g.validate_watertight();
        if !gr.ok {
            eprintln!(
                "warn: graph watertight check failed for {}: {gr:?}",
                spec.name
            );
        }
        gr.ok
    });
    let mut src_bgra = Vec::with_capacity(w * h * 4);
    for px in eng.work_img.data() {
        src_bgra.extend_from_slice(&px.d);
    }
    let vis = match rasterize_svg_bgra(&svg, w, h, &spec.name) {
        Some(ren) => compute_visual_metrics(&src_bgra, &ren, w, h),
        None => {
            eprintln!(
                "warn: rsvg-convert failed for {}, visual metrics set to 0",
                spec.name
            );
            VisualMetrics {
                mse: 0.0,
                psnr_db: 0.0,
                ssim: 0.0,
                mean_oklab_de: 0.0,
            }
        }
    };

    Some(FixtureMetrics {
        name: spec.name.clone(),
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

fn build_fixture_list(extra_paths: &[PathBuf]) -> Vec<FixtureSpec> {
    let local = Path::new(".refs/vector-machine-re/wine_test/inputs");
    let ref_inputs = if local.exists() {
        local.to_path_buf()
    } else {
        Path::new("../vector-machine-re/wine_test/inputs").to_path_buf()
    };
    let mut fixtures = vec![
        FixtureSpec {
            name: "logo_sharp".into(),
            path: ref_inputs.join("logo_sharp.bgra"),
            preset_override: Some((true, 4, false, 2, false)),
            flatten_white: false,
        },
        FixtureSpec {
            name: "transparent".into(),
            path: ref_inputs.join("transparent.bgra"),
            preset_override: Some((false, 0, false, 2, false)),
            flatten_white: false,
        },
        FixtureSpec {
            name: "transparent_flat".into(),
            path: ref_inputs.join("transparent.bgra"),
            preset_override: Some((false, 0, false, 2, false)),
            flatten_white: true,
        },
        FixtureSpec {
            name: "tiny_edge".into(),
            path: ref_inputs.join("tiny_edge.bgra"),
            preset_override: Some((false, 0, false, 2, false)),
            flatten_white: false,
        },
        FixtureSpec {
            name: "logo_aa".into(),
            path: ref_inputs.join("logo_aa.bgra"),
            preset_override: Some((true, 3, true, 4, true)),
            flatten_white: false,
        },
        FixtureSpec {
            name: "photo_grad".into(),
            path: ref_inputs.join("photo_grad.bgra"),
            preset_override: Some((false, 0, false, 7, true)),
            flatten_white: false,
        },
    ];
    for ep in extra_paths {
        let name = ep
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("extra")
            .to_string();
        fixtures.push(FixtureSpec {
            name,
            path: ep.clone(),
            preset_override: None,
            flatten_white: false,
        });
    }
    fixtures
}

fn save_baseline_tsv(sp: &Path, measured: &[FixtureMetrics]) {
    if let Some(parent) = sp.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).expect("create baseline parent directory");
    }
    let mut out = String::from("# kurva-lab frozen reference baseline (v1.1 = 100.0)\n");
    out.push_str(FixtureMetrics::TSV_HEADER);
    out.push('\n');
    for m in measured {
        out.push_str(&m.to_tsv_line());
        out.push('\n');
    }
    fs::write(sp, out).expect("write baseline TSV");
    println!(
        "saved {} baseline fixtures to {}",
        measured.len(),
        sp.display()
    );
    println!("| fixture | time_ms | shapes | curves | svg_B | psnr_dB | ssim | oklab_dE | topo |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---|");
    for m in measured {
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
}

fn print_score_table(baseline_path: &Path, measured: &[FixtureMetrics]) -> bool {
    let base_text = fs::read_to_string(baseline_path).unwrap_or_else(|e| {
        eprintln!(
            "failed to read baseline {}: {e} (run with --save-baseline first)",
            baseline_path.display()
        );
        std::process::exit(1);
    });
    let mut base_map = BTreeMap::new();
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
    let (mut sum_score, mut scored_count, mut hard_fail) = (0.0_f64, 0usize, false);

    for m in measured {
        if let Some(base) = base_map.get(&m.name) {
            let sb = score_against_baseline(base, m);
            hard_fail |= sb.verdict == ScoreVerdict::FailTopology;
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
    hard_fail
}

pub fn run_score(args: &[String]) {
    let cfg = parse_score_args(args);
    let fixtures = build_fixture_list(&cfg.extra_paths);
    let mut measured = Vec::new();
    for spec in &fixtures {
        if !spec.path.exists() {
            eprintln!("skip missing fixture: {}", spec.path.display());
            continue;
        }
        if let Some(m) = measure_fixture(spec, &cfg) {
            measured.push(m);
        }
    }
    if let Some(sp) = &cfg.save_path {
        save_baseline_tsv(sp, &measured);
        return;
    }
    if print_score_table(&cfg.baseline_path, &measured) {
        std::process::exit(1);
    }
}
