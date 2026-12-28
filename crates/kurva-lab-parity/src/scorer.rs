//! Scoring system comparing candidate engine runs against a frozen `v1.1` baseline.
//!
//! Computes four anchored dimensions (`v1.1` = `100.0`):
//! - Visual fidelity (`40%`): PSNR, 8x8 luminance SSIM, and mean Oklab delta-E
//! - Vector efficiency (`20%`): SVG byte size and Bezier curve count ratio
//! - Topology & numeric safety (`20%`): hard gate (NaN/Inf, bounds, degenerate loops)
//! - Performance (`20%`): log-scaled speedup ratio relative to baseline wall time

use kurva_lab_core::VectorImage;

/// Result of checking numeric and topological invariants on a [`VectorImage`].
#[derive(Debug, Clone, PartialEq)]
pub struct TopologyReport {
    pub ok: bool,
    pub nan_or_inf_nodes: usize,
    pub nan_or_inf_curves: usize,
    pub invalid_node_refs: usize,
    pub degenerate_regions: usize,
    pub total_abs_area: f64,
    pub image_area: f64,
    pub area_ratio: f64,
}

/// Validates numeric finiteness, node index bounds, and loop sizes.
pub fn check_topology(vi: &VectorImage) -> TopologyReport {
    let mut nan_or_inf_nodes = 0usize;
    for node in &vi.nodes {
        if !node.pos.x.is_finite()
            || !node.pos.y.is_finite()
            || !node.init_pos.x.is_finite()
            || !node.init_pos.y.is_finite()
        {
            nan_or_inf_nodes += 1;
        }
    }

    let mut nan_or_inf_curves = 0usize;
    for curve in &vi.bezier_curves {
        if curve
            .cp
            .iter()
            .any(|pt| !pt.x.is_finite() || !pt.y.is_finite())
        {
            nan_or_inf_curves += 1;
        }
    }

    let n_nodes = vi.nodes.len();
    let mut invalid_node_refs = 0usize;
    let mut degenerate_regions = 0usize;
    let mut total_abs_area = 0.0_f64;

    for reg in &vi.regions {
        if reg.node_indices.len() < 3 {
            degenerate_regions += 1;
        }
        for &idx in &reg.node_indices {
            if idx >= n_nodes {
                invalid_node_refs += 1;
            }
        }
        if reg.area.is_finite() {
            total_abs_area += reg.area.abs();
        }
    }

    let image_area = (vi.width * vi.height) as f64;
    let area_ratio = if image_area > 0.0 {
        total_abs_area / image_area
    } else {
        0.0
    };

    let ok = nan_or_inf_nodes == 0
        && nan_or_inf_curves == 0
        && invalid_node_refs == 0
        && degenerate_regions == 0;

    TopologyReport {
        ok,
        nan_or_inf_nodes,
        nan_or_inf_curves,
        invalid_node_refs,
        degenerate_regions,
        total_abs_area,
        image_area,
        area_ratio,
    }
}

/// Raster-back visual fidelity metrics between source BGRA and rendered SVG BGRA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisualMetrics {
    pub mse: f64,
    pub psnr_db: f64,
    pub ssim: f64,
    pub mean_oklab_de: f64,
}

#[inline]
fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts BGRA `[0..255]` to Oklab `(L, a, b)`.
#[inline]
fn bgra_to_oklab(b: u8, g: u8, r: u8) -> (f64, f64, f64) {
    let rl = srgb_to_linear(r as f64 / 255.0);
    let gl = srgb_to_linear(g as f64 / 255.0);
    let bl = srgb_to_linear(b as f64 / 255.0);

    let l = 0.412_221_470_8 * rl + 0.536_332_536_3 * gl + 0.051_445_992_9 * bl;
    let m = 0.211_903_498_2 * rl + 0.680_699_545_1 * gl + 0.107_396_956_6 * bl;
    let s = 0.088_302_461_9 * rl + 0.281_718_837_6 * gl + 0.629_978_700_5 * bl;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    (
        0.210_454_255_3 * l_ + 0.793_617_785_0 * m_ - 0.004_072_046_8 * s_,
        1.977_998_495_1 * l_ - 2.428_592_205_0 * m_ + 0.450_593_709_9 * s_,
        0.025_904_037_1 * l_ + 0.782_771_766_2 * m_ - 0.808_675_766_0 * s_,
    )
}

#[inline]
fn bgra_luma(b: u8, g: u8, r: u8) -> f64 {
    0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64
}

/// Computes MSE, PSNR (dB, capped at `99.0` for lossless), 8x8 block luminance SSIM,
/// and mean Oklab delta-E between two equal-sized BGRA buffers.
pub fn compute_visual_metrics(
    src_bgra: &[u8],
    ren_bgra: &[u8],
    w: usize,
    h: usize,
) -> VisualMetrics {
    let n = w * h;
    if n == 0 || src_bgra.len() < n * 4 || ren_bgra.len() < n * 4 {
        return VisualMetrics {
            mse: 0.0,
            psnr_db: 0.0,
            ssim: 0.0,
            mean_oklab_de: 0.0,
        };
    }

    let mut sq_err = 0.0_f64;
    let mut de_sum = 0.0_f64;
    for k in 0..n {
        let o = k * 4;
        for c in 0..4 {
            let d = src_bgra[o + c] as f64 - ren_bgra[o + c] as f64;
            sq_err += d * d;
        }
        let (l1, a1, b1) = bgra_to_oklab(src_bgra[o], src_bgra[o + 1], src_bgra[o + 2]);
        let (l2, a2, b2) = bgra_to_oklab(ren_bgra[o], ren_bgra[o + 1], ren_bgra[o + 2]);
        let dl = l1 - l2;
        let da = a1 - a2;
        let db = b1 - b2;
        de_sum += (dl * dl + da * da + db * db).sqrt();
    }

    let mse = sq_err / (n as f64 * 4.0);
    let psnr_db = if mse <= 1e-12 {
        99.0
    } else {
        (10.0 * (255.0_f64 * 255.0_f64 / mse).log10()).min(99.0)
    };
    let mean_oklab_de = de_sum / n as f64;

    // Non-overlapping 8x8 block luminance SSIM (fast, deterministic).
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    let block = 8usize.min(w).min(h).max(1);
    let mut ssim_sum = 0.0_f64;
    let mut ssim_blocks = 0usize;

    let mut by = 0usize;
    while by < h {
        let bh = block.min(h - by);
        let mut bx = 0usize;
        while bx < w {
            let bw = block.min(w - bx);
            let cnt = (bw * bh) as f64;
            let (mut mx, mut my) = (0.0_f64, 0.0_f64);
            for dy in 0..bh {
                for dx in 0..bw {
                    let o = ((by + dy) * w + (bx + dx)) * 4;
                    mx += bgra_luma(src_bgra[o], src_bgra[o + 1], src_bgra[o + 2]);
                    my += bgra_luma(ren_bgra[o], ren_bgra[o + 1], ren_bgra[o + 2]);
                }
            }
            mx /= cnt;
            my /= cnt;
            let (mut vx, mut vy, mut cov) = (0.0_f64, 0.0_f64, 0.0_f64);
            for dy in 0..bh {
                for dx in 0..bw {
                    let o = ((by + dy) * w + (bx + dx)) * 4;
                    let lx = bgra_luma(src_bgra[o], src_bgra[o + 1], src_bgra[o + 2]) - mx;
                    let ly = bgra_luma(ren_bgra[o], ren_bgra[o + 1], ren_bgra[o + 2]) - my;
                    vx += lx * lx;
                    vy += ly * ly;
                    cov += lx * ly;
                }
            }
            vx /= cnt;
            vy /= cnt;
            cov /= cnt;
            let num = (2.0 * mx * my + C1) * (2.0 * cov + C2);
            let den = (mx * mx + my * my + C1) * (vx + vy + C2);
            ssim_sum += if den > 0.0 { num / den } else { 1.0 };
            ssim_blocks += 1;
            bx += block;
        }
        by += block;
    }
    let ssim = if ssim_blocks > 0 {
        ssim_sum / ssim_blocks as f64
    } else {
        1.0
    };

    VisualMetrics {
        mse,
        psnr_db,
        ssim,
        mean_oklab_de,
    }
}

/// Complete measured record for one benchmark fixture.
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureMetrics {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub preset: usize,
    pub time_ms: f64,
    pub shapes: usize,
    pub nodes: usize,
    pub curves: usize,
    pub svg_bytes: usize,
    pub palette_colors: usize,
    pub topology_ok: bool,
    pub psnr_db: f64,
    pub ssim: f64,
    pub mean_oklab_de: f64,
    pub mse: f64,
}

impl FixtureMetrics {
    pub const TSV_HEADER: &'static str = "name\twidth\theight\tpreset\ttime_ms\tshapes\tnodes\tcurves\tsvg_bytes\tpalette_colors\ttopology_ok\tpsnr_db\tssim\tmean_oklab_de\tmse";

    pub fn to_tsv_line(&self) -> String {
        format!(
            "{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.6}\t{:.6}\t{:.6}",
            self.name,
            self.width,
            self.height,
            self.preset,
            self.time_ms,
            self.shapes,
            self.nodes,
            self.curves,
            self.svg_bytes,
            self.palette_colors,
            self.topology_ok,
            self.psnr_db,
            self.ssim,
            self.mean_oklab_de,
            self.mse
        )
    }

    pub fn from_tsv_line(line: &str) -> Option<Self> {
        let p: Vec<&str> = line.split('\t').collect();
        if p.len() != 15 {
            return None;
        }
        Some(Self {
            name: p[0].to_string(),
            width: p[1].parse().ok()?,
            height: p[2].parse().ok()?,
            preset: p[3].parse().ok()?,
            time_ms: p[4].parse().ok()?,
            shapes: p[5].parse().ok()?,
            nodes: p[6].parse().ok()?,
            curves: p[7].parse().ok()?,
            svg_bytes: p[8].parse().ok()?,
            palette_colors: p[9].parse().ok()?,
            topology_ok: p[10].parse().ok()?,
            psnr_db: p[11].parse().ok()?,
            ssim: p[12].parse().ok()?,
            mean_oklab_de: p[13].parse().ok()?,
            mse: p[14].parse().ok()?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreVerdict {
    Improved,
    Equivalent,
    Regression,
    FailTopology,
}

impl ScoreVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Improved => "PASS(IMPROVED)",
            Self::Equivalent => "PASS(EQUIV)",
            Self::Regression => "WARN(REGRESS)",
            Self::FailTopology => "FAIL(TOPO)",
        }
    }
}

/// Anchored relative score against a `v1.1` baseline (`100.0` = identical to `v1.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreBreakdown {
    pub visual_score: f64,
    pub efficiency_score: f64,
    pub topology_score: f64,
    pub perf_score: f64,
    pub total_score: f64,
    pub verdict: ScoreVerdict,
}

/// Scores `candidate` relative to `baseline` where identical metrics score `100.0`.
pub fn score_against_baseline(
    baseline: &FixtureMetrics,
    candidate: &FixtureMetrics,
) -> ScoreBreakdown {
    // 1. Visual fidelity (weight 40%): combine PSNR delta, SSIM delta, and Oklab delta-E delta.
    let psnr_delta = (candidate.psnr_db - baseline.psnr_db) * 4.0; // +1 dB -> +4 pts
    let ssim_delta = (candidate.ssim - baseline.ssim) * 200.0; // +0.01 SSIM -> +2 pts
    let de_delta = (baseline.mean_oklab_de - candidate.mean_oklab_de) * 500.0; // -0.01 dE -> +5 pts
    let visual_score = (100.0 + (psnr_delta + ssim_delta + de_delta) / 3.0).clamp(0.0, 130.0);

    // 2. Vector efficiency (weight 20%): fewer SVG bytes & fewer curves score higher.
    let byte_ratio = if candidate.svg_bytes > 0 {
        baseline.svg_bytes as f64 / candidate.svg_bytes as f64
    } else {
        1.0
    };
    let curve_ratio = if candidate.curves > 0 && baseline.curves > 0 {
        baseline.curves as f64 / candidate.curves as f64
    } else {
        1.0
    };
    let eff_log = 20.0 * (0.5 * byte_ratio.log2() + 0.5 * curve_ratio.log2());
    let efficiency_score = (100.0 + eff_log).clamp(0.0, 130.0);

    // 3. Topology & numeric safety (weight 20%): hard fail gate.
    let topology_score = if candidate.topology_ok { 100.0 } else { 0.0 };

    // 4. Performance (weight 20%): log-scaled speedup (2x faster = 120, 2x slower = 80).
    let perf_ratio = if candidate.time_ms > 0.0 && baseline.time_ms > 0.0 {
        baseline.time_ms / candidate.time_ms
    } else {
        1.0
    };
    let perf_score = (100.0 + 20.0 * perf_ratio.log2()).clamp(0.0, 130.0);

    let total_score =
        0.40 * visual_score + 0.20 * efficiency_score + 0.20 * topology_score + 0.20 * perf_score;

    let verdict = if !candidate.topology_ok {
        ScoreVerdict::FailTopology
    } else if total_score >= 101.0 {
        ScoreVerdict::Improved
    } else if total_score >= 98.0 {
        ScoreVerdict::Equivalent
    } else {
        ScoreVerdict::Regression
    };

    ScoreBreakdown {
        visual_score,
        efficiency_score,
        topology_score,
        perf_score,
        total_score,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{Node, Region, Vec2};

    #[test]
    fn topology_passes_valid_and_catches_nan() {
        let mut vi = VectorImage {
            width: 10,
            height: 10,
            ..VectorImage::default()
        };
        for (x, y) in [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)] {
            vi.nodes.push(Node {
                pos: Vec2::new(x, y),
                init_pos: Vec2::new(x, y),
                ..Node::new()
            });
        }
        vi.regions.push(Region {
            id: 0,
            area: 50.0,
            node_indices: vec![0, 1, 2],
            ..Region::default()
        });
        assert!(check_topology(&vi).ok);

        vi.nodes[1].pos.x = f64::NAN;
        let rep = check_topology(&vi);
        assert!(!rep.ok);
        assert_eq!(rep.nan_or_inf_nodes, 1);
    }

    #[test]
    fn identical_images_score_perfect_metrics_and_100_baseline() {
        let img = vec![128u8; 16 * 16 * 4];
        let vis = compute_visual_metrics(&img, &img, 16, 16);
        assert_eq!(vis.mse, 0.0);
        assert_eq!(vis.psnr_db, 99.0);
        assert!((vis.ssim - 1.0).abs() < 1e-6);
        assert!(vis.mean_oklab_de < 1e-6);

        let m = FixtureMetrics {
            name: "sample".to_string(),
            width: 16,
            height: 16,
            preset: 2,
            time_ms: 10.0,
            shapes: 4,
            nodes: 40,
            curves: 12,
            svg_bytes: 1000,
            palette_colors: 3,
            topology_ok: true,
            psnr_db: vis.psnr_db,
            ssim: vis.ssim,
            mean_oklab_de: vis.mean_oklab_de,
            mse: vis.mse,
        };
        let sb = score_against_baseline(&m, &m);
        assert!((sb.total_score - 100.0).abs() < 1e-6);
        assert_eq!(sb.verdict, ScoreVerdict::Equivalent);
    }

    #[test]
    fn tsv_round_trip_preserves_fields() {
        let m = FixtureMetrics {
            name: "photo_grad".to_string(),
            width: 128,
            height: 128,
            preset: 7,
            time_ms: 42.5,
            shapes: 104,
            nodes: 4400,
            curves: 250,
            svg_bytes: 30004,
            palette_colors: 104,
            topology_ok: true,
            psnr_db: 36.1234,
            ssim: 0.987654,
            mean_oklab_de: 0.012345,
            mse: 15.25,
        };
        let parsed = FixtureMetrics::from_tsv_line(&m.to_tsv_line()).unwrap();
        assert_eq!(parsed.name, m.name);
        assert_eq!(parsed.svg_bytes, m.svg_bytes);
        assert_eq!(parsed.topology_ok, m.topology_ok);
        assert!((parsed.psnr_db - m.psnr_db).abs() < 1e-3);
    }
}
