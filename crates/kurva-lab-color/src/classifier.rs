//! Image type & palette mode decision-tree classifiers matching `classifier.cpp`.

/// Exact decision tree for image type/quality classification (`0x36c95d2c0`).
///
/// Pre-trained decision tree: kept flat intentionally to preserve exact branch parity.
pub fn classify_image_type_with_ext(f: &[f64; 20], ext: &str) -> &'static str {
    let is_ext_match = matches!(ext, ".bmp" | ".png" | ".jpeg" | ".tiff");
    if f[18] >= 0.0134977 {
        if f[5] >= 0.867741 {
            if f[2] >= 0.0124402 {
                if f[0] < 0.241446 {
                    if f[3] >= 0.183605 {
                        if f[7] >= 0.00268996 {
                            if f[15] < 1.19829 {
                                "logo_aa 1"
                            } else {
                                "photo 1"
                            }
                        } else {
                            "photo 1"
                        }
                    } else if f[2] >= 0.0225216 {
                        if f[2] >= 0.103327 {
                            "logo_aa 1"
                        } else {
                            "photo 1"
                        }
                    } else if f[5] >= 0.915114 {
                        if f[4] < 0.649337 {
                            "logo_aa 2"
                        } else if (f[13] as f32) < 80543.5 {
                            "photo 1"
                        } else {
                            "logo_aa 2"
                        }
                    } else {
                        "photo 1"
                    }
                } else if f[3] < 0.132534 {
                    "photo 1"
                } else {
                    "logo_aa 2"
                }
            } else if f[4] >= 0.984352 {
                "logo 2"
            } else if f[3] >= 0.091711 {
                "logo_aa 2"
            } else if f[7] >= 0.00301763 {
                "photo 1"
            } else {
                "logo_aa 2"
            }
        } else if f[18] < 0.0649332 {
            if f[15] >= 0.0323685 {
                if (f[10] as f32) < 9497.5 {
                    "photo 1"
                } else {
                    "logo_aa 1"
                }
            } else {
                "logo_aa 2"
            }
        } else {
            if f[0] >= 0.20806 {
                return if f[0] >= 0.928628 {
                    "logo_aa 0"
                } else {
                    "photo 1"
                };
            }
            if f[15] >= 0.158062 || f[4] >= 0.619184 || f[7] >= 0.00190362 {
                return "photo 1";
            }
            if f[1] >= 2.355e-05 {
                "photo 1"
            } else {
                "logo_aa 2"
            }
        }
    } else if f[4] >= 0.960049 {
        if f[18] >= 5.16e-07 {
            if f[0] < 0.380912 {
                if f[2] >= 0.00114401 {
                    "logo_aa 1"
                } else {
                    "logo_aa 2"
                }
            } else {
                "logo_aa 1"
            }
        } else if f[2] < 0.00130897 {
            "logo 2"
        } else {
            "logo_aa 2"
        }
    } else if f[2] >= 0.0197072 {
        if f[18] >= 0.00291393 {
            if f[12] < 2.63168 {
                return if f[2] >= 0.0540923 {
                    "logo_aa 1"
                } else {
                    "photo 1"
                };
            }
            if f[2] < 0.0380126 && f[0] < 0.400423 && f[3] < 0.136656 {
                return if f[8] < 0.000193388 {
                    "photo 1"
                } else {
                    "logo_aa 2"
                };
            }
            "logo_aa 1"
        } else if f[2] < 0.0285461 {
            if f[4] < 0.674069 {
                return if f[2] < 0.0238979 {
                    "logo_aa 2"
                } else {
                    "logo_aa 1"
                };
            }
            if f[18] < 0.00132773 && is_ext_match {
                "logo_aa 1"
            } else {
                "logo_aa 2"
            }
        } else {
            "logo_aa 1"
        }
    } else if f[18] >= 0.00219943 {
        if f[0] < 0.406237 && f[2] >= 0.0162755 {
            "photo 1"
        } else {
            "logo_aa 2"
        }
    } else if f[3] < 0.0923396 {
        if f[16] >= 0.111529 && f[11] < 0.00792502 {
            if (f[13] as f32) < 57.5 {
                "logo_aa 0"
            } else {
                "logo_aa 1"
            }
        } else {
            "logo_aa 2"
        }
    } else if f[2] >= 0.0111265 {
        if f[8] >= 0.000665414 {
            "logo_aa 1"
        } else if (f[9] as f32) >= 400368.0 {
            if f[19] >= 3.515e-07 {
                "logo_aa 2"
            } else {
                "logo_aa 1"
            }
        } else {
            "logo_aa 2"
        }
    } else {
        "logo_aa 2"
    }
}

/// Exact decision tree for palette mode classification (`0x36c95da40`).
///
/// Pre-trained decision tree: kept flat intentionally to preserve exact branch parity.
pub fn classify_palette_mode(f: &[f64; 62]) -> &'static str {
    if f[50] < 2.69034 {
        if f[50] >= 1.73555 {
            if f[51] < 995.704 && f[36] >= 2.5 {
                if f[39] >= 0.351533 {
                    if f[13] >= 0.938407 || f[50] < 2.52056 {
                        "13"
                    } else {
                        "4"
                    }
                } else {
                    "3"
                }
            } else {
                "2"
            }
        } else if f[51] < 217.677 && f[37] < 35.25 {
            "3"
        } else {
            "2"
        }
    } else if f[40] < 0.288933 {
        if f[39] >= 0.333629 {
            if f[15] >= 6.5 {
                return "4";
            }
            if f[12] >= 2.2514 {
                return "13";
            }
            if f[36] >= 3.5 {
                return if f[39] < 0.413465 { "3" } else { "4" };
            }
        }
        "3"
    } else if f[13] >= 2.04511 {
        if f[36] < 7.5 {
            if f[50] < 3.56775 {
                if f[51] >= 3296.27 {
                    return "2";
                }
            } else if f[41] < 0.160751 {
                return "5";
            }
        }
        "13"
    } else if f[15] >= 7.5 {
        if f[36] < 5.5 {
            return if f[41] < 0.136787 { "5" } else { "4" };
        }
        if f[3] >= 8.5 {
            return if f[44] < 0.129347 { "8" } else { "9" };
        }
        if f[16] >= 6.5 {
            return if f[42] < 0.313304 { "6" } else { "7" };
        }
        "13"
    } else {
        if f[51] >= 2004.84 {
            return if f[0] < 986.0 { "2" } else { "3" };
        }
        if f[36] >= 6.5 && f[10] < 1.24186 {
            return "8";
        }
        "13"
    }
}

use std::collections::BTreeSet;

use kurva_lab_core::{Array2, Color4, INV_255_F32, PixelSegmentation};

use crate::edge_image::{ColorHistogram, EdgeImage};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageCategory {
    Logo,
    LogoAa,
    Photo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetailLevel {
    High = 0,
    Medium = 1,
    Low = 2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageClassification {
    pub category: ImageCategory,
    pub quality: DetailLevel,
    pub image_type_tag: String,
    pub use_fixed_palette: bool,
    pub palette_num_colors: usize,
    pub palette_mode_tag: String,
}

impl ImageClassification {
    /// Returns the engine preset code (`0..=8`) matching `VmController::populateSettings`.
    pub fn preset_code(&self) -> usize {
        let d = self.quality as usize; // 0=high, 1=med, 2=low
        match self.category {
            ImageCategory::Logo => 2 - d,
            ImageCategory::LogoAa => 3 + (2 - d),
            ImageCategory::Photo => 6 + (2 - d),
        }
    }

    pub fn is_anti_aliased(&self) -> bool {
        self.category == ImageCategory::LogoAa
    }
}

pub fn parse_image_type_and_quality(tag: &str) -> (ImageCategory, DetailLevel) {
    let mut parts = tag.split_whitespace();
    let cat = match parts.next() {
        Some("logo") => ImageCategory::Logo,
        Some("logo_aa") => ImageCategory::LogoAa,
        _ => ImageCategory::Photo,
    };
    // Inverted mapping matching classifier.cpp:214-217:
    // tag "0" -> Low(2), "1" -> Medium(1), "2" -> High(0).
    let qual = match parts.next() {
        Some("0") => DetailLevel::Low,
        Some("2") => DetailLevel::High,
        _ => DetailLevel::Medium,
    };
    (cat, qual)
}

pub fn parse_palette_mode(tag: &str) -> (bool, usize) {
    if tag == "13" {
        return (false, 12);
    }
    match tag.parse::<usize>() {
        Ok(k) if (2..=12).contains(&k) => (true, k),
        _ => (false, 12),
    }
}

fn is_strong_edge(
    img: &Array2<Color4<u8>>,
    x: usize,
    y: usize,
    is_horiz: bool,
    thresh: f32,
    profile: &mut [f32; 5],
) -> bool {
    let mut lum = [0.0_f32; 6];
    for (i, slot) in lum.iter_mut().enumerate() {
        let sx = if is_horiz { x + i - 2 } else { x };
        let sy = if is_horiz { y } else { y + i - 2 };
        let p = img.get(sx, sy);
        let b = p.d[0] as f32 * INV_255_F32;
        let g = p.d[1] as f32 * INV_255_F32;
        let r = p.d[2] as f32 * INV_255_F32;
        *slot = 0.3 * r + 0.59 * g + 0.11 * b;
    }
    for i in 0..5 {
        profile[i] = lum[i + 1] - lum[i];
    }
    if profile[2] < 0.0 {
        for v in profile.iter_mut() {
            *v = -*v;
        }
    }
    for v in profile.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    let pre_center = profile[2];
    let mut max_val = profile[0];
    let mut sum = 0.0_f32;
    for &v in profile.iter() {
        if v > max_val {
            max_val = v;
        }
        sum += v;
    }
    if sum <= 0.0 {
        return false;
    }
    for v in profile.iter_mut() {
        *v /= sum;
    }
    max_val == pre_center && pre_center > thresh
}

fn compute_edge_profile_feature(img: &Array2<Color4<u8>>) -> [f32; 5] {
    let mut out = [0.0_f32; 5];
    let w = img.width();
    let h = img.height();
    if w < 6 || h < 6 {
        return out;
    }
    let mut count = 0usize;
    let mut prof = [0.0_f32; 5];
    for y in 2..=(h - 4) {
        for x in 2..=(w - 4) {
            if is_strong_edge(img, x, y, true, 0.1, &mut prof) {
                for i in 0..5 {
                    out[i] += prof[i];
                }
                count += 1;
            }
            if is_strong_edge(img, x, y, false, 0.1, &mut prof) {
                for i in 0..5 {
                    out[i] += prof[i];
                }
                count += 1;
            }
        }
    }
    if count > 0 {
        let inv = 1.0 / count as f32;
        for v in &mut out {
            *v *= inv;
        }
    }
    out
}

fn is_boundary8(k: usize, w: usize, h: usize, map: &[i32]) -> bool {
    let x = (k % w) as i32;
    let y = (k / w) as i32;
    let sid = map[k];
    for dy in -1..=1_i32 {
        let ny = y + dy;
        if ny < 0 || ny >= h as i32 {
            continue;
        }
        for dx in -1..=1_i32 {
            let nx = x + dx;
            if nx < 0 || nx >= w as i32 || (dx == 0 && dy == 0) {
                continue;
            }
            if map[nx as usize + ny as usize * w] != sid {
                return true;
            }
        }
    }
    false
}

struct EdgeFeatureStats {
    sum_sig0_sq: f64,
    sum_sig1_sq: f64,
    edge_prof: [f32; 5],
}

fn edge_features(img: &Array2<Color4<u8>>) -> EdgeFeatureStats {
    let w = img.width();
    let h = img.height();
    let mut sum_sig0_sq = 0.0_f64;
    let mut sum_sig1_sq = 0.0_f64;
    for y in 0..h {
        let (ym, yp) = if h == 1 {
            (0, 0)
        } else {
            (
                if y > 0 { y - 1 } else { 1 },
                if y + 1 < h { y + 1 } else { h - 2 },
            )
        };
        for x in 0..w {
            let (xm, xp) = if w == 1 {
                (0, 0)
            } else {
                (
                    if x > 0 { x - 1 } else { 1 },
                    if x + 1 < w { x + 1 } else { w - 2 },
                )
            };
            let pc = img.get(x, y).to_f32();
            let p0 = img.get(xm, y).to_f32();
            let p1 = img.get(xp, y).to_f32();
            let p2 = img.get(x, ym).to_f32();
            let p3 = img.get(x, yp).to_f32();
            let s0 =
                pc.dist_sq_f64(p0) + pc.dist_sq_f64(p1) + pc.dist_sq_f64(p2) + pc.dist_sq_f64(p3);
            let avg = Color4::new(
                0.25_f32 * (p0.d[0] + p1.d[0] + p2.d[0] + p3.d[0]),
                0.25_f32 * (p0.d[1] + p1.d[1] + p2.d[1] + p3.d[1]),
                0.25_f32 * (p0.d[2] + p1.d[2] + p2.d[2] + p3.d[2]),
                0.25_f32 * (p0.d[3] + p1.d[3] + p2.d[3] + p3.d[3]),
            );
            let s1 = pc.dist_sq_f64(avg);
            sum_sig0_sq += s0 * s0;
            sum_sig1_sq += s1 * s1;
        }
    }
    EdgeFeatureStats {
        sum_sig0_sq,
        sum_sig1_sq,
        edge_prof: compute_edge_profile_feature(img),
    }
}

struct ColorFeatureStats {
    peaks: Vec<Color4<u8>>,
    cap_peaks: usize,
    w0: f64,
    w1: f64,
    w2: f64,
    w3: f64,
}

fn color_features(img: &Array2<Color4<u8>>, edge: &EdgeImage) -> ColorFeatureStats {
    let mut hist = ColorHistogram::new(16);
    for (k, &px) in img.data().iter().enumerate() {
        hist.add_color(px, edge.get_edge_weight(k));
    }
    let w0 = hist.total_weight();
    let (mut peaks, _peak_weights) = hist.find_peaks_min_weight(true, 0.0);

    let hist_saved = hist.clone();
    let mut num_peaks = peaks.len();
    for &pk in &peaks {
        hist.zero_out_color(pk, false);
    }
    let w1 = hist.total_weight();

    hist = hist_saved.clone();
    let (w2, w3) = if num_peaks >= 1 {
        for &pk in &peaks {
            hist.zero_out_color(pk, true);
        }
        let w2 = hist.total_weight();
        hist = hist_saved;
        for i in 0..num_peaks {
            let ci = peaks[i].to_f32();
            for pk_j in peaks.iter().take(num_peaks).skip(i + 1) {
                let cj = pk_j.to_f32();
                let d = ci.dist_sq_f64(cj).sqrt();
                let n_samples = (d as f32 * 16.0_f32) as usize + 3;
                for s in 0..n_samples {
                    let t = if n_samples > 1 {
                        s as f32 / (n_samples - 1) as f32
                    } else {
                        0.0
                    };
                    let pt = Color4::new(
                        ci.d[0] + (cj.d[0] - ci.d[0]) * t,
                        ci.d[1] + (cj.d[1] - ci.d[1]) * t,
                        ci.d[2] + (cj.d[2] - ci.d[2]) * t,
                        ci.d[3] + (cj.d[3] - ci.d[3]) * t,
                    );
                    hist.zero_out_color(pt.to_u8(), false);
                }
            }
        }
        (w2, hist.total_weight())
    } else {
        peaks.push(Color4::new(0, 0, 0, 0));
        num_peaks = 1;
        (w0, w0)
    };

    ColorFeatureStats {
        peaks,
        cap_peaks: num_peaks.min(12),
        w0,
        w1,
        w2,
        w3,
    }
}

struct SegmentFeatureStats {
    mean_tot_err: f64,
    mean_bnd_err: f64,
    mean_int_err: f64,
    r_count: f64,
    unique_count: usize,
    kurtosis: f64,
    m2: f64,
    m4: f64,
}

fn segment_features(
    img: &Array2<Color4<u8>>,
    edge: &EdgeImage,
    pseg: &PixelSegmentation,
    peaks: &[Color4<u8>],
    cap_peaks: usize,
) -> SegmentFeatureStats {
    let w = img.width();
    let h = img.height();
    let n = w * h;
    let seg_map_data = pseg.seg_map.map.data();
    let has_seg_map = seg_map_data.len() == n;
    let mut unique_colors = BTreeSet::new();
    let mut bnd_err = 0.0_f64;
    let mut int_err = 0.0_f64;
    let mut tot_err = 0.0_f64;
    let mut bnd_cnt = 0usize;
    let mut int_cnt = 0usize;
    let mut w_sum = vec![[0.0_f64; 4]; cap_peaks];
    let mut w_tot = vec![0.0_f64; cap_peaks];
    let mut assigned = vec![0usize; n];

    for (k, &uc) in img.data().iter().enumerate() {
        unique_colors.insert(uc.pack_le());
        let cf = uc.to_f32();
        let wt = edge.get_edge_weight(k);

        // Preserve exact binary quirk (spec 01 §3.4 step 5): peak bytes cast directly to float [0..255]
        let mut best_p = 0usize;
        let mut best_d = 1e300_f64;
        for (p, pk) in peaks.iter().enumerate().take(cap_peaks) {
            let mut d = 0.0_f64;
            for c in 0..4 {
                let diff = cf.d[c] as f64 - (pk.d[c] as f32) as f64;
                d += diff * diff;
            }
            if d < best_d {
                best_d = d;
                best_p = p;
            }
        }
        assigned[k] = best_p;
        for c in 0..4 {
            w_sum[best_p][c] += wt * cf.d[c] as f64;
        }
        w_tot[best_p] += wt;

        let res2 = if has_seg_map {
            let sid = seg_map_data[k];
            if sid >= 0 && (sid as usize) < pseg.segments.len() {
                cf.dist_sq_f64(pseg.segments[sid as usize].mean_color)
            } else {
                0.0
            }
        } else {
            0.0
        };
        tot_err += res2;
        if has_seg_map && is_boundary8(k, w, h, seg_map_data) {
            bnd_err += res2;
            bnd_cnt += 1;
        } else {
            int_err += res2;
            int_cnt += 1;
        }
    }

    let mut centroid = vec![Color4::new(0.0_f32, 0.0, 0.0, 0.0); cap_peaks];
    for p in 0..cap_peaks {
        centroid[p] = if w_tot[p] > 0.0 {
            Color4::new(
                (w_sum[p][0] / w_tot[p]) as f32,
                (w_sum[p][1] / w_tot[p]) as f32,
                (w_sum[p][2] / w_tot[p]) as f32,
                (w_sum[p][3] / w_tot[p]) as f32,
            )
        } else {
            peaks[p].to_f32()
        };
    }

    // Residual moments & signed-sum kurtosis quirk (spec 01 §3.4 step 6)
    let mut m2 = 1e-6_f64;
    let mut m4 = 0.0_f64;
    let mut total_w = 0.0_f64;
    for (k, &uc) in img.data().iter().enumerate() {
        let cf = uc.to_f32();
        let wt = edge.get_edge_weight(k);
        let cen = centroid[assigned[k]];
        let s = (cf.d[0] - cen.d[0]) as f64
            + (cf.d[1] - cen.d[1]) as f64
            + (cf.d[2] - cen.d[2]) as f64
            + (cf.d[3] - cen.d[3]) as f64;
        let s2 = s * s;
        m2 += wt * s2;
        m4 += wt * s2 * s2;
        total_w += wt;
    }
    if total_w > 0.0 {
        m2 /= total_w;
        m4 /= total_w;
    }
    let kurtosis = if m2 > 0.0 { m4 / (m2 * m2) - 3.0 } else { -3.0 };

    SegmentFeatureStats {
        mean_tot_err: tot_err / n as f64,
        mean_bnd_err: if bnd_cnt > 0 {
            bnd_err / bnd_cnt as f64
        } else {
            0.0
        },
        mean_int_err: if int_cnt > 0 {
            int_err / int_cnt as f64
        } else {
            0.0
        },
        r_count: if has_seg_map {
            (seg_map_data.iter().copied().max().unwrap_or(-1) + 1) as f64
        } else {
            0.0
        },
        unique_count: unique_colors.len(),
        kurtosis,
        m2,
        m4,
    }
}

/// Exact 20-feature extractor matching `ParameterClassifier::computeFeatures` (`classifier.cpp:295-481`).
pub fn compute_image_features(
    img: &Array2<Color4<u8>>,
    edge: &EdgeImage,
    pseg: &PixelSegmentation,
) -> [f64; 20] {
    let mut f = [0.0_f64; 20];
    let n = img.width() * img.height();
    if n == 0 {
        return f;
    }

    let ef = edge_features(img);
    let cf = color_features(img, edge);
    let sf = segment_features(img, edge, pseg, &cf.peaks, cf.cap_peaks);

    f[0] = (ef.sum_sig0_sq / n as f64).sqrt();
    f[1] = (ef.sum_sig1_sq / n as f64).sqrt();
    f[2] = 0.5 * (ef.edge_prof[0] + ef.edge_prof[4]) as f64;
    f[3] = 0.5 * (ef.edge_prof[1] + ef.edge_prof[3]) as f64;
    f[4] = ef.edge_prof[2] as f64;
    f[5] = if sf.mean_int_err + sf.mean_bnd_err > 0.0 {
        sf.mean_bnd_err / (sf.mean_int_err + sf.mean_bnd_err)
    } else {
        0.0
    };
    f[6] = sf.mean_tot_err;
    f[7] = sf.mean_bnd_err;
    f[8] = sf.mean_int_err;
    f[9] = n as f64;
    f[10] = sf.r_count;
    f[11] = sf.r_count / n as f64;
    f[12] = sf.r_count / (n as f64).sqrt();
    f[13] = sf.unique_count as f64;
    f[14] = sf.kurtosis;
    f[15] = sf.m2;
    f[16] = sf.m4;
    f[17] = if cf.w0 > 0.0 { cf.w1 / cf.w0 } else { 0.0 };
    f[18] = if cf.w0 > 0.0 { cf.w2 / cf.w0 } else { 0.0 };
    f[19] = if cf.w0 > 0.0 { cf.w3 / cf.w0 } else { 0.0 };
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inverted_quality_and_preset_codes() {
        assert_eq!(
            parse_image_type_and_quality("logo 2"),
            (ImageCategory::Logo, DetailLevel::High)
        );
        assert_eq!(
            parse_image_type_and_quality("logo_aa 1"),
            (ImageCategory::LogoAa, DetailLevel::Medium)
        );
        assert_eq!(
            parse_image_type_and_quality("photo 0"),
            (ImageCategory::Photo, DetailLevel::Low)
        );
        let cls = ImageClassification {
            category: ImageCategory::Photo,
            quality: DetailLevel::High,
            image_type_tag: "photo 2".to_string(),
            use_fixed_palette: false,
            palette_num_colors: 12,
            palette_mode_tag: "13".to_string(),
        };
        assert_eq!(cls.preset_code(), 8);
        assert!(!cls.is_anti_aliased());
        assert_eq!(parse_palette_mode("4"), (true, 4));
        assert_eq!(parse_palette_mode("13"), (false, 12));
    }

    #[test]
    fn computes_image_features_on_solid_and_split_image() {
        let mut img = Array2::default();
        img.reset(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                let c = if x < 4 {
                    Color4::new(0, 0, 255, 255)
                } else {
                    Color4::new(255, 255, 255, 255)
                };
                *img.get_mut(x, y) = c;
            }
        }
        let mut edge = EdgeImage::default();
        edge.update(&img);
        let pseg = PixelSegmentation::default();
        let f = compute_image_features(&img, &edge, &pseg);
        assert_eq!(f[9], 64.0);
        assert_eq!(f[13], 2.0);
        assert!(f[0] > 0.0);
    }
}
