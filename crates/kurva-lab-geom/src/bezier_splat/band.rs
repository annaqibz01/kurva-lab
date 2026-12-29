//! Narrow-band pixel extraction and warm-started cubic projection.

use kurva_lab_core::{Array2, Color4, PixelMap, Vec2, oklab, simd::SplatSoaView};

use super::BezierSplatParams;
use super::math::{
    eval_cubic, eval_cubic_d1, eval_cubic_d2, min_dist_sq_to_polyline, sample_cubic_polyline,
};

/// Per-edge Oklab color contrast between left and right faces.
#[derive(Clone, Copy)]
pub(super) struct EdgeContrast {
    pub cl_ok: [f32; 4],
    pub d_ok: [f32; 4],
    pub d_ok_sq: f32,
}

impl EdgeContrast {
    #[inline]
    pub(super) fn from_faces(cl_ok: [f32; 4], cr_ok: [f32; 4]) -> Self {
        let d_ok = [
            cr_ok[0] - cl_ok[0],
            cr_ok[1] - cl_ok[1],
            cr_ok[2] - cl_ok[2],
            cr_ok[3] - cl_ok[3],
        ];
        let d_ok_sq = d_ok[0] * d_ok[0] + d_ok[1] * d_ok[1] + d_ok[2] * d_ok[2] + d_ok[3] * d_ok[3];
        Self {
            cl_ok,
            d_ok,
            d_ok_sq,
        }
    }
}

/// Borrowed inputs for extracting a narrow band around one edge primitive.
#[derive(Clone, Copy)]
pub(super) struct BandInput<'a> {
    pub src_img: &'a Array2<Color4<u8>>,
    pub seg_map: &'a PixelMap,
    pub left_face: i32,
    pub right_face: i32,
    pub contrast: EdgeContrast,
    pub is_aa: bool,
    pub params: &'a BezierSplatParams,
}

/// Extracted narrow-band sample buffers reused across edges.
#[derive(Default)]
pub(super) struct BandSamples {
    pub px: Vec<f64>,
    pub py: Vec<f64>,
    pub t_tgt: Vec<f32>,
    pub wt: Vec<f32>,
}

impl BandSamples {
    pub(super) fn clear(&mut self) {
        self.px.clear();
        self.py.clear();
        self.t_tgt.clear();
        self.wt.clear();
    }
}

/// Per-worker scratch buffers for polyline sampling, projection, and sub-band evaluation.
#[derive(Default)]
pub(super) struct SplatScratch {
    pub pts: Vec<Vec2<f64>>,
    pub normals: Vec<Vec2<f64>>,
    pub band: BandSamples,
    pub sub_band: BandSamples,
    pub sd: Vec<f32>,
    pub w_ang: Vec<f32>,
    pub b1: Vec<f32>,
    pub b2: Vec<f32>,
    pub nx: Vec<f32>,
    pub ny: Vec<f32>,
    pub seg_hint: Vec<u16>,
    pub t_star: Vec<f64>,
}

impl SplatScratch {
    pub(super) fn resize_proj(&mut self, n: usize) {
        self.sd.resize(n, 0.0);
        self.w_ang.resize(n, 0.5);
        self.b1.resize(n, 0.0);
        self.b2.resize(n, 0.0);
        self.nx.resize(n, 0.0);
        self.ny.resize(n, 0.0);
        self.seg_hint.resize(n, 0);
        self.t_star.resize(n, 0.0);
    }

    #[inline]
    pub(super) fn soa_view<'a>(&'a self, band: &'a BandSamples) -> SplatSoaView<'a> {
        SplatSoaView {
            sd: &self.sd,
            w_ang: &self.w_ang,
            t_tgt: &band.t_tgt,
            wt: &band.wt,
            b1: &self.b1,
            b2: &self.b2,
            nx: &self.nx,
            ny: &self.ny,
        }
    }
}

fn polyline_bbox(pts: &[Vec2<f64>], pad: f64, w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in pts {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let x0 = (min_x - pad).floor().max(0.0) as usize;
    let y0 = (min_y - pad).floor().max(0.0) as usize;
    let x1 = (max_x + pad).ceil().min(w as f64) as usize;
    let y1 = (max_y + pad).ceil().min(h as f64) as usize;
    (x0, y0, x1, y1)
}

/// Lazily extracts narrow-band pixels for `cp` directly from `src_img`, computing
/// Rank-1 perceptual Oklab coverage targets and Cauchy IRLS weights.
/// Returns `true` if the band passes the minimum sample & selective mixed-pixel gate.
pub(super) fn extract_band_samples(
    cp: &[Vec2<f64>; 4],
    m: usize,
    inp: BandInput<'_>,
    pts: &mut Vec<Vec2<f64>>,
    normals: &mut Vec<Vec2<f64>>,
    out: &mut BandSamples,
) -> bool {
    let w = inp.src_img.width();
    let h = inp.src_img.height();
    let has_seg = inp.seg_map.width() == w && inp.seg_map.height() == h;
    let seg_data = inp.seg_map.map.data();
    let src_data = inp.src_img.data();

    sample_cubic_polyline(cp, m, pts, normals);
    let pad = inp.params.band_radius;
    let (x0, y0, x1, y1) = polyline_bbox(pts, pad, w, h);
    let r2 = pad * pad;
    let inv_d_ok_sq = 1.0 / inp.contrast.d_ok_sq;
    let inv_sigma_sq = 1.0 / (inp.params.cauchy_sigma * inp.params.cauchy_sigma).max(1e-6);

    out.clear();
    let mut mixed_count = 0usize;
    for y in y0..y1 {
        let py = y as f64 + 0.5;
        let row = y * w;
        for x in x0..x1 {
            let px = x as f64 + 0.5;
            let d2 = min_dist_sq_to_polyline(px, py, pts);
            if d2 > r2 {
                continue;
            }
            let idx = row + x;
            let seg_id = has_seg.then(|| seg_data[idx]);
            let Some(ownership_w) =
                pixel_ownership_weight(seg_id, inp.left_face, inp.right_face, d2)
            else {
                continue;
            };
            let (t_raw, cauchy_w) =
                project_oklab_sample(src_data[idx], inp.contrast, inv_d_ok_sq, inv_sigma_sq);
            if (0.10..=0.90).contains(&t_raw) {
                mixed_count += 1;
            }
            out.px.push(px);
            out.py.push(py);
            out.t_tgt.push(t_raw.clamp(-0.15, 1.15));
            out.wt.push(cauchy_w * ownership_w * inp.contrast.d_ok_sq);
        }
    }

    let count = out.px.len();
    if count < 4 {
        return false;
    }
    inp.is_aa || (mixed_count as f32 / count as f32) >= inp.params.min_mixed_frac
}

#[inline]
fn pixel_ownership_weight(
    seg_id: Option<i32>,
    left_face: i32,
    right_face: i32,
    d2: f64,
) -> Option<f32> {
    let Some(sid) = seg_id else {
        return Some(1.0);
    };
    if sid == left_face || sid == right_face {
        return Some(1.0);
    }
    // Reject far 3rd-region pixels at T-junctions; downweight near ones.
    (d2 <= 1.5 * 1.5).then_some(0.25)
}

#[inline]
fn project_oklab_sample(
    pixel: Color4<u8>,
    c: EdgeContrast,
    inv_d_ok_sq: f32,
    inv_sigma_sq: f32,
) -> (f32, f32) {
    let p_ok = oklab::bgra_u8_to_oklaba_f32(pixel);
    let v0 = p_ok[0] - c.cl_ok[0];
    let v1 = p_ok[1] - c.cl_ok[1];
    let v2 = p_ok[2] - c.cl_ok[2];
    let v3 = p_ok[3] - c.cl_ok[3];
    let dot = v0 * c.d_ok[0] + v1 * c.d_ok[1] + v2 * c.d_ok[2] + v3 * c.d_ok[3];
    let t_raw = dot * inv_d_ok_sq;
    let tc = t_raw.clamp(0.0, 1.0);
    let e0 = v0 - tc * c.d_ok[0];
    let e1 = v1 - tc * c.d_ok[1];
    let e2 = v2 - tc * c.d_ok[2];
    let e3 = v3 - tc * c.d_ok[3];
    let e_perp_sq = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
    let cauchy_w = 1.0 / (1.0 + e_perp_sq * inv_sigma_sq);
    (t_raw, cauchy_w)
}

/// Projects band points onto `cp` using warm-started segment windows plus one
/// Newton-Raphson closest-point polish on the exact cubic curve.
pub(super) fn project_band_to_cubic(
    cp: &[Vec2<f64>; 4],
    m: usize,
    band: &BandSamples,
    band_radius: f64,
    full_scan: bool,
    scratch: &mut SplatScratch,
) {
    let n = band.px.len();
    sample_cubic_polyline(cp, m, &mut scratch.pts, &mut scratch.normals);
    scratch.resize_proj(n);
    let inv_m = 1.0 / m as f64;
    let fallback_d2 = (band_radius + 0.5) * (band_radius + 0.5);

    for i in 0..n {
        let px = band.px[i];
        let py = band.py[i];
        let (start_k, end_k) = if full_scan {
            (0usize, m)
        } else {
            let h = scratch.seg_hint[i] as usize;
            (h.saturating_sub(2), (h + 3).min(m))
        };

        let (mut best_k, mut best_u, mut best_d2, mut best_d, mut best_n) =
            scan_polyline_window(px, py, start_k, end_k, &scratch.pts, &scratch.normals);

        if !full_scan && best_d2 > fallback_d2 {
            let (fk, fu, fd2, fd, fnrm) =
                scan_polyline_window(px, py, 0, m, &scratch.pts, &scratch.normals);
            if fd2 < best_d2 {
                best_k = fk;
                best_u = fu;
                best_d2 = fd2;
                best_d = fd;
                best_n = fnrm;
            }
        }

        let mut t = (best_k as f64 + best_u) * inv_m;
        if let Some((tc, d, nrm)) = newton_polish_closest(cp, px, py, t, best_d2) {
            t = tc;
            best_d = d;
            best_n = nrm;
        }

        let omt = 1.0 - t;
        scratch.seg_hint[i] = best_k as u16;
        scratch.t_star[i] = t;
        scratch.sd[i] = best_d as f32;
        scratch.nx[i] = best_n.x as f32;
        scratch.ny[i] = best_n.y as f32;
        // Anisotropic unit-square pixel half-width along normal angle theta.
        scratch.w_ang[i] = (0.5 * (best_n.x.abs() + best_n.y.abs())).max(0.5) as f32;
        scratch.b1[i] = (3.0 * omt * omt * t) as f32;
        scratch.b2[i] = (3.0 * omt * t * t) as f32;
    }
}

#[inline]
fn newton_polish_closest(
    cp: &[Vec2<f64>; 4],
    px: f64,
    py: f64,
    t: f64,
    best_d2: f64,
) -> Option<(f64, f64, Vec2<f64>)> {
    // One guarded Newton-Raphson step on exact cubic B(t) for C1 normal continuity.
    let b = eval_cubic(cp, t);
    let d1 = eval_cubic_d1(cp, t);
    let d2v = eval_cubic_d2(cp, t);
    let diff_x = b.x - px;
    let diff_y = b.y - py;
    let denom = d1.x * d1.x + d1.y * d1.y + diff_x * d2v.x + diff_y * d2v.y;
    if denom <= 1e-9 {
        return None;
    }
    let numer = diff_x * d1.x + diff_y * d1.y;
    let t_cand = (t - numer / denom).clamp(0.0, 1.0);
    let bc = eval_cubic(cp, t_cand);
    let ex = px - bc.x;
    let ey = py - bc.y;
    let d2_cand = ex * ex + ey * ey;
    if d2_cand > best_d2 + 1e-9 {
        return None;
    }
    let d1c = eval_cubic_d1(cp, t_cand);
    let l = (d1c.x * d1c.x + d1c.y * d1c.y).sqrt();
    if l <= 1e-9 {
        return None;
    }
    let inv_l = 1.0 / l;
    let nrm = Vec2::new(-d1c.y * inv_l, d1c.x * inv_l);
    Some((t_cand, ex * nrm.x + ey * nrm.y, nrm))
}

#[inline]
pub(super) fn scan_polyline_window(
    px: f64,
    py: f64,
    start_k: usize,
    end_k: usize,
    pts: &[Vec2<f64>],
    normals: &[Vec2<f64>],
) -> (usize, f64, f64, f64, Vec2<f64>) {
    let mut best_k = start_k;
    let mut best_u = 0.0_f64;
    let mut best_d2 = f64::INFINITY;
    let mut best_d = 0.0_f64;
    let mut best_n = Vec2::new(0.0, 0.0);

    for k in start_k..end_k {
        let nrm = normals[k];
        if nrm.x == 0.0 && nrm.y == 0.0 {
            continue;
        }
        let a = pts[k];
        let b = pts[k + 1];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len_sq = dx * dx + dy * dy;
        let u = if len_sq > 1e-18 {
            ((px - a.x) * dx + (py - a.y) * dy) / len_sq
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let ex = px - (a.x + u * dx);
        let ey = py - (a.y + u * dy);
        let d2 = ex * ex + ey * ey;
        if d2 < best_d2 {
            best_d2 = d2;
            best_k = k;
            best_u = u;
            best_d = ex * nrm.x + ey * nrm.y;
            best_n = nrm;
        }
    }
    (best_k, best_u, best_d2, best_d, best_n)
}
