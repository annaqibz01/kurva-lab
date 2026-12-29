//! Clean-room `clean_v2` shadow/halo segment feature extractor and collinearity rule (M3).
//!
//! Eliminates all dead legacy decision-tree branches (`f[0], f[1], f[5], f[22], f[41]`),
//! non-symmetric aspect ratio, and `1e100` sentinel leakage. Uses both perceptual Oklab
//! and linear-RGB+alpha convex blend collinearity so halos from both renderer types are
//! caught while preserving thin outlines, eye glints, and legitimate dark shadows.

use kurva_lab_core::{Color4, NEIGHBORS8_I, NEIGHBORS8_J, oklab};

use super::state::ExactSubPixelState;

/// Finite upper-bound sentinel for normalized color residual/distance features (replaces `1e100`).
const MAX_COLOR_DIST: f64 = 2.0;

/// Frozen `ShadowFeaturesV2` schema (18 features) for both open-source rules and future ONNX M3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowFeaturesV2 {
    pub log_num_pixels: f64,
    pub log_interior: f64,
    pub area_frac: f64,
    pub interior_bnd_ratio: f64,
    pub sym_aspect: f64,
    pub bbox_fill: f64,
    pub has_neighbors: f64,
    pub nb_count: f64,
    pub large_nb_count: f64,
    pub max_nb_area_ratio: f64,
    pub top2_contact_frac: f64,
    pub top2_min_contact_frac: f64,
    pub seg_alpha: f64,
    pub min_nb_de: f64,
    pub best_oklab_resid: f64,
    pub best_oklab_t: f64,
    pub best_oklab_span: f64,
    pub best_linrgb_resid: f64,
}

#[inline]
fn to_lin_rgba(c: [f32; 4]) -> [f64; 4] {
    [
        oklab::srgb_to_linear_f32(c[0].clamp(0.0, 1.0)) as f64,
        oklab::srgb_to_linear_f32(c[1].clamp(0.0, 1.0)) as f64,
        oklab::srgb_to_linear_f32(c[2].clamp(0.0, 1.0)) as f64,
        c[3].clamp(0.0, 1.0) as f64,
    ]
}

#[inline]
fn to_oklaba(c: [f32; 4]) -> [f64; 4] {
    let lab = oklab::bgra_f32_to_oklaba_f32(Color4::new(c[0], c[1], c[2], c[3]));
    [lab[0] as f64, lab[1] as f64, lab[2] as f64, lab[3] as f64]
}

/// Returns `(perpendicular_distance, projection_t_clamped, segment_span)` from `p` to `[a, b]`.
#[inline]
fn dist_to_segment_4(p: [f64; 4], a: [f64; 4], b: [f64; 4]) -> (f64, f64, f64) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2], p[3] - a[3]];
    let ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2] + ab[3] * ab[3];
    let span = ab_sq.sqrt();
    if ab_sq <= 1e-12 {
        let d = (ap[0] * ap[0] + ap[1] * ap[1] + ap[2] * ap[2] + ap[3] * ap[3]).sqrt();
        return (d, 0.0, 0.0);
    }
    let dot = ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2] + ap[3] * ab[3];
    let t = (dot / ab_sq).clamp(0.0, 1.0);
    let r0 = ap[0] - t * ab[0];
    let r1 = ap[1] - t * ab[1];
    let r2 = ap[2] - t * ab[2];
    let r3 = ap[3] - t * ab[3];
    ((r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3).sqrt(), t, span)
}

#[inline]
fn dist_4(a: [f64; 4], b: [f64; 4]) -> f64 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3).sqrt()
}

/// Pure first-principles anti-aliasing halo detector (`clean_v2` M3).
///
/// Flags a segment only when it is thin/small, sandwiched predominantly between two dominant
/// contrasting neighbors, and its mean color lies closely on the convex blend line between
/// those neighbors in either perceptual Oklab or linear RGB+alpha.
pub fn is_halo_segment_v2(f: &ShadowFeaturesV2) -> bool {
    // 1. Must be a thin/small segment with at least 2 distinct adjacent regions.
    if f.has_neighbors < 0.5 || f.nb_count < 2.0 {
        return false;
    }
    if f.area_frac > 0.04 || f.interior_bnd_ratio > 0.35 {
        return false;
    }

    // 2. Must primarily sit between two dominant neighbors (not an isolated dot or tip).
    if f.large_nb_count < 2.0 || f.top2_contact_frac < 0.70 || f.top2_min_contact_frac < 0.20 {
        return false;
    }

    // 3. Dominant neighbors must have meaningful perceptual contrast.
    if f.best_oklab_span < 0.08 {
        return false;
    }

    // 4. Exclude near-endpoints (noisy shades of A or B are not intermediate halos).
    if f.best_oklab_t < 0.08 || f.best_oklab_t > 0.92 {
        return false;
    }

    // Accept if color lies very close to EITHER Oklab OR linear-RGB blend line.
    let min_resid = f.best_oklab_resid.min(f.best_linrgb_resid);
    let rel_resid = min_resid / f.best_oklab_span.max(1e-6);

    min_resid <= 0.030 && rel_resid <= 0.16
}

type NeighborContacts = Vec<(usize, u32)>;

impl ExactSubPixelState {
    fn gather_weighted_neighbors(&self, n_seg: usize) -> (Vec<NeighborContacts>, Vec<[usize; 4]>) {
        let mut contacts: Vec<NeighborContacts> = vec![Vec::new(); n_seg];
        // [min_x, max_x, min_y, max_y]
        let mut bbox = vec![[self.w, 0, self.h, 0]; n_seg];
        for y in 0..self.h {
            for x in 0..self.w {
                let s = self.map[x + y * self.w];
                if s < 0 || s as usize >= n_seg {
                    continue;
                }
                let su = s as usize;
                bbox[su][0] = bbox[su][0].min(x);
                bbox[su][1] = bbox[su][1].max(x);
                bbox[su][2] = bbox[su][2].min(y);
                bbox[su][3] = bbox[su][3].max(y);
                for d in 0..8 {
                    let nx = x as i32 + NEIGHBORS8_I[d];
                    let ny = y as i32 + NEIGHBORS8_J[d];
                    if nx >= 0 && nx < self.w as i32 && ny >= 0 && ny < self.h as i32 {
                        let ns = self.map[nx as usize + ny as usize * self.w];
                        if ns >= 0 && ns != s && (ns as usize) < n_seg {
                            let nsu = ns as usize;
                            if let Some(entry) = contacts[su].iter_mut().find(|(id, _)| *id == nsu)
                            {
                                entry.1 += 1;
                            } else {
                                contacts[su].push((nsu, 1));
                            }
                        }
                    }
                }
            }
        }
        for list in &mut contacts {
            // Deterministic sort: descending contact count, tie-break ascending segment id.
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        (contacts, bbox)
    }

    fn compute_shadow_features_v2(
        &self,
        i: usize,
        contacts: &[(usize, u32)],
        bbox: [usize; 4],
        ok_colors: &[[f64; 4]],
        lin_colors: &[[f64; 4]],
    ) -> ShadowFeaturesV2 {
        let s = &self.segs[i];
        let total_px = (self.w * self.h).max(1) as f64;
        let bnd_len = s.boundary_pixels.len().max(1) as f64;

        let (bw, bh) = if bbox[1] >= bbox[0] && bbox[3] >= bbox[2] {
            (
                (bbox[1] - bbox[0] + 1) as f64,
                (bbox[3] - bbox[2] + 1) as f64,
            )
        } else {
            (1.0, 1.0)
        };
        let sym_aspect = bw.max(bh) / bw.min(bh).max(1.0);
        let bbox_fill = (s.num_pixels as f64 / (bw * bh).max(1.0)).clamp(0.0, 1.0);

        let nb_count = contacts.len();
        let has_neighbors = if nb_count >= 1 { 1.0 } else { 0.0 };
        let mut large_nb_count = 0usize;
        let mut max_nb_px = 0usize;
        let mut total_contact = 0u64;
        let mut min_nb_de = MAX_COLOR_DIST;

        let cs_ok = ok_colors[i];
        let cs_lin = lin_colors[i];

        for &(nb, cnt) in contacts {
            let ns = &self.segs[nb];
            if ns.interior_count >= 10 {
                large_nb_count += 1;
            }
            max_nb_px = max_nb_px.max(ns.num_pixels);
            total_contact += cnt as u64;
            let de = dist_4(cs_ok, ok_colors[nb]);
            if de < min_nb_de {
                min_nb_de = de;
            }
        }

        let (top2_contact_frac, top2_min_contact_frac) = if nb_count >= 2 && total_contact > 0 {
            let c1 = contacts[0].1 as f64;
            let c2 = contacts[1].1 as f64;
            let tc = total_contact as f64;
            ((c1 + c2) / tc, c1.min(c2) / tc)
        } else {
            (0.0, 0.0)
        };

        let mut best_oklab_resid = MAX_COLOR_DIST;
        let mut best_oklab_t = 0.0;
        let mut best_oklab_span = 0.0;
        let mut best_linrgb_resid = MAX_COLOR_DIST;

        let top_k = nb_count.min(3);
        if top_k >= 2 {
            for p in 0..top_k {
                for q in (p + 1)..top_k {
                    let a_id = contacts[p].0;
                    let b_id = contacts[q].0;
                    let (ok_r, ok_t, ok_span) =
                        dist_to_segment_4(cs_ok, ok_colors[a_id], ok_colors[b_id]);
                    if ok_r < best_oklab_resid {
                        best_oklab_resid = ok_r;
                        best_oklab_t = ok_t;
                        best_oklab_span = ok_span;
                    }
                    let (lin_r, _, _) =
                        dist_to_segment_4(cs_lin, lin_colors[a_id], lin_colors[b_id]);
                    if lin_r < best_linrgb_resid {
                        best_linrgb_resid = lin_r;
                    }
                }
            }
        }

        ShadowFeaturesV2 {
            log_num_pixels: (1.0 + s.num_pixels as f64).ln(),
            log_interior: (1.0 + s.interior_count as f64).ln(),
            area_frac: s.num_pixels as f64 / total_px,
            interior_bnd_ratio: s.interior_count as f64 / bnd_len,
            sym_aspect,
            bbox_fill,
            has_neighbors,
            nb_count: nb_count as f64,
            large_nb_count: large_nb_count as f64,
            max_nb_area_ratio: if nb_count > 0 {
                max_nb_px as f64 / s.num_pixels.max(1) as f64
            } else {
                0.0
            },
            top2_contact_frac,
            top2_min_contact_frac,
            seg_alpha: s.mean_color_f[3] as f64,
            min_nb_de: min_nb_de.min(MAX_COLOR_DIST),
            best_oklab_resid: best_oklab_resid.min(MAX_COLOR_DIST),
            best_oklab_t,
            best_oklab_span: best_oklab_span.min(MAX_COLOR_DIST),
            best_linrgb_resid: best_linrgb_resid.min(MAX_COLOR_DIST),
        }
    }

    pub(super) fn flag_shadow_segments_v2(&mut self) {
        let n_seg = (self.max_id + 1).max(0) as usize;
        if n_seg == 0 {
            return;
        }
        let (contacts, bbox) = self.gather_weighted_neighbors(n_seg);
        let ok_colors: Vec<[f64; 4]> = self.segs[..n_seg]
            .iter()
            .map(|s| to_oklaba(s.mean_color_f))
            .collect();
        let lin_colors: Vec<[f64; 4]> = self.segs[..n_seg]
            .iter()
            .map(|s| to_lin_rgba(s.mean_color_f))
            .collect();

        for i in 0..n_seg {
            let feat =
                self.compute_shadow_features_v2(i, &contacts[i], bbox[i], &ok_colors, &lin_colors);
            // Alpha safety guard: avoid dissolving translucent regions over transparent canvas.
            if feat.seg_alpha < 0.98 && contacts[i].len() >= 2 {
                let a0 = self.segs[contacts[i][0].0].mean_color_f[3] as f64;
                let a1 = self.segs[contacts[i][1].0].mean_color_f[3] as f64;
                if feat.seg_alpha + 0.05 < a0.min(a1) {
                    continue;
                }
            }
            if is_halo_segment_v2(&feat) {
                self.segs[i].flags |= 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_halo_features() -> ShadowFeaturesV2 {
        ShadowFeaturesV2 {
            log_num_pixels: 3.0,
            log_interior: 0.0,
            area_frac: 0.005,
            interior_bnd_ratio: 0.0,
            sym_aspect: 6.0,
            bbox_fill: 0.5,
            has_neighbors: 1.0,
            nb_count: 2.0,
            large_nb_count: 2.0,
            max_nb_area_ratio: 10.0,
            top2_contact_frac: 1.0,
            top2_min_contact_frac: 0.45,
            seg_alpha: 1.0,
            min_nb_de: 0.30,
            best_oklab_resid: 0.005,
            best_oklab_t: 0.5,
            best_oklab_span: 0.60,
            best_linrgb_resid: 0.01,
        }
    }

    #[test]
    fn aa_halo_between_two_dominant_regions_is_flagged() {
        assert!(is_halo_segment_v2(&base_halo_features()));
    }

    #[test]
    fn thin_black_outline_and_isolated_dot_and_large_shadow_are_preserved() {
        // Non-collinear thin black outline between red & white
        let mut outline = base_halo_features();
        outline.best_oklab_resid = 0.35;
        outline.best_linrgb_resid = 0.40;
        assert!(!is_halo_segment_v2(&outline));

        // Isolated eye-glint (1 neighbor)
        let mut glint = base_halo_features();
        glint.nb_count = 1.0;
        glint.large_nb_count = 1.0;
        assert!(!is_halo_segment_v2(&glint));

        // Large legitimate dark shadow
        let mut shadow = base_halo_features();
        shadow.interior_bnd_ratio = 0.80;
        assert!(!is_halo_segment_v2(&shadow));

        // Degenerate 0-neighbor segment
        let mut zero = base_halo_features();
        zero.has_neighbors = 0.0;
        zero.nb_count = 0.0;
        zero.min_nb_de = MAX_COLOR_DIST;
        assert!(!is_halo_segment_v2(&zero));
    }
}
