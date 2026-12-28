//! Exact cubic Bezier contour fitter matching `bezier_fitter.cpp`.
//!
//! Preserves:
//! - `k == 1 || k == 2`: 0.75/0.25 handle cubic with residual at `j = 0` only.
//! - `k == 3`: quadratic fit degree-elevated via power-basis coefficients.
//! - `k >= 4`: cubic least-squares fit (`dgemm_` / `dgetrf_` rounding order).
//! - Float-rounded geometric threshold ramp in `segment_contours`.

use kurva_lab_core::{CubicBezier2, CurveReference, QuadBezier2, Vec2, VectorImage};

#[derive(Debug, Clone)]
pub struct BezierFitterParams {
    pub max_iterations: usize,
    pub stat_thresh_initial: f64,
    pub stat_thresh_final: f64,
    pub ramp_fraction: f64,
}

impl Default for BezierFitterParams {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            stat_thresh_initial: 0.0001,
            stat_thresh_final: 0.5,
            ramp_fraction: 0.5,
        }
    }
}

fn follow_contour(vi: &VectorImage, r: usize, start: usize, dir: i32, match_type: i32) -> usize {
    let reg = &vi.regions[r];
    let n = reg.node_indices.len();
    if n == 0 {
        return start;
    }
    let mut cur = start as i32;
    for _ in 0..n {
        let idx = ((cur % n as i32) + n as i32) as usize % n;
        if vi.nodes[reg.node_indices[idx]].node_type != match_type {
            return idx;
        }
        cur += dir;
    }
    start
}

fn compute_data_and_time_ro(
    vi: &VectorImage,
    r: usize,
    s: usize,
    mut e: usize,
) -> (Vec<f64>, Vec<Vec2<f64>>) {
    let reg_nodes = &vi.regions[r].node_indices;
    let n = reg_nodes.len();
    while e < s {
        e += n;
    }
    if e <= s + 1 {
        return (Vec::new(), Vec::new());
    }
    let k = e - s - 1;
    let p0 = vi.nodes[reg_nodes[s % n]].pos;
    let p3 = vi.nodes[reg_nodes[e % n]].pos;
    let mut t_out = vec![0.0_f64; k];
    let mut pts_out = vec![Vec2::new(0.0, 0.0); k];
    for j in 0..k {
        let nid = reg_nodes[(s + 1 + j) % n];
        let pt = vi.nodes[nid].pos;
        pts_out[j] = pt;
        if j == 0 {
            t_out[0] = pt.sub(p0).norm();
        } else {
            t_out[j] = t_out[j - 1] + pt.sub(pts_out[j - 1]).norm();
        }
    }
    let mut total_len = t_out[k - 1] + p3.sub(pts_out[k - 1]).norm();
    if total_len == 0.0 {
        total_len = 1.0;
    }
    for t in &mut t_out {
        *t /= total_len;
    }
    (t_out, pts_out)
}

fn fit_bezier_curve(
    vi: &VectorImage,
    r: usize,
    s: usize,
    mut e: usize,
    mark_interior: bool,
) -> (CubicBezier2, f64) {
    let _ = mark_interior;
    let reg_nodes = &vi.regions[r].node_indices;
    let n = reg_nodes.len();
    let mut curve = CubicBezier2::default();
    if n == 0 {
        return (curve, 0.0);
    }
    while e < s {
        e += n;
    }
    curve.cp[0] = vi.nodes[reg_nodes[s % n]].pos;
    curve.cp[1] = vi.nodes[reg_nodes[(s + 1) % n]].pos;
    curve.cp[2] = vi.nodes[reg_nodes[(e + n - 1) % n]].pos;
    curve.cp[3] = vi.nodes[reg_nodes[e % n]].pos;

    let (t, pts) = compute_data_and_time_ro(vi, r, s, e);
    let k = pts.len();
    if k == 0 {
        return (curve, 0.0);
    }
    if k == 1 || k == 2 {
        let p0 = curve.cp[0];
        let p3 = curve.cp[3];
        curve.cp[1] = p0.scale(0.75).add(p3.scale(0.25));
        curve.cp[2] = p3.scale(0.75).add(p0.scale(0.25));
        curve.get_coefficients();
        // Original quirk (`spec 05 §2.6`): residual evaluated only at j = 0.
        let pred = p0.scale(1.0 - t[0]).add(p3.scale(t[0]));
        return (curve, pred.sub(pts[0]).norm_sq());
    }
    if k == 3 {
        let mut quad = QuadBezier2::default();
        quad.fit_data_fixed_ends(&t, &pts, curve.cp[0], curve.cp[3]);
        curve.coeffs[0] = quad.coeffs[0];
        curve.coeffs[1] = quad.coeffs[1];
        curve.coeffs[2] = quad.coeffs[2];
        curve.coeffs[3] = Vec2::new(0.0, 0.0);
        curve.set_coefficients();
        let sse: f64 = (0..k).map(|j| quad.eval(t[j]).sub(pts[j]).norm_sq()).sum();
        return (curve, sse);
    }
    curve.fit_data_fixed_ends(&t, &pts, curve.cp[0], curve.cp[3]);
    let sse: f64 = (0..k).map(|j| curve.eval(t[j]).sub(pts[j]).norm_sq()).sum();
    (curve, sse)
}

#[derive(Clone)]
struct Frag {
    start: usize,
    length: usize,
    next: Option<usize>,
    cost: f64,
    dirty: bool,
}

fn segment_contours(vi: &mut VectorImage, params: &BezierFitterParams) {
    let mut num_curves = 0usize;

    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n < 3 {
            continue;
        }
        for i in 0..n {
            if vi.nodes[vi.regions[r].node_indices[i]].node_type != 0 {
                continue;
            }
            let s = follow_contour(vi, r, i, -1, 0);
            let mut e = follow_contour(vi, r, i, 1, 0);
            while e <= s {
                e += n;
            }
            let span_len = e - s;
            if span_len == 0 {
                continue;
            }

            let mut frags: Vec<Frag> = (0..=span_len)
                .map(|k| Frag {
                    start: k,
                    length: 1,
                    next: if k < span_len { Some(k + 1) } else { None },
                    cost: 0.0,
                    dirty: true,
                })
                .collect();

            let mut thresh = params.stat_thresh_initial;
            let mut mult = 1.0_f64;
            if params.stat_thresh_initial > 0.0
                && params.stat_thresh_final > params.stat_thresh_initial
                && params.max_iterations > 0
            {
                let log_step = ((params.stat_thresh_final / params.stat_thresh_initial).ln()
                    / (params.max_iterations as f64 * params.ramp_fraction))
                    as f32;
                let mult_f = (log_step as f64).exp() as f32;
                mult = mult_f as f64;
            }

            for iter in 0..params.max_iterations {
                let mut f_idx = Some(0usize);
                while let Some(fi) = f_idx {
                    let Some(f2i) = frags[fi].next else { break };
                    if frags[f2i].next.is_none() {
                        break;
                    }
                    let c1 = frag_self_cost(vi, r, s, &mut frags[fi]);
                    let c2 = frag_self_cost(vi, r, s, &mut frags[f2i]);
                    let (_, cm) = fit_bezier_curve(
                        vi,
                        r,
                        s + frags[fi].start,
                        s + frags[fi].start + frags[fi].length + frags[f2i].length,
                        false,
                    );
                    if cm - (c1 + c2) < thresh {
                        frags[fi].length += frags[f2i].length;
                        frags[fi].next = frags[f2i].next;
                        frags[fi].dirty = true;
                    } else if frags[fi].length > 1
                        && (frag_dislike(vi, r, s, &mut frags[f2i], -1, 0)
                            - frag_dislike(vi, r, s, &mut frags[fi], 0, -1)
                            < 0.0)
                    {
                        frags[f2i].length += 1;
                        frags[f2i].start -= 1;
                        frags[fi].length -= 1;
                        frags[fi].dirty = true;
                        frags[f2i].dirty = true;
                    } else if frags[f2i].length > 1
                        && (frag_dislike(vi, r, s, &mut frags[fi], 0, 1)
                            - frag_dislike(vi, r, s, &mut frags[f2i], 1, 0)
                            < 0.0)
                    {
                        frags[fi].length += 1;
                        frags[f2i].length -= 1;
                        frags[f2i].start += 1;
                        frags[fi].dirty = true;
                        frags[f2i].dirty = true;
                    }
                    f_idx = frags[fi].next;
                }
                if (iter as f64) < params.max_iterations as f64 * params.ramp_fraction {
                    thresh *= mult;
                } else {
                    thresh = params.stat_thresh_final;
                }
            }

            let mut cur = s;
            let end_offset = span_len + 1;
            let mut f_idx = Some(0usize);
            while let Some(fi) = f_idx {
                let f_start = frags[fi].start;
                let f_next = frags[fi].next;
                let f_end = f_next.map(|ni| frags[ni].start).unwrap_or(end_offset);
                let cur_nid = vi.regions[r].node_indices[cur % n];
                vi.nodes[cur_nid].node_type = 5;
                if f_end > f_start + 1 {
                    let next_cur = cur + (f_end - f_start);
                    for j in (cur + 1)..next_cur {
                        let nid = vi.regions[r].node_indices[j % n];
                        vi.nodes[nid].curve_idx = num_curves as i32;
                        vi.nodes[nid].node_type = 1;
                    }
                    cur = next_cur;
                } else {
                    cur += 1;
                }
                num_curves += 1;
                f_idx = f_next;
            }
            let s_nid = vi.regions[r].node_indices[s % n];
            let e_nid = vi.regions[r].node_indices[e % n];
            vi.nodes[s_nid].node_type = 4;
            vi.nodes[e_nid].node_type = 4;
        }
    }

    vi.bezier_curves = vec![CubicBezier2::default(); num_curves];
}

fn frag_self_cost(vi: &mut VectorImage, r: usize, s: usize, f: &mut Frag) -> f64 {
    if f.dirty {
        let (_, cost) = fit_bezier_curve(vi, r, s + f.start, s + f.start + f.length, false);
        f.cost = cost;
        f.dirty = false;
    }
    f.cost
}

fn frag_dislike(vi: &mut VectorImage, r: usize, s: usize, f: &mut Frag, ds: i32, de: i32) -> f64 {
    let base = frag_self_cost(vi, r, s, f);
    let ns = (s as i32 + f.start as i32 + ds).max(0) as usize;
    let ne = (s as i32 + f.start as i32 + f.length as i32 + de).max(0) as usize;
    let (_, alt) = fit_bezier_curve(vi, r, ns, ne, false);
    let diff = base - alt;
    if ds < de { -diff } else { diff }
}

fn fit_all_bezier_curves(vi: &mut VectorImage) {
    use rayon::prelude::*;

    let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        for i in 0..n {
            let nid = vi.regions[r].node_indices[i];
            if vi.nodes[nid].node_type == 1 {
                let s = follow_contour(vi, r, i, -1, 1);
                let mut e = follow_contour(vi, r, i, 1, 1);
                while e <= s {
                    e += n;
                }
                let cidx = vi.nodes[nid].curve_idx;
                if cidx >= 0 && (cidx as usize) < vi.bezier_curves.len() {
                    jobs.push((r, s, e, cidx as usize));
                }
            }
        }
    }
    for &(r, s, e, _) in &jobs {
        let n = vi.regions[r].node_indices.len();
        let mut ee = e;
        while ee < s {
            ee += n;
        }
        if ee > s + 1 {
            let k = ee - s - 1;
            for j in 0..k {
                let nid = vi.regions[r].node_indices[(s + 1 + j) % n];
                vi.nodes[nid].node_type = 2;
            }
        }
    }
    if jobs.len() >= 16 {
        let vi_ref: &VectorImage = vi;
        let results: Vec<(usize, CubicBezier2)> = jobs
            .par_iter()
            .map(|&(r, s, e, cidx)| {
                let (curve, _) = fit_bezier_curve(vi_ref, r, s, e, false);
                (cidx, curve)
            })
            .collect();
        for (cidx, curve) in results {
            vi.bezier_curves[cidx] = curve;
        }
    } else {
        for (r, s, e, cidx) in jobs {
            let (curve, _) = fit_bezier_curve(vi, r, s, e, false);
            vi.bezier_curves[cidx] = curve;
        }
    }
}

fn build_curve_reference_arrays(vi: &mut VectorImage) {
    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n == 0 {
            vi.regions[r].curve_refs.clear();
            continue;
        }
        let mut start = 0usize;
        for i in 0..n {
            let idx = (n - i) % n;
            if vi.nodes[vi.regions[r].node_indices[idx]].node_type != 2 {
                start = idx;
                break;
            }
        }

        let mut refs = Vec::new();
        let mut i = start;
        while i < start + n {
            let prev_c = (i + n - 1) % n;
            let curr_c = i % n;
            let next_c = (i + 1) % n;
            let prev_n = vi.regions[r].node_indices[prev_c];
            let curr_n = vi.regions[r].node_indices[curr_c];
            let next_n = vi.regions[r].node_indices[next_c];
            let iro = vi.regions[r]
                .contour_elements
                .get(curr_c)
                .map(|e| e.neighbor_region)
                .unwrap_or(-1);

            if vi.nodes[curr_n].node_type == 2 {
                let mut end_c = curr_c;
                let mut end_n = curr_n;
                let mut guard = 0usize;
                while vi.nodes[end_n].node_type == 2 && guard <= n {
                    guard += 1;
                    i += 1;
                    end_c = i % n;
                    end_n = vi.regions[r].node_indices[end_c];
                }
                let cidx = vi.nodes[curr_n].curve_idx;
                let mut ctype = 1i32;
                if cidx >= 0 && (cidx as usize) < vi.bezier_curves.len() {
                    let p0 = vi.bezier_curves[cidx as usize].cp[0];
                    let np = vi.nodes[prev_n].pos;
                    if (p0.x - np.x).abs() <= 9.999_999_974_752_427e-7
                        && (p0.y - np.y).abs() <= 9.999_999_974_752_427e-7
                    {
                        ctype = 1;
                    } else {
                        ctype = 2;
                    }
                }
                refs.push(CurveReference {
                    index: cidx,
                    curve_type: ctype,
                    neighbor_region: iro,
                    start_node: prev_n as i32,
                    end_node: end_n as i32,
                    start_contour: prev_c as i32,
                    end_contour: end_c as i32,
                });
            } else if vi.nodes[next_n].node_type != 2 {
                refs.push(CurveReference {
                    index: curr_c as i32,
                    curve_type: 0,
                    neighbor_region: iro,
                    start_node: curr_n as i32,
                    end_node: next_n as i32,
                    start_contour: curr_c as i32,
                    end_contour: next_c as i32,
                });
                i += 1;
            } else {
                i += 1;
            }
        }
        vi.regions[r].curve_refs = refs;
    }
}

/// Runs the exact `BezierFitter` pipeline (`segmentContours -> fitBezierCurves -> buildCurveReferenceArrays`).
pub fn fit_contours_ex(vi: &mut VectorImage, params: &BezierFitterParams) {
    segment_contours(vi, params);
    fit_all_bezier_curves(vi);
    build_curve_reference_arrays(vi);
}

/// Convenience wrapper with default parameters.
pub fn fit_contours(vi: &mut VectorImage, _max_error_sq: f64) {
    fit_contours_ex(vi, &BezierFitterParams::default());
}
