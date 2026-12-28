//! Cubic Bezier curve fitting along traced region contours matching `bezier_fitter.cpp`.

use kurva_lab_core::{CubicBezier2, CurveReference, Vec2, VectorImage};

/// Fits piecewise line/cubic Bezier references for all regions in `vi`.
pub fn fit_contours(vi: &mut VectorImage, max_error_sq: f64) {
    vi.bezier_curves.clear();

    for r_idx in 0..vi.regions.len() {
        let n = vi.regions[r_idx].node_indices.len();
        if n < 2 {
            continue;
        }
        let mut curve_refs = Vec::new();
        let node_indices = vi.regions[r_idx].node_indices.clone();
        let contour_elems = vi.regions[r_idx].contour_elements.clone();

        let mut i = 0usize;
        while i < n {
            let nbr = contour_elems
                .get(i)
                .map(|e| e.neighbor_region)
                .unwrap_or(-1);
            let mut end = i + 1;
            while end < n {
                let next_nbr = contour_elems
                    .get(end)
                    .map(|e| e.neighbor_region)
                    .unwrap_or(-1);
                if next_nbr != nbr || vi.nodes[node_indices[end]].node_type == 3 {
                    break;
                }
                end += 1;
            }

            let span_len = end - i;
            if span_len <= 1 {
                curve_refs.push(CurveReference {
                    index: i as i32,
                    curve_type: 0,
                    neighbor_region: nbr,
                    start_node: node_indices[i] as i32,
                    end_node: node_indices[end % n] as i32,
                    start_contour: i as i32,
                    end_contour: (end % n) as i32,
                });
            } else {
                let pts: Vec<Vec2<f64>> = (i..=end)
                    .map(|k| vi.nodes[node_indices[k % n]].pos)
                    .collect();
                let mut t = vec![0.0_f64; pts.len()];
                let denom = (pts.len() - 1) as f64;
                for (ti, idx) in t.iter_mut().zip(0..pts.len()) {
                    *ti = idx as f64 / denom;
                }
                let p0 = pts[0];
                let p_end = *pts.last().unwrap_or(&p0);
                let mut bez = CubicBezier2::default();
                let fitted = bez.fit_data_fixed_ends(&t, &pts, p0, p_end);
                let err_ok = fitted
                    && pts
                        .iter()
                        .zip(t.iter())
                        .all(|(p, &ti)| bez.eval(ti).dist_sq(*p) <= max_error_sq);

                if err_ok {
                    let c_idx = vi.bezier_curves.len() as i32;
                    vi.bezier_curves.push(bez);
                    curve_refs.push(CurveReference {
                        index: c_idx,
                        curve_type: 1,
                        neighbor_region: nbr,
                        start_node: node_indices[i] as i32,
                        end_node: node_indices[end % n] as i32,
                        start_contour: i as i32,
                        end_contour: (end % n) as i32,
                    });
                } else {
                    for k in i..end {
                        curve_refs.push(CurveReference {
                            index: k as i32,
                            curve_type: 0,
                            neighbor_region: nbr,
                            start_node: node_indices[k] as i32,
                            end_node: node_indices[(k + 1) % n] as i32,
                            start_contour: k as i32,
                            end_contour: ((k + 1) % n) as i32,
                        });
                    }
                }
            }
            i = end;
        }
        vi.regions[r_idx].curve_refs = curve_refs;
    }
}
