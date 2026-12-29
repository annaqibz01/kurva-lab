//! Internal seam G1 tangent smoothing and sub-pixel junction relaxation.

use kurva_lab_core::{Array2, Color4, EdgePrimitive, PixelMap, Vec2, VectorGraph, oklab};
use rayon::prelude::*;

use crate::geom_util::clamp_radial;

use super::BezierSplatParams;
use super::band::EdgeContrast;
use super::math::{eval_cubic, eval_cubic_d1, make_line_cubic, solve_spd_2x2};

/// Read-only context for junction relaxation.
#[derive(Clone, Copy)]
pub(super) struct JunctionCtx<'a> {
    pub src_img: &'a Array2<Color4<u8>>,
    pub seg_map: &'a PixelMap,
    pub face_oklab: &'a [[f32; 4]],
    pub init_areas: &'a [f64],
    pub is_aa: bool,
    pub params: &'a BezierSplatParams,
}

use super::band::{BandInput, SplatScratch, extract_band_samples, project_band_to_cubic};
use super::edge_pass::resolve_effective_faces;
use super::math::{approx_control_poly_len, box_filter_alpha, smoothstep_alpha};

/// Context for pixel-gated internal seam G1 tangent smoothing.
#[derive(Clone, Copy)]
pub(super) struct SeamCtx<'a> {
    pub src_img: &'a Array2<Color4<u8>>,
    pub seg_map: &'a PixelMap,
    pub face_oklab: &'a [[f32; 4]],
    pub face_parent: &'a [i32],
    pub is_aa: bool,
    pub params: &'a BezierSplatParams,
}

fn eval_band_mse(
    cp: &[Vec2<f64>; 4],
    m: usize,
    band: &super::band::BandSamples,
    band_radius: f64,
    inv_tau: f32,
    use_box_filter: bool,
    scratch: &mut SplatScratch,
) -> Option<f64> {
    project_band_to_cubic(cp, m, band, band_radius, true, scratch);
    let mut err_sum = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for i in 0..band.t_tgt.len() {
        let a = if use_box_filter {
            box_filter_alpha(scratch.sd[i], scratch.w_ang[i])
        } else {
            smoothstep_alpha(scratch.sd[i], scratch.w_ang[i], inv_tau)
        };
        let r = (a - band.t_tgt[i]) as f64;
        let w = band.wt[i] as f64;
        err_sum += w * r * r;
        w_sum += w;
    }
    (w_sum > 1e-9).then_some(err_sum / w_sum)
}

struct SeamBands<'a> {
    ma: usize,
    mb: usize,
    band_a: &'a super::band::BandSamples,
    band_b: &'a super::band::BandSamples,
    band_radius: f64,
    inv_tau: f32,
    use_box_filter: bool,
}

fn eval_pair_mse_cached(
    ca: &[Vec2<f64>; 4],
    cb: &[Vec2<f64>; 4],
    sb: &SeamBands<'_>,
    scratch: &mut SplatScratch,
) -> Option<f64> {
    let ea = eval_band_mse(
        ca,
        sb.ma,
        sb.band_a,
        sb.band_radius,
        sb.inv_tau,
        sb.use_box_filter,
        scratch,
    )?;
    let eb = eval_band_mse(
        cb,
        sb.mb,
        sb.band_b,
        sb.band_radius,
        sb.inv_tau,
        sb.use_box_filter,
        scratch,
    )?;
    Some(0.5 * (ea + eb))
}

/// Smooths gentle tangent kinks at internal seam nodes within each `SharedEdge`,
/// accepting a blend only when local narrow-band Oklab coverage MSE strictly improves.
pub(super) fn relax_internal_seams_g1(graph: &mut VectorGraph, ctx: SeamCtx<'_>) {
    if !ctx.params.enable_seam_g1 || !ctx.is_aa {
        return;
    }
    let inv_tau = (1.0 / ctx.params.init_tau_aa.max(ctx.params.min_tau)) as f32;
    let mut scratch = SplatScratch::default();
    let nodes = &mut graph.nodes;

    for edge in &mut graph.edges {
        let len = edge.fitted_segments.len();
        if len < 2 {
            continue;
        }
        let Some((eff_l, eff_r)) = resolve_effective_faces(edge, ctx.face_parent) else {
            continue;
        };
        let (Some(&cl_ok), Some(&cr_ok)) = (
            ctx.face_oklab.get(eff_l as usize),
            ctx.face_oklab.get(eff_r as usize),
        ) else {
            continue;
        };
        let contrast = EdgeContrast::from_faces(cl_ok, cr_ok);
        if contrast.d_ok_sq < ctx.params.min_delta_e * ctx.params.min_delta_e {
            continue;
        }
        let band_inp = BandInput {
            src_img: ctx.src_img,
            seg_map: ctx.seg_map,
            left_face: eff_l,
            right_face: eff_r,
            contrast,
            is_aa: true,
            params: ctx.params,
        };
        for k in 0..(len - 1) {
            let (left_slice, right_slice) = edge.fitted_segments.split_at_mut(k + 1);
            let (
                EdgePrimitive::Cubic {
                    curve: ca,
                    end_node: ea,
                    ..
                },
                EdgePrimitive::Cubic {
                    curve: cb,
                    start_node: sb,
                    ..
                },
            ) = (&mut left_slice[k], &mut right_slice[0])
            else {
                continue;
            };
            if *ea != *sb || *ea == edge.start_node || *ea == edge.end_node {
                continue;
            }
            let pair_ctx = SeamPairCtx {
                seam_max_disp: ctx.params.seam_max_disp,
                band_inp,
                inv_tau,
            };
            apply_seam_g1_pair_gated(nodes, *ea, ca, cb, pair_ctx, &mut scratch);
        }
    }
}

#[derive(Clone, Copy)]
struct SeamPairCtx<'a> {
    seam_max_disp: f64,
    band_inp: BandInput<'a>,
    inv_tau: f32,
}

fn apply_seam_g1_pair_gated(
    nodes: &mut [kurva_lab_core::Node],
    seam_id: kurva_lab_core::NodeId,
    ca: &mut kurva_lab_core::CubicBezier2,
    cb: &mut kurva_lab_core::CubicBezier2,
    pctx: SeamPairCtx<'_>,
    scratch: &mut SplatScratch,
) {
    let tin = ca.cp[3].sub(ca.cp[2]);
    let tout = cb.cp[1].sub(cb.cp[0]);
    let (lin, lout) = (tin.norm(), tout.norm());
    if lin <= 0.5 || lout <= 0.5 {
        return;
    }
    let uin = tin.scale(1.0 / lin);
    let uout = tout.scale(1.0 / lout);
    let cos_ang = uin.dot(uout);
    if cos_ang <= 0.95 || cos_ang >= 0.999 {
        return;
    }
    let avg_dir = uin.add(uout);
    let avg_len = avg_dir.norm();
    if avg_len <= 1e-6 {
        return;
    }
    let u = avg_dir.scale(1.0 / avg_len);

    let ma = (approx_control_poly_len(&ca.cp).ceil() as usize).clamp(8, 24);
    let mb = (approx_control_poly_len(&cb.cp).ceil() as usize).clamp(8, 24);
    let mut band_a = std::mem::take(&mut scratch.band);
    let mut band_b = std::mem::take(&mut scratch.sub_band);
    let ok_a = extract_band_samples(
        &ca.cp,
        ma,
        pctx.band_inp,
        &mut scratch.pts,
        &mut scratch.normals,
        &mut band_a,
    );
    let ok_b = ok_a
        && extract_band_samples(
            &cb.cp,
            mb,
            pctx.band_inp,
            &mut scratch.pts,
            &mut scratch.normals,
            &mut band_b,
        );
    if !ok_b {
        scratch.band = band_a;
        scratch.sub_band = band_b;
        return;
    }

    let sb = SeamBands {
        ma,
        mb,
        band_a: &band_a,
        band_b: &band_b,
        band_radius: pctx.band_inp.params.band_radius,
        inv_tau: pctx.inv_tau,
        use_box_filter: pctx.band_inp.params.use_box_filter_seam_g1,
    };
    let Some(base_mse) = eval_pair_mse_cached(&ca.cp, &cb.cp, &sb, scratch) else {
        scratch.band = band_a;
        scratch.sub_band = band_b;
        return;
    };

    let nid = seam_id.0 as usize;
    let init_pos = nodes[nid].init_pos;
    let seam_mid = ca.cp[2].add(cb.cp[1]).scale(0.5);

    for alpha in [0.35_f64, 0.18, 0.08] {
        let dir_in = uin.scale(1.0 - alpha).add(u.scale(alpha));
        let dir_out = uout.scale(1.0 - alpha).add(u.scale(alpha));
        let (n_in, n_out) = (dir_in.norm(), dir_out.norm());
        if n_in <= 1e-6 || n_out <= 1e-6 {
            continue;
        }
        let seam_blend = alpha * 0.5;
        let raw_seam = ca.cp[3]
            .scale(1.0 - seam_blend)
            .add(seam_mid.scale(seam_blend));
        let new_seam = clamp_radial(raw_seam, init_pos, pctx.seam_max_disp);

        let mut cand_a = ca.cp;
        let mut cand_b = cb.cp;
        cand_a[3] = new_seam;
        cand_b[0] = new_seam;
        cand_a[2] = new_seam.sub(dir_in.scale(lin / n_in));
        cand_b[1] = new_seam.add(dir_out.scale(lout / n_out));

        if let Some(cand_mse) = eval_pair_mse_cached(&cand_a, &cand_b, &sb, scratch)
            && cand_mse < base_mse
        {
            nodes[nid].pos = new_seam;
            ca.cp = cand_a;
            cb.cp = cand_b;
            ca.get_coefficients();
            cb.get_coefficients();
            break;
        }
    }
    scratch.band = band_a;
    scratch.sub_band = band_b;
}

/// Computes an incident-edge signed shoelace check to verify no face sharing `nid`
/// flips sign or collapses below 30% of its initial area.
fn incident_faces_safe(graph: &VectorGraph, faces: &[usize], init_areas: &[f64]) -> bool {
    for &f in faces {
        let Some(&a0) = init_areas.get(f) else {
            continue;
        };
        if a0.abs() < 0.5 {
            continue;
        }
        let a1 = graph.face_signed_area(f);
        if a1 * a0 <= 0.0 || a1.abs() < a0.abs() * 0.30 {
            return false;
        }
    }
    true
}

struct JunctionIncidence {
    inc_prims: Vec<Vec<(usize, usize, bool)>>,
    inc_faces: Vec<Vec<usize>>,
    edge_deg: Vec<usize>,
}

fn build_incidence(graph: &VectorGraph) -> JunctionIncidence {
    let n_nodes = graph.nodes.len();
    let mut inc_prims: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); n_nodes];
    let mut inc_faces: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut edge_deg = vec![0usize; n_nodes];

    for (ei, edge) in graph.edges.iter().enumerate() {
        if edge.is_closed_loop {
            continue;
        }
        let s = edge.start_node.0 as usize;
        let e = edge.end_node.0 as usize;
        if s < n_nodes {
            edge_deg[s] += 1;
        }
        if e < n_nodes {
            edge_deg[e] += 1;
        }
        for &f in &[edge.left_face, edge.right_face] {
            if f >= 0 {
                let fu = f as usize;
                if s < n_nodes && !inc_faces[s].contains(&fu) {
                    inc_faces[s].push(fu);
                }
                if e < n_nodes && !inc_faces[e].contains(&fu) {
                    inc_faces[e].push(fu);
                }
            }
        }
        for (pi, prim) in edge.fitted_segments.iter().enumerate() {
            let (sn, en) = match prim {
                EdgePrimitive::Line {
                    start_node,
                    end_node,
                }
                | EdgePrimitive::Cubic {
                    start_node,
                    end_node,
                    ..
                } => (start_node.0 as usize, end_node.0 as usize),
            };
            if sn == s && sn < n_nodes {
                inc_prims[sn].push((ei, pi, true));
            }
            if en == e && en < n_nodes {
                inc_prims[en].push((ei, pi, false));
            }
        }
    }
    JunctionIncidence {
        inc_prims,
        inc_faces,
        edge_deg,
    }
}

#[derive(Default)]
struct NormalEq2 {
    h00: f64,
    h01: f64,
    h11: f64,
    g0: f64,
    g1: f64,
    used: usize,
    mixed: usize,
}

fn accum_junction_prim(
    graph: &VectorGraph,
    ctx: JunctionCtx<'_>,
    entry: (usize, usize, bool),
    inv_tau: f32,
    inv_sigma_sq: f32,
    eq: &mut NormalEq2,
) {
    let (ei, pi, is_start) = entry;
    let edge = &graph.edges[ei];
    if edge.is_border || edge.left_face < 0 || edge.right_face < 0 {
        return;
    }
    let (lf, rf) = (edge.left_face as usize, edge.right_face as usize);
    let (Some(&cl_ok), Some(&cr_ok)) = (ctx.face_oklab.get(lf), ctx.face_oklab.get(rf)) else {
        return;
    };
    let c = EdgeContrast::from_faces(cl_ok, cr_ok);
    if c.d_ok_sq < ctx.params.min_delta_e * ctx.params.min_delta_e {
        return;
    }

    let cp = match &edge.fitted_segments[pi] {
        EdgePrimitive::Line {
            start_node,
            end_node,
        } => {
            make_line_cubic(
                graph.nodes[start_node.0 as usize].pos,
                graph.nodes[end_node.0 as usize].pos,
            )
            .cp
        }
        EdgePrimitive::Cubic { curve, .. } => curve.cp,
    };
    let t_samples = if is_start {
        [0.05, 0.18, 0.30]
    } else {
        [0.70, 0.82, 0.95]
    };

    let img_w = ctx.src_img.width();
    let img_h = ctx.src_img.height();
    let has_seg = ctx.seg_map.width() == img_w && ctx.seg_map.height() == img_h;
    let src_data = ctx.src_img.data();
    let seg_data = ctx.seg_map.map.data();

    for t in t_samples {
        let pt = eval_cubic(&cp, t);
        let d1 = eval_cubic_d1(&cp, t);
        let l = d1.norm();
        if l <= 1e-6 {
            continue;
        }
        let (nx, ny) = (-d1.y / l, d1.x / l);
        let w_ang = 0.5 * (nx.abs() + ny.abs());
        let b_end = if is_start {
            let omt = 1.0 - t;
            omt * omt * omt
        } else {
            t * t * t
        };

        let (cx, cy) = (pt.x.floor() as i32, pt.y.floor() as i32);
        for dy in -1..=1 {
            let yy = cy + dy;
            if yy < 0 || yy >= img_h as i32 {
                continue;
            }
            for dx in -1..=1 {
                let xx = cx + dx;
                if xx < 0 || xx >= img_w as i32 {
                    continue;
                }
                let idx = yy as usize * img_w + xx as usize;
                if has_seg && seg_data[idx] != edge.left_face && seg_data[idx] != edge.right_face {
                    continue;
                }
                let sd = (xx as f64 + 0.5 - pt.x) * nx + (yy as f64 + 0.5 - pt.y) * ny;
                if sd.abs() > 1.75 {
                    continue;
                }
                accum_junction_pixel(
                    src_data[idx],
                    c,
                    JunctionSampleParams {
                        inv_sigma_sq,
                        inv_tau,
                        w_ang,
                        sd,
                        nx,
                        ny,
                        b_end,
                    },
                    eq,
                );
            }
        }
    }
}

struct JunctionSampleParams {
    inv_sigma_sq: f32,
    inv_tau: f32,
    w_ang: f64,
    sd: f64,
    nx: f64,
    ny: f64,
    b_end: f64,
}

fn accum_junction_pixel(
    pixel: Color4<u8>,
    c: EdgeContrast,
    sp: JunctionSampleParams,
    eq: &mut NormalEq2,
) {
    let p_ok = oklab::bgra_u8_to_oklaba_f32(pixel);
    let v0 = p_ok[0] - c.cl_ok[0];
    let v1 = p_ok[1] - c.cl_ok[1];
    let v2 = p_ok[2] - c.cl_ok[2];
    let v3 = p_ok[3] - c.cl_ok[3];
    let t_raw = (v0 * c.d_ok[0] + v1 * c.d_ok[1] + v2 * c.d_ok[2] + v3 * c.d_ok[3]) / c.d_ok_sq;
    if (0.10..=0.90).contains(&t_raw) {
        eq.mixed += 1;
    }
    let tc = t_raw.clamp(0.0, 1.0);
    let e0 = v0 - tc * c.d_ok[0];
    let e1 = v1 - tc * c.d_ok[1];
    let e2 = v2 - tc * c.d_ok[2];
    let e3 = v3 - tc * c.d_ok[3];
    let ep2 = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
    let wt = ((1.0 / (1.0 + ep2 * sp.inv_sigma_sq)) * c.d_ok_sq) as f64;
    let inv_span = 0.5 * (sp.inv_tau as f64) / sp.w_ang.max(0.5);
    let u_raw = 0.5 + sp.sd * inv_span;
    if u_raw <= 0.0 || u_raw >= 1.0 {
        eq.used += 1;
        return;
    }
    let alpha = u_raw * u_raw * (3.0 - 2.0 * u_raw);
    let r = alpha - (t_raw.clamp(-0.15, 1.15) as f64);
    let da_dd = 6.0 * u_raw * (1.0 - u_raw) * inv_span;
    let (jx, jy) = (-sp.nx * da_dd * sp.b_end, -sp.ny * da_dd * sp.b_end);
    eq.h00 += wt * jx * jx;
    eq.h01 += wt * jx * jy;
    eq.h11 += wt * jy * jy;
    eq.g0 += wt * r * jx;
    eq.g1 += wt * r * jy;
    eq.used += 1;
}

fn propose_junction_step(
    graph: &VectorGraph,
    ctx: JunctionCtx<'_>,
    nid: usize,
    inc_prims: &[(usize, usize, bool)],
    inv_tau: f32,
    inv_sigma_sq: f32,
) -> Option<(usize, Vec2<f64>)> {
    let p_cur = graph.nodes[nid].pos;
    let mut eq = NormalEq2 {
        h00: 0.1,
        h11: 0.1,
        ..NormalEq2::default()
    };
    for &entry in inc_prims {
        accum_junction_prim(graph, ctx, entry, inv_tau, inv_sigma_sq, &mut eq);
    }
    if eq.used < 4 || (!ctx.is_aa && eq.mixed < 2) {
        return None;
    }
    let (sx, sy) = solve_spd_2x2(eq.h00, eq.h01, eq.h11, -eq.g0, -eq.g1)?;
    let cand = clamp_radial(
        Vec2::new(p_cur.x + sx * 0.5, p_cur.y + sy * 0.5),
        graph.nodes[nid].init_pos,
        ctx.params.junction_max_disp,
    );
    let dp = cand.sub(p_cur);
    if dp.norm() < ctx.params.stop_step_px {
        return None;
    }
    let pred_gain = -(eq.g0 * dp.x + eq.g1 * dp.y)
        - 0.5 * (eq.h00 * dp.x * dp.x + 2.0 * eq.h01 * dp.x * dp.y + eq.h11 * dp.y * dp.y);
    (pred_gain > 1e-5).then_some((nid, dp))
}

fn commit_junction_moves(
    graph: &mut VectorGraph,
    inc: &JunctionIncidence,
    init_areas: &[f64],
    proposals: Vec<(usize, Vec2<f64>)>,
) {
    for (nid, dp) in proposals {
        let old_pos = graph.nodes[nid].pos;
        let new_pos = old_pos.add(dp);
        graph.nodes[nid].pos = new_pos;
        if !incident_faces_safe(graph, &inc.inc_faces[nid], init_areas) {
            graph.nodes[nid].pos = old_pos;
            continue;
        }
        for &(ei, pi, is_start) in &inc.inc_prims[nid] {
            if let EdgePrimitive::Cubic { curve, .. } = &mut graph.edges[ei].fitted_segments[pi] {
                if is_start {
                    curve.cp[0] = new_pos;
                } else {
                    curve.cp[3] = new_pos;
                }
                curve.get_coefficients();
            }
        }
    }
}

/// Sub-pixel junction relaxation using parallel step proposals (`rayon`) and
/// deterministic sequential commit guarded by incident-face area checks.
pub(super) fn relax_junctions(graph: &mut VectorGraph, ctx: JunctionCtx<'_>) {
    if !ctx.params.enable_junction_relax || graph.nodes.is_empty() {
        return;
    }
    let (w, h) = (graph.width as f64, graph.height as f64);
    let inc = build_incidence(graph);
    let movable: Vec<usize> = (0..graph.nodes.len())
        .filter(|&nid| {
            let nd = &graph.nodes[nid];
            inc.edge_deg[nid] >= 2
                && !inc.inc_prims[nid].is_empty()
                && nd.init_pos.x > 0.0
                && nd.init_pos.x < w
                && nd.init_pos.y > 0.0
                && nd.init_pos.y < h
                && (nd.flags & 0x04) == 0
        })
        .collect();
    if movable.is_empty() {
        return;
    }

    let tau = if ctx.is_aa {
        ctx.params.init_tau_aa
    } else {
        ctx.params.init_tau_photo
    };
    let inv_tau = (1.0 / tau) as f32;
    let inv_sigma_sq = 1.0 / (ctx.params.cauchy_sigma * ctx.params.cauchy_sigma).max(1e-6);

    let proposals: Vec<(usize, Vec2<f64>)> = movable
        .par_iter()
        .filter_map(|&nid| {
            propose_junction_step(graph, ctx, nid, &inc.inc_prims[nid], inv_tau, inv_sigma_sq)
        })
        .collect();
    commit_junction_moves(graph, &inc, ctx.init_areas, proposals);
}
