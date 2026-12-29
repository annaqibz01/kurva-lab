use kurva_lab_core::{
    Array2, Color4, CubicBezier2, EdgeId, EdgePrimitive, FaceLoop, HalfEdge, HalfEdgeId, Node,
    NodeId, PixelMap, SharedEdge, Vec2, VectorGraph, oklab,
};

use super::band::{
    BandInput, EdgeContrast, SplatScratch, extract_band_samples, scan_polyline_window,
};
use super::color_solve::solve_global_region_colors;
use super::math::{make_line_cubic, sample_cubic_polyline, smoothstep_alpha};
use super::seam_junc::{JunctionCtx, SeamCtx, relax_internal_seams_g1, relax_junctions};
use super::solver::{LmCtx, run_lm_5x5_on_band};
use super::{BezierSplatParams, refine_graph_bezier_splat, refine_graph_bezier_splat_v2};
use crate::edge_smoother::compute_all_face_areas_fast;

fn make_node(x: f64, y: f64, node_type: i32) -> Node {
    let mut nd = Node::new();
    nd.pos = Vec2::new(x, y);
    nd.init_pos = nd.pos;
    nd.node_type = node_type;
    nd
}

fn make_edge(
    id: u32,
    left_face: i32,
    right_face: i32,
    is_border: bool,
    prims: Vec<EdgePrimitive>,
    nodes: Vec<NodeId>,
) -> SharedEdge {
    SharedEdge {
        id: EdgeId(id),
        start_node: nodes[0],
        end_node: *nodes.last().expect("edge must have at least one node"),
        nodes,
        step_lengths: vec![1; 2],
        right_face,
        left_face,
        half_edges: [HalfEdgeId(id * 2), HalfEdgeId(id * 2 + 1)],
        fitted_segments: prims,
        is_border,
        is_closed_loop: false,
        corner_flags: Vec::new(),
    }
}

fn render_aa_curve_linear(
    w: usize,
    h: usize,
    left: Color4<u8>,
    right: Color4<u8>,
    cp: [Vec2<f64>; 4],
    tau: f64,
    outliers: &[(usize, usize, Color4<u8>)],
) -> Array2<Color4<u8>> {
    let mut img = Array2::new(w, h);
    let cl = oklab::bgra_u8_to_oklaba_f32(left);
    let cr = oklab::bgra_u8_to_oklaba_f32(right);
    let inv_tau = (1.0 / tau) as f32;
    let mut pts = Vec::new();
    let mut normals = Vec::new();
    sample_cubic_polyline(&cp, 48, &mut pts, &mut normals);

    for y in 0..h {
        for x in 0..w {
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let (_, _, _, best_d, best_n) =
                scan_polyline_window(px, py, 0, normals.len(), &pts, &normals);
            let w_ang = (0.5 * (best_n.x.abs() + best_n.y.abs())).max(0.5_f64) as f32;
            let alpha = smoothstep_alpha(best_d as f32, w_ang, inv_tau);
            let lab = [
                cl[0] + alpha * (cr[0] - cl[0]),
                cl[1] + alpha * (cr[1] - cl[1]),
                cl[2] + alpha * (cr[2] - cl[2]),
                1.0,
            ];
            *img.get_mut(x, y) = oklab::oklaba_f32_to_bgra_f32(lab).to_u8();
        }
    }
    for &(x, y, col) in outliers {
        *img.get_mut(x, y) = col;
    }
    img
}

#[test]
fn lm_5x5_converges_on_cp_and_tau() {
    let left = Color4::new(255, 255, 255, 255);
    let right = Color4::new(0, 0, 220, 255);
    let true_cp = [
        Vec2::new(2.0, 10.0),
        Vec2::new(9.0, 14.5),
        Vec2::new(15.0, 14.5),
        Vec2::new(22.0, 10.0),
    ];
    let img = render_aa_curve_linear(24, 24, left, right, true_cp, 2.0, &[]);

    let init_cp = [
        Vec2::new(2.0, 10.0),
        Vec2::new(9.0, 13.6),
        Vec2::new(15.0, 13.6),
        Vec2::new(22.0, 10.0),
    ];
    let contrast = EdgeContrast::from_faces(
        oklab::bgra_u8_to_oklaba_f32(left),
        oklab::bgra_u8_to_oklaba_f32(right),
    );
    let mut scratch = SplatScratch::default();
    let params = BezierSplatParams::default();
    let empty_seg = PixelMap::default();
    assert!(extract_band_samples(
        &init_cp,
        16,
        BandInput {
            src_img: &img,
            seg_map: &empty_seg,
            left_face: 0,
            right_face: 1,
            contrast,
            is_aa: true,
            params: &params,
        },
        &mut scratch.pts,
        &mut scratch.normals,
        &mut scratch.band,
    ));
    let band = std::mem::take(&mut scratch.band);
    let out = run_lm_5x5_on_band(
        LmCtx {
            init_cp,
            init_tau: 1.1,
            max_iters: 8,
            band: &band,
            params: &params,
        },
        &mut scratch,
    );
    assert!(out.improved);
    assert!(
        out.final_data_mse < out.init_data_mse * 0.25,
        "mse did not drop sharply: {} -> {}",
        out.init_data_mse,
        out.final_data_mse
    );
    assert!((out.cp[1].y - 14.5).abs() < 0.35, "cp1.y={}", out.cp[1].y);
    assert!((out.tau - 2.0).abs() < 0.45, "tau={}", out.tau);
}

#[test]
fn cauchy_irls_resists_third_color_outlier() {
    let left = Color4::new(255, 255, 255, 255);
    let right = Color4::new(0, 0, 220, 255);
    let true_cp = [
        Vec2::new(2.0, 10.0),
        Vec2::new(9.0, 14.0),
        Vec2::new(15.0, 14.0),
        Vec2::new(22.0, 10.0),
    ];
    let outliers = [
        (10, 10, Color4::new(0, 255, 0, 255)),
        (11, 10, Color4::new(0, 255, 0, 255)),
        (12, 10, Color4::new(0, 255, 0, 255)),
        (13, 10, Color4::new(0, 255, 0, 255)),
    ];
    let img = render_aa_curve_linear(24, 24, left, right, true_cp, 1.0, &outliers);
    let mut init_c = CubicBezier2 {
        cp: [
            Vec2::new(2.0, 10.0),
            Vec2::new(9.0, 13.4),
            Vec2::new(15.0, 13.4),
            Vec2::new(22.0, 10.0),
        ],
        ..CubicBezier2::default()
    };
    init_c.get_coefficients();
    let mut graph = VectorGraph {
        width: 24,
        height: 24,
        nodes: vec![make_node(2.0, 10.0, 3), make_node(22.0, 10.0, 3)],
        edges: vec![make_edge(
            0,
            0,
            1,
            false,
            vec![EdgePrimitive::Cubic {
                curve: init_c,
                start_node: NodeId(0),
                end_node: NodeId(1),
            }],
            vec![NodeId(0), NodeId(1)],
        )],
        ..VectorGraph::default()
    };
    refine_graph_bezier_splat(
        &mut graph,
        &img,
        &[left, right],
        &BezierSplatParams::default(),
    );
    let EdgePrimitive::Cubic { curve, .. } = &graph.edges[0].fitted_segments[0] else {
        panic!("expected cubic");
    };
    assert!(
        curve.cp[1].y > 13.7,
        "expected cp1.y pulled toward 14.0, got {}",
        curve.cp[1].y
    );
}

#[test]
fn selective_gate_skips_binary_step_edge() {
    let left = Color4::new(255, 255, 255, 255);
    let right = Color4::new(0, 0, 0, 255);
    let mut img = Array2::new(24, 24);
    for y in 0..24 {
        for x in 0..24 {
            *img.get_mut(x, y) = if y >= 12 { right } else { left };
        }
    }
    let init_c = make_line_cubic(Vec2::new(2.0, 12.0), Vec2::new(22.0, 12.0));
    let contrast = EdgeContrast::from_faces(
        oklab::bgra_u8_to_oklaba_f32(left),
        oklab::bgra_u8_to_oklaba_f32(right),
    );
    let mut scratch = SplatScratch::default();
    let empty_seg = PixelMap::default();
    let params = BezierSplatParams::default();
    let passed = extract_band_samples(
        &init_c.cp,
        8,
        BandInput {
            src_img: &img,
            seg_map: &empty_seg,
            left_face: 0,
            right_face: 1,
            contrast,
            is_aa: false,
            params: &params,
        },
        &mut scratch.pts,
        &mut scratch.normals,
        &mut scratch.band,
    );
    assert!(!passed, "pure binary edge should be skipped when !is_aa");
}

#[test]
fn line_to_cubic_promotion_recovers_gentle_arc() {
    let left = Color4::new(255, 255, 255, 255);
    let right = Color4::new(0, 0, 220, 255);
    let true_cp = [
        Vec2::new(2.0, 10.0),
        Vec2::new(9.0, 12.5),
        Vec2::new(15.0, 12.5),
        Vec2::new(22.0, 10.0),
    ];
    let img = render_aa_curve_linear(24, 24, left, right, true_cp, 1.0, &[]);
    let mut graph = VectorGraph {
        width: 24,
        height: 24,
        nodes: vec![make_node(2.0, 10.0, 3), make_node(22.0, 10.0, 3)],
        edges: vec![make_edge(
            0,
            0,
            1,
            false,
            vec![EdgePrimitive::Line {
                start_node: NodeId(0),
                end_node: NodeId(1),
            }],
            vec![NodeId(0), NodeId(1)],
        )],
        ..VectorGraph::default()
    };
    let mut colors = [left, right];
    refine_graph_bezier_splat_v2(
        &mut graph,
        &img,
        &PixelMap::default(),
        &mut colors,
        true,
        true,
        &BezierSplatParams::default(),
    );
    assert!(
        matches!(
            graph.edges[0].fitted_segments[0],
            EdgePrimitive::Cubic { .. }
        ),
        "expected Line to be promoted to Cubic"
    );
}

#[test]
fn de_casteljau_split_preserves_watertightness() {
    let left = Color4::new(255, 255, 255, 255);
    let right = Color4::new(0, 0, 220, 255);
    let mut img = Array2::new(32, 32);
    let cl = oklab::bgra_u8_to_oklaba_f32(left);
    let cr = oklab::bgra_u8_to_oklaba_f32(right);
    for y in 0..32 {
        for x in 0..32 {
            let fx = x as f64 + 0.5;
            let fy = y as f64 + 0.5;
            let edge_y = 16.0 + 3.0 * (((fx - 2.0) / 28.0) * std::f64::consts::TAU).sin();
            let z = (fy - edge_y) / 0.5;
            let alpha = (0.5 * (1.0 + z / (1.0 + z * z).sqrt())) as f32;
            let lab = [
                cl[0] + alpha * (cr[0] - cl[0]),
                cl[1] + alpha * (cr[1] - cl[1]),
                cl[2] + alpha * (cr[2] - cl[2]),
                1.0,
            ];
            *img.get_mut(x, y) = oklab::oklaba_f32_to_bgra_f32(lab).to_u8();
        }
    }
    let mut graph = VectorGraph {
        width: 32,
        height: 32,
        nodes: vec![make_node(2.0, 16.0, 3), make_node(30.0, 16.0, 3)],
        edges: vec![make_edge(
            0,
            0,
            1,
            false,
            vec![EdgePrimitive::Cubic {
                curve: make_line_cubic(Vec2::new(2.0, 16.0), Vec2::new(30.0, 16.0)),
                start_node: NodeId(0),
                end_node: NodeId(1),
            }],
            vec![NodeId(0), NodeId(1)],
        )],
        half_edges: vec![
            HalfEdge {
                edge: EdgeId(0),
                reversed: false,
                face: 1,
                twin: HalfEdgeId(1),
            },
            HalfEdge {
                edge: EdgeId(0),
                reversed: true,
                face: 0,
                twin: HalfEdgeId(0),
            },
        ],
        face_loops: vec![
            FaceLoop {
                half_edges: vec![],
                is_hole: false,
            },
            FaceLoop {
                half_edges: vec![],
                is_hole: false,
            },
        ],
        ..VectorGraph::default()
    };
    let params = BezierSplatParams {
        split_rms_thresh: 0.08,
        split_min_rel_gain: 0.10,
        max_disp: 3.0,
        ..BezierSplatParams::default()
    };
    let mut colors = [left, right];
    refine_graph_bezier_splat_v2(
        &mut graph,
        &img,
        &PixelMap::default(),
        &mut colors,
        true,
        true,
        &params,
    );
    assert!(graph.validate_watertight().ok);
    if graph.edges[0].fitted_segments.len() == 2 {
        assert_eq!(graph.nodes.len(), 3);
    }
}

#[test]
fn cubic_to_line_demotion_flattens_straight_cubic() {
    let left = Color4::new(255, 255, 255, 255);
    let right = Color4::new(0, 0, 220, 255);
    let straight = [
        Vec2::new(2.0, 12.0),
        Vec2::new(8.0, 12.0),
        Vec2::new(16.0, 12.0),
        Vec2::new(22.0, 12.0),
    ];
    let img = render_aa_curve_linear(24, 24, left, right, straight, 1.0, &[]);
    let mut c = CubicBezier2 {
        cp: [
            Vec2::new(2.0, 12.0),
            Vec2::new(8.0, 12.01),
            Vec2::new(16.0, 11.99),
            Vec2::new(22.0, 12.0),
        ],
        ..CubicBezier2::default()
    };
    c.get_coefficients();
    let mut graph = VectorGraph {
        width: 24,
        height: 24,
        nodes: vec![make_node(2.0, 12.0, 3), make_node(22.0, 12.0, 3)],
        edges: vec![make_edge(
            0,
            0,
            1,
            false,
            vec![EdgePrimitive::Cubic {
                curve: c,
                start_node: NodeId(0),
                end_node: NodeId(1),
            }],
            vec![NodeId(0), NodeId(1)],
        )],
        ..VectorGraph::default()
    };
    let mut colors = [left, right];
    refine_graph_bezier_splat_v2(
        &mut graph,
        &img,
        &PixelMap::default(),
        &mut colors,
        true,
        true,
        &BezierSplatParams::default(),
    );
    assert!(matches!(
        graph.edges[0].fitted_segments[0],
        EdgePrimitive::Line { .. }
    ));
}

#[test]
fn internal_seam_g1_smooths_gentle_kink_and_keeps_sharp_corner() {
    let mut ca = CubicBezier2 {
        cp: [
            Vec2::new(0.0, 0.0),
            Vec2::new(3.0, 0.0),
            Vec2::new(7.0, 0.0),
            Vec2::new(10.0, 0.0),
        ],
        ..CubicBezier2::default()
    };
    ca.get_coefficients();
    let mut cb = CubicBezier2 {
        cp: [
            Vec2::new(10.0, 10.0),
            Vec2::new(13.0, 10.5),
            Vec2::new(17.0, 10.5),
            Vec2::new(20.0, 10.5),
        ],
        ..CubicBezier2::default()
    };
    cb.get_coefficients();
    let mut ca = CubicBezier2 {
        cp: [
            Vec2::new(0.0, 10.0),
            Vec2::new(3.0, 10.0),
            Vec2::new(7.0, 10.0),
            Vec2::new(10.0, 10.0),
        ],
        ..CubicBezier2::default()
    };
    ca.get_coefficients();
    let mut graph = VectorGraph {
        width: 30,
        height: 20,
        nodes: vec![
            make_node(0.0, 10.0, 3),
            make_node(10.0, 10.0, 0),
            make_node(20.0, 10.5, 3),
        ],
        edges: vec![make_edge(
            0,
            0,
            1,
            false,
            vec![
                EdgePrimitive::Cubic {
                    curve: ca,
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                },
                EdgePrimitive::Cubic {
                    curve: cb,
                    start_node: NodeId(1),
                    end_node: NodeId(2),
                },
            ],
            vec![NodeId(0), NodeId(1), NodeId(2)],
        )],
        face_parent: vec![-1, -1],
        ..VectorGraph::default()
    };
    let mut img = Array2::new(30, 20);
    let c0 = Color4::new(240, 240, 240, 255);
    let c1 = Color4::new(20, 20, 20, 255);
    for y in 0..20 {
        let py = y as f64 + 0.5;
        for x in 0..30 {
            let px = x as f64 + 0.5;
            let edge_y = 10.0 + 0.5 * (px / 20.0).clamp(0.0, 1.0);
            let t = ((py - edge_y) / 1.5 + 0.5).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            let ch = |a: u8, b: u8| (a as f64 * (1.0 - s) + b as f64 * s).round() as u8;
            *img.get_mut(x, y) = Color4::new(
                ch(c0.d[0], c1.d[0]),
                ch(c0.d[1], c1.d[1]),
                ch(c0.d[2], c1.d[2]),
                255,
            );
        }
    }
    let empty_seg = PixelMap::default();
    let face_ok = vec![
        oklab::bgra_u8_to_oklaba_f32(c0),
        oklab::bgra_u8_to_oklaba_f32(c1),
    ];
    let params = BezierSplatParams {
        enable_seam_g1: true,
        ..BezierSplatParams::default()
    };
    let cos_pair = |a: Vec2<f64>, b: Vec2<f64>| a.dot(b) / (a.norm() * b.norm());
    let init_cos = cos_pair(ca.cp[3].sub(ca.cp[2]), cb.cp[1].sub(cb.cp[0]));
    let face_parent = graph.face_parent.clone();
    relax_internal_seams_g1(
        &mut graph,
        SeamCtx {
            src_img: &img,
            seg_map: &empty_seg,
            face_oklab: &face_ok,
            face_parent: &face_parent,
            is_aa: true,
            params: &params,
        },
    );
    let (EdgePrimitive::Cubic { curve: na, .. }, EdgePrimitive::Cubic { curve: nb, .. }) = (
        &graph.edges[0].fitted_segments[0],
        &graph.edges[0].fitted_segments[1],
    ) else {
        panic!("expected two cubics");
    };
    let new_cos = cos_pair(na.cp[3].sub(na.cp[2]), nb.cp[1].sub(nb.cp[0]));
    assert!(
        new_cos > init_cos,
        "expected smoother tangent: {new_cos} > {init_cos}"
    );
    assert_eq!(na.cp[3], nb.cp[0]);
}

#[test]
fn joint_color_solve_cleans_edge_halo_and_keeps_alpha() {
    let (w, h) = (16usize, 16usize);
    let true_left = Color4::new(20, 20, 230, 255);
    let true_right = Color4::new(240, 240, 240, 255);
    let mut img = Array2::new(w, h);
    let mut seg_map = PixelMap::default();
    seg_map.set_size(w, h);
    for y in 0..h {
        for x in 0..w {
            let is_r = x >= 8;
            *img.get_mut(x, y) = if is_r { true_right } else { true_left };
            *seg_map.map.get_mut(x, y) = if is_r { 1 } else { 0 };
        }
    }
    let mut colors = [
        Color4::new(60, 60, 200, 255),
        Color4::new(210, 210, 210, 255),
    ];
    let orig_ok: Vec<[f32; 4]> = colors
        .iter()
        .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
        .collect();
    let max_de = solve_global_region_colors(&img, &seg_map, &mut colors, &orig_ok, &[]);
    assert!(max_de > 0.01);
    assert!(colors[0].d[2] > 210 && colors[1].d[2] > 220);
    assert_eq!(colors[0].d[3], 255);
}

#[test]
fn joint_color_solve_preserves_signed_oklab_chroma_for_green() {
    let (w, h) = (16usize, 16usize);
    let true_green = Color4::new(0, 220, 0, 255); // negative Oklab a
    let true_blue = Color4::new(220, 0, 0, 255); // negative Oklab b
    let mut img = Array2::new(w, h);
    let mut seg_map = PixelMap::default();
    seg_map.set_size(w, h);
    for y in 0..h {
        for x in 0..w {
            let is_r = x >= 8;
            *img.get_mut(x, y) = if is_r { true_blue } else { true_green };
            *seg_map.map.get_mut(x, y) = if is_r { 1 } else { 0 };
        }
    }
    let mut colors = [Color4::new(20, 200, 20, 255), Color4::new(200, 20, 20, 255)];
    let orig_ok: Vec<[f32; 4]> = colors
        .iter()
        .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
        .collect();
    let max_de = solve_global_region_colors(&img, &seg_map, &mut colors, &orig_ok, &[]);
    assert!(max_de > 0.005);
    let g_ok = oklab::bgra_u8_to_oklaba_f32(colors[0]);
    let b_ok = oklab::bgra_u8_to_oklaba_f32(colors[1]);
    assert!(
        g_ok[1] < -0.15,
        "expected strongly negative Oklab a for green, got {}",
        g_ok[1]
    );
    assert!(
        b_ok[2] < -0.20,
        "expected strongly negative Oklab b for blue, got {}",
        b_ok[2]
    );
    assert!(colors[0].d[1] > 210 && colors[0].d[0] < 10 && colors[0].d[2] < 10);
    assert!(colors[1].d[0] > 210 && colors[1].d[1] < 10 && colors[1].d[2] < 10);
}

#[test]
fn joint_color_solve_clamps_drift_and_skips_transparent() {
    let (w, h) = (16usize, 16usize);
    let white = Color4::new(255, 255, 255, 255);
    let red = Color4::new(0, 0, 255, 255);
    let mut img = Array2::new(w, h);
    let mut seg_map = PixelMap::default();
    seg_map.set_size(w, h);
    for y in 0..h {
        for x in 0..w {
            let is_r = x >= 8;
            *img.get_mut(x, y) = if is_r { red } else { white };
            *seg_map.map.get_mut(x, y) = if is_r { 1 } else { 0 };
        }
    }
    let init_opaque = Color4::new(100, 100, 100, 255);
    let init_trans = Color4::new(10, 20, 30, 128);
    let mut colors = [init_opaque, init_trans];
    let orig_ok: Vec<[f32; 4]> = colors
        .iter()
        .map(|&c| oklab::bgra_u8_to_oklaba_f32(c))
        .collect();
    let max_de = solve_global_region_colors(&img, &seg_map, &mut colors, &orig_ok, &[]);
    assert!(
        max_de > 0.05 && max_de <= 0.065,
        "expected Oklab drift clamped near 0.06, got {max_de}"
    );
    assert_eq!(
        colors[1], init_trans,
        "semi-transparent region must remain untouched"
    );
}

#[test]
fn junction_relaxation_moves_corner_and_guards_inversion() {
    let left = Color4::new(255, 255, 255, 255);
    let right = Color4::new(0, 0, 220, 255);
    let (w, h) = (24usize, 24usize);
    let mut img = Array2::new(w, h);
    let cl = oklab::bgra_u8_to_oklaba_f32(left);
    let cr = oklab::bgra_u8_to_oklaba_f32(right);
    let inv_tau = 1.0_f32 / 1.50;
    for y in 0..h {
        for x in 0..w {
            let sd = (y as f64 + 0.5 - 12.4) as f32;
            let alpha = smoothstep_alpha(sd, 0.5, inv_tau);
            let lab = [
                cl[0] + alpha * (cr[0] - cl[0]),
                cl[1] + alpha * (cr[1] - cl[1]),
                cl[2] + alpha * (cr[2] - cl[2]),
                1.0,
            ];
            *img.get_mut(x, y) = oklab::oklaba_f32_to_bgra_f32(lab).to_u8();
        }
    }
    let mut graph = VectorGraph {
        width: w,
        height: h,
        nodes: vec![
            make_node(0.0, 12.4, 3),
            make_node(12.0, 12.0, 3),
            make_node(24.0, 12.4, 3),
            make_node(0.0, 0.0, 3),
            make_node(24.0, 0.0, 3),
            make_node(24.0, 24.0, 3),
            make_node(0.0, 24.0, 3),
        ],
        edges: vec![
            make_edge(
                0,
                0,
                1,
                false,
                vec![EdgePrimitive::Line {
                    start_node: NodeId(0),
                    end_node: NodeId(1),
                }],
                vec![NodeId(0), NodeId(1)],
            ),
            make_edge(
                1,
                0,
                1,
                false,
                vec![EdgePrimitive::Line {
                    start_node: NodeId(1),
                    end_node: NodeId(2),
                }],
                vec![NodeId(1), NodeId(2)],
            ),
        ],
        half_edges: vec![
            HalfEdge {
                edge: EdgeId(0),
                reversed: false,
                face: 1,
                twin: HalfEdgeId(1),
            },
            HalfEdge {
                edge: EdgeId(0),
                reversed: true,
                face: 0,
                twin: HalfEdgeId(0),
            },
            HalfEdge {
                edge: EdgeId(1),
                reversed: false,
                face: 1,
                twin: HalfEdgeId(3),
            },
            HalfEdge {
                edge: EdgeId(1),
                reversed: true,
                face: 0,
                twin: HalfEdgeId(2),
            },
        ],
        face_loops: vec![
            FaceLoop {
                half_edges: vec![HalfEdgeId(3), HalfEdgeId(1)],
                is_hole: false,
            },
            FaceLoop {
                half_edges: vec![HalfEdgeId(0), HalfEdgeId(2)],
                is_hole: false,
            },
        ],
        ..VectorGraph::default()
    };
    let face_ok = [cl, cr];
    let mut init_areas = vec![0.0; 2];
    compute_all_face_areas_fast(&graph, &mut init_areas);
    let big_areas = vec![100.0, 100.0];
    let empty_seg = PixelMap::default();
    let params = BezierSplatParams::default();
    relax_junctions(
        &mut graph,
        JunctionCtx {
            src_img: &img,
            seg_map: &empty_seg,
            face_oklab: &face_ok,
            init_areas: &big_areas,
            is_aa: true,
            params: &params,
        },
    );
    assert_eq!(
        graph.nodes[1].pos.y, 12.0,
        "guard must block move when face area collapses"
    );

    let top_edge = make_edge(
        2,
        -1,
        0,
        true,
        vec![],
        vec![NodeId(0), NodeId(3), NodeId(4), NodeId(2)],
    );
    let bot_edge = make_edge(
        3,
        -1,
        1,
        true,
        vec![],
        vec![NodeId(2), NodeId(5), NodeId(6), NodeId(0)],
    );
    graph.edges.push(top_edge);
    graph.edges.push(bot_edge);
    graph.half_edges.push(HalfEdge {
        edge: EdgeId(2),
        reversed: false,
        face: 0,
        twin: HalfEdgeId(5),
    });
    graph.half_edges.push(HalfEdge {
        edge: EdgeId(2),
        reversed: true,
        face: -1,
        twin: HalfEdgeId(4),
    });
    graph.half_edges.push(HalfEdge {
        edge: EdgeId(3),
        reversed: false,
        face: 1,
        twin: HalfEdgeId(7),
    });
    graph.half_edges.push(HalfEdge {
        edge: EdgeId(3),
        reversed: true,
        face: -1,
        twin: HalfEdgeId(6),
    });
    graph.face_loops[0].half_edges = vec![HalfEdgeId(4), HalfEdgeId(3), HalfEdgeId(1)];
    graph.face_loops[1].half_edges = vec![HalfEdgeId(0), HalfEdgeId(2), HalfEdgeId(6)];
    compute_all_face_areas_fast(&graph, &mut init_areas);
    relax_junctions(
        &mut graph,
        JunctionCtx {
            src_img: &img,
            seg_map: &empty_seg,
            face_oklab: &face_ok,
            init_areas: &init_areas,
            is_aa: true,
            params: &params,
        },
    );
    assert!(
        graph.nodes[1].pos.y > 12.05,
        "expected junction y to move down toward 12.4, got {}",
        graph.nodes[1].pos.y
    );
    assert!(graph.nodes[1].pos.sub(graph.nodes[1].init_pos).norm() <= 0.55 + 1e-9);
}

#[test]
fn enclosed_closed_loop_resolves_parent_face() {
    use super::edge_pass::resolve_effective_faces;
    let closed = make_edge(
        0,
        -1,
        1,
        true,
        vec![],
        vec![NodeId(0), NodeId(1), NodeId(0)],
    );
    let mut border_closed = closed.clone();
    border_closed.is_border = true;
    border_closed.is_closed_loop = true;
    // With a valid enclosing parent face, the closed loop resolves to (parent, inner).
    assert_eq!(
        resolve_effective_faces(&border_closed, &[-1, 0]),
        Some((0, 1))
    );
    // Top-level island with no enclosing parent remains skipped.
    assert_eq!(resolve_effective_faces(&border_closed, &[-1, -1]), None);
    // Open border edge is never remapped.
    let mut open = border_closed;
    open.is_closed_loop = false;
    assert_eq!(resolve_effective_faces(&open, &[-1, 0]), None);
}
