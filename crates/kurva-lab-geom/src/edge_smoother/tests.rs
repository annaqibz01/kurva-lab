use kurva_lab_core::{
    ContourElement, EdgeId, FaceLoop, HalfEdgeId, Node, NodeId, Region, SharedEdge, Vec2,
    VectorGraph, VectorImage,
};

use crate::contour_smoother::ContourSmootherParams;
use crate::graph_builder::build_vector_graph;

use super::{
    TaubinParams, compute_all_face_areas_fast, has_area_inversion_fast, smooth_graph,
    taubin_smooth_graph,
};

fn make_node(x: f64, y: f64, node_type: i32) -> Node {
    let mut nd = Node::new();
    nd.pos = Vec2::new(x, y);
    nd.init_pos = nd.pos;
    nd.node_type = node_type;
    nd
}

fn make_ce(nb: i32) -> ContourElement {
    ContourElement {
        neighbor_region: nb,
        step_length: 1,
        flags: 0,
    }
}

#[test]
fn fold_over_guard_detects_inverted_face_area() {
    let mut vi = VectorImage {
        width: 4,
        height: 4,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(2.0, 0.0, 3),
            make_node(2.0, 2.0, 3),
            make_node(0.0, 2.0, 3),
        ],
        regions: vec![Region {
            id: 0,
            node_indices: vec![0, 1, 2, 3],
            contour_elements: vec![make_ce(-1); 4],
            ..Region::default()
        }],
        ..VectorImage::default()
    };
    let mut graph = build_vector_graph(&vi, &[4]);
    let mut init_areas = vec![0.0; graph.face_loops.len()];
    compute_all_face_areas_fast(&graph, &mut init_areas);
    let mut area_buf = vec![0.0; graph.face_loops.len()];
    assert!(!has_area_inversion_fast(&graph, &init_areas, &mut area_buf));

    graph.nodes[2].pos.y = -2.0;
    graph.nodes[3].pos.y = -2.0;
    assert!(has_area_inversion_fast(&graph, &init_areas, &mut area_buf));

    graph.nodes[2].pos.y = 2.0;
    graph.nodes[3].pos.y = 2.0;
    smooth_graph(&mut graph, &mut vi, &ContourSmootherParams::default());
    assert!(!has_area_inversion_fast(&graph, &init_areas, &mut area_buf));
}

#[test]
fn single_pass_face_areas_match_face_signed_area() {
    let vi = VectorImage {
        width: 4,
        height: 2,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(2.0, 0.0, 3),
            make_node(4.0, 0.0, 3),
            make_node(0.0, 2.0, 3),
            make_node(2.0, 2.0, 3),
            make_node(4.0, 2.0, 3),
        ],
        regions: vec![
            Region {
                id: 0,
                node_indices: vec![0, 1, 4, 3],
                contour_elements: vec![make_ce(-1), make_ce(1), make_ce(-1), make_ce(-1)],
                ..Region::default()
            },
            Region {
                id: 1,
                node_indices: vec![1, 2, 5, 4],
                contour_elements: vec![make_ce(-1), make_ce(-1), make_ce(-1), make_ce(0)],
                ..Region::default()
            },
        ],
        ..VectorImage::default()
    };
    let graph = build_vector_graph(&vi, &[4, 4]);
    let mut fast_areas = vec![0.0; graph.face_loops.len()];
    compute_all_face_areas_fast(&graph, &mut fast_areas);
    for (r, &fa) in fast_areas.iter().enumerate() {
        let ref_a = graph.face_signed_area(r);
        assert!(
            (fa - ref_a).abs() < 1e-12,
            "face {r}: fast={fa} ref={ref_a}"
        );
    }
}

#[test]
fn taubin_preserves_circle_radius_without_shrinking() {
    let n = 24usize;
    let (cx, cy, base_r) = (20.0_f64, 20.0_f64, 10.0_f64);
    let mut nodes = Vec::with_capacity(n);
    for k in 0..n {
        let ang = std::f64::consts::TAU * (k as f64) / (n as f64);
        let jitter = if k % 2 == 0 { 0.45 } else { -0.45 };
        let r = base_r + jitter;
        nodes.push(make_node(cx + r * ang.cos(), cy + r * ang.sin(), 0));
    }
    let mut chain: Vec<NodeId> = (0..n as u32).map(NodeId).collect();
    chain.push(NodeId(0));
    let mut graph = VectorGraph {
        width: 40,
        height: 40,
        nodes,
        edges: vec![SharedEdge {
            id: EdgeId(0),
            start_node: NodeId(0),
            end_node: NodeId(0),
            nodes: chain,
            step_lengths: vec![1; n + 1],
            right_face: 0,
            left_face: -1,
            half_edges: [HalfEdgeId(0), HalfEdgeId(1)],
            fitted_segments: Vec::new(),
            is_border: false,
            is_closed_loop: true,
            corner_flags: vec![0; n + 1],
        }],
        face_loops: vec![FaceLoop {
            half_edges: vec![HalfEdgeId(0)],
            is_hole: false,
        }],
        face_pixel_counts: vec![314],
        ..VectorGraph::default()
    };

    let mut init_areas = vec![0.0; 1];
    compute_all_face_areas_fast(&graph, &mut init_areas);
    let mut area_buf = vec![0.0; 1];
    taubin_smooth_graph(
        &mut graph,
        &init_areas,
        &mut area_buf,
        &TaubinParams::default(),
    );

    let radii: Vec<f64> = graph
        .nodes
        .iter()
        .map(|nd| ((nd.pos.x - cx).powi(2) + (nd.pos.y - cy).powi(2)).sqrt())
        .collect();
    let mean_r = radii.iter().sum::<f64>() / n as f64;
    let max_dev = radii
        .iter()
        .map(|r| (r - base_r).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        (mean_r - base_r).abs() / base_r < 0.02,
        "mean radius shrunk too much: {mean_r} vs {base_r}"
    );
    assert!(
        max_dev < 0.35,
        "expected jitter damping below 0.35, got max_dev={max_dev}"
    );
}

#[test]
fn taubin_pins_endpoints_and_corners() {
    let nodes = vec![
        make_node(2.0, 10.0, 3),
        make_node(5.0, 10.4, 0),
        make_node(8.0, 12.0, 3),
        make_node(11.0, 10.4, 0),
        make_node(14.0, 10.0, 3),
    ];
    let mut graph = VectorGraph {
        width: 20,
        height: 20,
        nodes,
        edges: vec![SharedEdge {
            id: EdgeId(0),
            start_node: NodeId(0),
            end_node: NodeId(4),
            nodes: (0..5).map(NodeId).collect(),
            step_lengths: vec![1; 5],
            right_face: 0,
            left_face: 1,
            half_edges: [HalfEdgeId(0), HalfEdgeId(1)],
            fitted_segments: Vec::new(),
            is_border: false,
            is_closed_loop: false,
            corner_flags: vec![1, 0, 1, 0, 1],
        }],
        face_loops: vec![],
        face_pixel_counts: vec![],
        ..VectorGraph::default()
    };

    let init_areas = vec![];
    let mut area_buf = vec![];
    taubin_smooth_graph(
        &mut graph,
        &init_areas,
        &mut area_buf,
        &TaubinParams::default(),
    );
    assert_eq!(graph.nodes[0].pos, graph.nodes[0].init_pos);
    assert_eq!(graph.nodes[2].pos, graph.nodes[2].init_pos);
    assert_eq!(graph.nodes[4].pos, graph.nodes[4].init_pos);
}
