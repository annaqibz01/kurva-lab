use kurva_lab_core::{Color4, ContourElement, Node, Region, Vec2, VectorImage};

use super::{build_vector_graph, materialize_to_vector_image, split_graph_at_corners};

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
fn two_adjacent_squares_share_single_interior_edge() {
    let vi = VectorImage {
        width: 2,
        height: 1,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(1.0, 0.0, 3),
            make_node(2.0, 0.0, 3),
            make_node(0.0, 1.0, 3),
            make_node(1.0, 1.0, 3),
            make_node(2.0, 1.0, 3),
        ],
        regions: vec![
            Region {
                id: 0,
                color: Color4::new(255, 0, 0, 255),
                node_indices: vec![0, 1, 4, 3],
                contour_elements: vec![make_ce(-1), make_ce(1), make_ce(-1), make_ce(-1)],
                ..Region::default()
            },
            Region {
                id: 1,
                color: Color4::new(0, 255, 0, 255),
                node_indices: vec![1, 2, 5, 4],
                contour_elements: vec![make_ce(-1), make_ce(-1), make_ce(-1), make_ce(0)],
                ..Region::default()
            },
        ],
        ..VectorImage::default()
    };

    let graph = build_vector_graph(&vi, &[1, 1]);
    let report = graph.validate_watertight();
    assert!(report.ok, "report failed: {report:?}");
    assert_eq!(report.interior_edges, 1);
    assert_eq!(report.border_edges, 6);
    assert_eq!(report.open_interior_edges, 0);
    assert_eq!(report.mismatched_twins, 0);
    assert_eq!(report.discontinuous_loops, 0);
}

#[test]
fn closed_island_loop_matches_forward_and_reversed() {
    let vi = VectorImage {
        width: 4,
        height: 4,
        nodes: vec![
            make_node(1.0, 1.0, 0),
            make_node(3.0, 1.0, 0),
            make_node(3.0, 3.0, 0),
            make_node(1.0, 3.0, 0),
        ],
        regions: vec![
            Region {
                id: 0,
                node_indices: vec![0, 1, 2, 3],
                contour_elements: vec![make_ce(1), make_ce(1), make_ce(1), make_ce(1)],
                ..Region::default()
            },
            Region {
                id: 1,
                node_indices: vec![2, 1, 0, 3],
                contour_elements: vec![make_ce(0), make_ce(0), make_ce(0), make_ce(0)],
                is_hole: true,
                parent_region: 0,
                ..Region::default()
            },
        ],
        ..VectorImage::default()
    };

    let graph = build_vector_graph(&vi, &[12, 4]);
    let report = graph.validate_watertight();
    assert!(report.ok, "report failed: {report:?}");
    assert_eq!(graph.edges.len(), 1);
    assert!(graph.edges[0].is_closed_loop);
    assert_eq!(graph.edges[0].right_face, 0);
    assert_eq!(graph.edges[0].left_face, 1);
}

#[test]
fn split_graph_at_corners_preserves_watertightness() {
    let mut vi = VectorImage {
        width: 2,
        height: 2,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(1.0, 0.0, 3),
            make_node(2.0, 0.0, 3),
            make_node(0.0, 2.0, 3),
            make_node(1.0, 1.0, 0),
            make_node(2.0, 2.0, 3),
            make_node(1.0, 2.0, 3),
        ],
        regions: vec![
            Region {
                id: 0,
                node_indices: vec![0, 1, 4, 6, 3],
                contour_elements: vec![
                    make_ce(-1),
                    make_ce(1),
                    make_ce(1),
                    make_ce(-1),
                    make_ce(-1),
                ],
                ..Region::default()
            },
            Region {
                id: 1,
                node_indices: vec![1, 2, 5, 6, 4],
                contour_elements: vec![
                    make_ce(-1),
                    make_ce(-1),
                    make_ce(-1),
                    make_ce(0),
                    make_ce(0),
                ],
                ..Region::default()
            },
        ],
        ..VectorImage::default()
    };
    let mut graph = build_vector_graph(&vi, &[2, 2]);
    assert_eq!(graph.validate_watertight().interior_edges, 1);

    graph.nodes[4].node_type = 3;
    let splits = split_graph_at_corners(&mut graph);
    assert_eq!(splits, 1);
    let report = graph.validate_watertight();
    assert!(report.ok, "report failed: {report:?}");
    assert_eq!(report.interior_edges, 2);

    materialize_to_vector_image(&graph, &mut vi);
    assert!(!vi.regions[0].curve_refs.is_empty());
    assert!(!vi.regions[1].curve_refs.is_empty());
}

#[test]
fn multi_region_island_nests_under_outer_parent() {
    let mut vi = VectorImage {
        width: 20,
        height: 20,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(20.0, 0.0, 3),
            make_node(20.0, 20.0, 3),
            make_node(0.0, 20.0, 3),
            make_node(4.0, 4.0, 3),
            make_node(10.0, 4.0, 3),
            make_node(16.0, 4.0, 3),
            make_node(16.0, 16.0, 3),
            make_node(10.0, 16.0, 3),
            make_node(4.0, 16.0, 3),
        ],
        regions: vec![
            Region {
                id: 0,
                area: 400.0,
                node_indices: vec![0, 1, 2, 3],
                contour_elements: vec![make_ce(-1); 4],
                ..Region::default()
            },
            Region {
                id: 1,
                area: 72.0,
                node_indices: vec![4, 5, 8, 9],
                contour_elements: vec![make_ce(0), make_ce(2), make_ce(0), make_ce(0)],
                ..Region::default()
            },
            Region {
                id: 2,
                area: 72.0,
                node_indices: vec![5, 6, 7, 8],
                contour_elements: vec![make_ce(0), make_ce(0), make_ce(0), make_ce(1)],
                ..Region::default()
            },
        ],
        ..VectorImage::default()
    };

    let graph = build_vector_graph(&vi, &[256, 72, 72]);
    assert_eq!(graph.face_parent, vec![-1, 0, 0]);
    assert_eq!(graph.face_children[0], vec![1, 2]);
    assert!(!graph.face_loops[0].is_hole);
    assert!(graph.face_loops[1].is_hole);
    assert!(graph.face_loops[2].is_hole);

    materialize_to_vector_image(&graph, &mut vi);
    assert_eq!(vi.regions[0].parent_region, -1);
    assert_eq!(vi.regions[1].parent_region, 0);
    assert_eq!(vi.regions[2].parent_region, 0);
    assert_eq!(vi.regions[0].children, vec![1, 2]);
    assert!(!vi.regions[0].is_hole);
    assert!(vi.regions[1].is_hole);
    assert!(vi.regions[2].is_hole);
}

#[test]
fn deeply_nested_multi_region_islands_pick_smallest_parent() {
    let vi = VectorImage {
        width: 40,
        height: 40,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(40.0, 0.0, 3),
            make_node(40.0, 40.0, 3),
            make_node(0.0, 40.0, 3),
            make_node(4.0, 4.0, 3),
            make_node(24.0, 4.0, 3),
            make_node(36.0, 4.0, 3),
            make_node(36.0, 36.0, 3),
            make_node(24.0, 36.0, 3),
            make_node(4.0, 36.0, 3),
            make_node(8.0, 10.0, 3),
            make_node(14.0, 10.0, 3),
            make_node(20.0, 10.0, 3),
            make_node(20.0, 26.0, 3),
            make_node(14.0, 26.0, 3),
            make_node(8.0, 26.0, 3),
        ],
        regions: vec![
            Region {
                id: 0,
                area: 1600.0,
                node_indices: vec![0, 1, 2, 3],
                contour_elements: vec![make_ce(-1); 4],
                ..Region::default()
            },
            Region {
                id: 1,
                area: 640.0,
                node_indices: vec![4, 5, 8, 9],
                contour_elements: vec![make_ce(0), make_ce(2), make_ce(0), make_ce(0)],
                ..Region::default()
            },
            Region {
                id: 2,
                area: 384.0,
                node_indices: vec![5, 6, 7, 8],
                contour_elements: vec![make_ce(0), make_ce(0), make_ce(0), make_ce(1)],
                ..Region::default()
            },
            Region {
                id: 3,
                area: 96.0,
                node_indices: vec![10, 11, 14, 15],
                contour_elements: vec![make_ce(1), make_ce(4), make_ce(1), make_ce(1)],
                ..Region::default()
            },
            Region {
                id: 4,
                area: 96.0,
                node_indices: vec![11, 12, 13, 14],
                contour_elements: vec![make_ce(1), make_ce(1), make_ce(1), make_ce(3)],
                ..Region::default()
            },
        ],
        ..VectorImage::default()
    };

    let graph = build_vector_graph(&vi, &[576, 448, 384, 96, 96]);
    assert_eq!(graph.face_parent, vec![-1, 0, 0, 1, 1]);
    assert_eq!(graph.face_children[0], vec![2, 1]);
    assert_eq!(graph.face_children[1], vec![3, 4]);
    assert!(!graph.face_loops[0].is_hole);
    assert!(graph.face_loops[1].is_hole);
    assert!(graph.face_loops[2].is_hole);
    assert!(graph.face_loops[3].is_hole);
    assert!(graph.face_loops[4].is_hole);
}

#[test]
fn concave_parent_polygon_nests_island_accurately() {
    let vi = VectorImage {
        width: 30,
        height: 30,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(30.0, 0.0, 3),
            make_node(30.0, 30.0, 3),
            make_node(0.0, 30.0, 3),
            make_node(4.0, 4.0, 3),
            make_node(26.0, 4.0, 3),
            make_node(26.0, 9.0, 3),
            make_node(10.0, 9.0, 3),
            make_node(10.0, 21.0, 3),
            make_node(26.0, 21.0, 3),
            make_node(26.0, 26.0, 3),
            make_node(4.0, 26.0, 3),
            make_node(15.0, 12.0, 3),
            make_node(23.0, 12.0, 3),
            make_node(23.0, 18.0, 3),
            make_node(15.0, 18.0, 3),
        ],
        regions: vec![
            Region {
                id: 0,
                area: 900.0,
                node_indices: vec![0, 1, 2, 3],
                contour_elements: vec![make_ce(-1); 4],
                ..Region::default()
            },
            Region {
                id: 1,
                area: 292.0,
                node_indices: vec![4, 5, 6, 7, 8, 9, 10, 11],
                contour_elements: vec![make_ce(0); 8],
                ..Region::default()
            },
            Region {
                id: 2,
                area: 48.0,
                node_indices: vec![12, 13, 14, 15],
                contour_elements: vec![make_ce(0), make_ce(1), make_ce(0), make_ce(0)],
                ..Region::default()
            },
        ],
        ..VectorImage::default()
    };

    let graph = build_vector_graph(&vi, &[560, 292, 48]);
    assert_eq!(graph.face_parent, vec![-1, 0, 0]);
    assert!(graph.face_loops[1].is_hole);
    assert!(graph.face_loops[2].is_hole);
}

#[test]
fn materialize_resizes_vi_nodes_after_split() {
    let mut vi = VectorImage {
        width: 10,
        height: 10,
        nodes: vec![
            make_node(0.0, 0.0, 3),
            make_node(10.0, 0.0, 3),
            make_node(10.0, 10.0, 3),
            make_node(0.0, 10.0, 3),
        ],
        regions: vec![Region {
            id: 0,
            area: 100.0,
            node_indices: vec![0, 1, 2, 3],
            contour_elements: vec![make_ce(-1); 4],
            ..Region::default()
        }],
        ..VectorImage::default()
    };
    let mut graph = build_vector_graph(&vi, &[100]);
    graph.nodes.push(make_node(5.0, 0.0, 0));
    graph.nodes[1].pos = Vec2::new(9.5, 0.25);

    materialize_to_vector_image(&graph, &mut vi);

    assert_eq!(vi.nodes.len(), graph.nodes.len());
    assert_eq!(vi.nodes[4].pos, Vec2::new(5.0, 0.0));
    assert_eq!(vi.nodes[1].pos, Vec2::new(9.5, 0.25));
}
