//! Explicit planar shared-boundary vector graph types.
//!
//! Represents region boundaries as unique undirected [`SharedEdge`] chains
//! connecting junction/corner nodes, referenced by directed [`HalfEdge`]
//! entries inside each face's closed [`FaceLoop`].

use crate::linalg::CubicBezier2;
use crate::types::Node;

/// Index into [`VectorGraph::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct NodeId(pub u32);

/// Index into [`VectorGraph::edges`] (unique undirected boundary chain).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct EdgeId(pub u32);

/// Index into [`VectorGraph::half_edges`] (directed traversal of a [`SharedEdge`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct HalfEdgeId(pub u32);

/// Fitted geometric primitive along a [`SharedEdge`] in its canonical direction
/// (`start_node -> end_node`).
#[derive(Debug, Clone)]
pub enum EdgePrimitive {
    /// Straight segment between two consecutive nodes in the chain.
    Line {
        start_node: NodeId,
        end_node: NodeId,
    },
    /// Cubic Bezier curve replacing a sub-chain of nodes.
    Cubic {
        curve: CubicBezier2,
        start_node: NodeId,
        end_node: NodeId,
    },
}

/// Unique undirected boundary chain between two junction/corner nodes
/// (or a closed isolated loop when `start_node == end_node` and `is_closed_loop` is true).
#[derive(Debug, Clone)]
pub struct SharedEdge {
    pub id: EdgeId,
    /// Canonical start junction/corner node.
    pub start_node: NodeId,
    /// Canonical end junction/corner node.
    pub end_node: NodeId,
    /// Ordered node chain including both endpoints (`len >= 2`).
    pub nodes: Vec<NodeId>,
    /// Step lengths aligned with `nodes`: `step_lengths[k]` is the step length
    /// arriving at `nodes[k]` along canonical traversal (default `1`).
    pub step_lengths: Vec<i32>,
    /// Face on the right side of canonical traversal (`-1` = outside/image border).
    pub right_face: i32,
    /// Face on the left side of canonical traversal (`-1` = outside/image border).
    pub left_face: i32,
    /// Half-edge indices: `[0]` forward (`start -> end`), `[1]` reverse (`end -> start`).
    pub half_edges: [HalfEdgeId; 2],
    /// Fitted primitives in canonical direction (`start -> end`).
    pub fitted_segments: Vec<EdgePrimitive>,
    /// Whether this edge lies along the outer image border (`left_face < 0 || right_face < 0`).
    pub is_border: bool,
    /// Whether this edge represents an isolated closed loop with no junctions.
    pub is_closed_loop: bool,
    /// Whether interior nodes of this edge have been punctured as sharp corners.
    pub corner_flags: Vec<u8>,
}

/// Directed view of a [`SharedEdge`] owned by at most one face loop.
#[derive(Debug, Clone, Copy)]
pub struct HalfEdge {
    pub edge: EdgeId,
    /// `false` = canonical (`start_node -> end_node`), `true` = reversed (`end_node -> start_node`).
    pub reversed: bool,
    /// Owning face ID (`-1` if unused/outside boundary).
    pub face: i32,
    /// Opposite directed half-edge for the same [`SharedEdge`].
    pub twin: HalfEdgeId,
}

/// Closed sequence of directed half-edges bounding a face.
#[derive(Debug, Clone, Default)]
pub struct FaceLoop {
    pub half_edges: Vec<HalfEdgeId>,
    pub is_hole: bool,
}

/// Result of verifying topological watertightness on a [`VectorGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GraphTopologyReport {
    pub ok: bool,
    pub total_edges: usize,
    pub interior_edges: usize,
    pub border_edges: usize,
    pub open_interior_edges: usize,
    pub mismatched_twins: usize,
    pub discontinuous_loops: usize,
    pub nan_or_inf_nodes: usize,
    pub invalid_node_refs: usize,
}

/// Explicit planar shared-boundary vector graph backing the `v2` pipeline.
#[derive(Debug, Clone, Default)]
pub struct VectorGraph {
    pub width: usize,
    pub height: usize,
    pub nodes: Vec<Node>,
    pub edges: Vec<SharedEdge>,
    pub half_edges: Vec<HalfEdge>,
    pub face_loops: Vec<FaceLoop>,
    /// Per-face region pixel count (aligned with `face_loops`).
    pub face_pixel_counts: Vec<usize>,
    /// Per-face parent region ID (`-1` if none).
    pub face_parent: Vec<i32>,
    /// Per-face child region IDs.
    pub face_children: Vec<Vec<usize>>,
}

impl VectorGraph {
    /// Returns the directed `(start_node, end_node)` endpoints of a half-edge.
    #[inline]
    pub fn half_edge_endpoints(&self, he_id: HalfEdgeId) -> (NodeId, NodeId) {
        let he = self.half_edges[he_id.0 as usize];
        let edge = &self.edges[he.edge.0 as usize];
        if he.reversed {
            (edge.end_node, edge.start_node)
        } else {
            (edge.start_node, edge.end_node)
        }
    }

    /// Computes the signed shoelace area of `face` from its current node positions.
    pub fn face_signed_area(&self, face_idx: usize) -> f64 {
        let Some(fl) = self.face_loops.get(face_idx) else {
            return 0.0;
        };
        let mut area2 = 0.0_f64;
        for &he_id in &fl.half_edges {
            let he = self.half_edges[he_id.0 as usize];
            let edge = &self.edges[he.edge.0 as usize];
            let m = edge.nodes.len();
            if m < 2 {
                continue;
            }
            if !he.reversed {
                for k in 0..(m - 1) {
                    let p0 = self.nodes[edge.nodes[k].0 as usize].pos;
                    let p1 = self.nodes[edge.nodes[k + 1].0 as usize].pos;
                    area2 += p0.x * p1.y - p1.x * p0.y;
                }
            } else {
                for k in (1..m).rev() {
                    let p0 = self.nodes[edge.nodes[k].0 as usize].pos;
                    let p1 = self.nodes[edge.nodes[k - 1].0 as usize].pos;
                    area2 += p0.x * p1.y - p1.x * p0.y;
                }
            }
        }
        0.5 * area2
    }

    /// Validates numeric finiteness, twin half-edge symmetry, interior sharing,
    /// and strict loop closure for every face.
    pub fn validate_watertight(&self) -> GraphTopologyReport {
        let n_nodes = self.nodes.len();
        let n_he = self.half_edges.len();
        let mut nan_or_inf_nodes = 0usize;
        for nd in &self.nodes {
            if !nd.pos.x.is_finite()
                || !nd.pos.y.is_finite()
                || !nd.init_pos.x.is_finite()
                || !nd.init_pos.y.is_finite()
            {
                nan_or_inf_nodes += 1;
            }
        }

        let mut invalid_node_refs = 0usize;
        let mut border_edges = 0usize;
        let mut interior_edges = 0usize;
        let mut open_interior_edges = 0usize;
        let mut mismatched_twins = 0usize;

        for edge in &self.edges {
            if edge.start_node.0 as usize >= n_nodes || edge.end_node.0 as usize >= n_nodes {
                invalid_node_refs += 1;
            }
            for &nid in &edge.nodes {
                if nid.0 as usize >= n_nodes {
                    invalid_node_refs += 1;
                }
            }
            if edge.is_border || edge.left_face < 0 || edge.right_face < 0 {
                border_edges += 1;
            } else {
                interior_edges += 1;
                let h0 = edge.half_edges[0].0 as usize;
                let h1 = edge.half_edges[1].0 as usize;
                if h0 >= n_he || h1 >= n_he {
                    mismatched_twins += 1;
                    continue;
                }
                let he0 = self.half_edges[h0];
                let he1 = self.half_edges[h1];
                if he0.face < 0 || he1.face < 0 {
                    open_interior_edges += 1;
                }
                if he0.edge != edge.id
                    || he1.edge != edge.id
                    || he0.twin != edge.half_edges[1]
                    || he1.twin != edge.half_edges[0]
                    || he0.reversed == he1.reversed
                {
                    mismatched_twins += 1;
                }
            }
        }

        let mut discontinuous_loops = 0usize;
        for fl in &self.face_loops {
            let k = fl.half_edges.len();
            if k == 0 {
                continue;
            }
            for i in 0..k {
                let h_curr = fl.half_edges[i];
                let h_next = fl.half_edges[(i + 1) % k];
                if h_curr.0 as usize >= n_he || h_next.0 as usize >= n_he {
                    discontinuous_loops += 1;
                    continue;
                }
                let (_, end_c) = self.half_edge_endpoints(h_curr);
                let (start_n, _) = self.half_edge_endpoints(h_next);
                if end_c != start_n {
                    discontinuous_loops += 1;
                }
            }
        }

        let ok = nan_or_inf_nodes == 0
            && invalid_node_refs == 0
            && open_interior_edges == 0
            && mismatched_twins == 0
            && discontinuous_loops == 0;

        GraphTopologyReport {
            ok,
            total_edges: self.edges.len(),
            interior_edges,
            border_edges,
            open_interior_edges,
            mismatched_twins,
            discontinuous_loops,
            nan_or_inf_nodes,
            invalid_node_refs,
        }
    }
}
