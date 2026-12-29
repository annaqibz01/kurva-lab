//! Bounding-box prefiltered ray-casting nesting hierarchy for `VectorGraph v2`.

use kurva_lab_core::{Vec2, VectorImage};

#[derive(Debug, Clone, Copy)]
struct BBox {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl BBox {
    fn from_polygon(vi: &VectorImage, node_indices: &[usize]) -> Option<Self> {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut any = false;
        for &nid in node_indices {
            let Some(nd) = vi.nodes.get(nid) else {
                continue;
            };
            if !nd.pos.x.is_finite() || !nd.pos.y.is_finite() {
                continue;
            }
            min_x = min_x.min(nd.pos.x);
            min_y = min_y.min(nd.pos.y);
            max_x = max_x.max(nd.pos.x);
            max_y = max_y.max(nd.pos.y);
            any = true;
        }
        any.then_some(Self {
            min_x,
            min_y,
            max_x,
            max_y,
        })
    }

    #[inline]
    fn contains(self, inner: Self, eps: f64) -> bool {
        self.min_x <= inner.min_x + eps
            && self.min_y <= inner.min_y + eps
            && self.max_x + eps >= inner.max_x
            && self.max_y + eps >= inner.max_y
    }
}

fn polygon_abs_area(vi: &VectorImage, node_indices: &[usize]) -> f64 {
    let m = node_indices.len();
    if m < 3 {
        return 0.0;
    }
    let mut area2 = 0.0_f64;
    for i in 0..m {
        let (Some(na), Some(nb)) = (
            vi.nodes.get(node_indices[i]),
            vi.nodes.get(node_indices[(i + 1) % m]),
        ) else {
            continue;
        };
        if !na.pos.x.is_finite()
            || !na.pos.y.is_finite()
            || !nb.pos.x.is_finite()
            || !nb.pos.y.is_finite()
        {
            continue;
        }
        area2 += na.pos.x * nb.pos.y - nb.pos.x * na.pos.y;
    }
    0.5 * area2.abs()
}

fn scanline_probe_at_y(
    vi: &VectorImage,
    node_indices: &[usize],
    y: f64,
    xs_buf: &mut Vec<f64>,
) -> Option<Vec2<f64>> {
    xs_buf.clear();
    let m = node_indices.len();
    for i in 0..m {
        let (Some(na), Some(nb)) = (
            vi.nodes.get(node_indices[i]),
            vi.nodes.get(node_indices[(i + 1) % m]),
        ) else {
            continue;
        };
        let (a, b) = (na.pos, nb.pos);
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            continue;
        }
        if (a.y <= y && b.y > y) || (b.y <= y && a.y > y) {
            let t = (y - a.y) / (b.y - a.y);
            let ix = a.x + t * (b.x - a.x);
            if ix.is_finite() {
                xs_buf.push(ix);
            }
        }
    }
    if xs_buf.len() < 2 {
        return None;
    }
    xs_buf.sort_by(f64::total_cmp);
    let mut best_span = 0.0_f64;
    let mut best_x = 0.0_f64;
    let mut k = 0;
    while k + 1 < xs_buf.len() {
        let span = xs_buf[k + 1] - xs_buf[k];
        if span > best_span {
            best_span = span;
            best_x = 0.5 * (xs_buf[k] + xs_buf[k + 1]);
        }
        k += 2;
    }
    (best_span > 1e-9).then_some(Vec2::new(best_x, y))
}

/// Finds a point strictly inside `node_indices` using a horizontal scanline midpoint.
fn interior_probe_point(
    vi: &VectorImage,
    node_indices: &[usize],
    bbox: BBox,
    xs_buf: &mut Vec<f64>,
) -> Option<Vec2<f64>> {
    if node_indices.len() < 3 {
        return None;
    }
    let y_mid = 0.5 * (bbox.min_y + bbox.max_y);
    if let Some(pt) = scanline_probe_at_y(vi, node_indices, y_mid, xs_buf) {
        return Some(pt);
    }
    let y_alt = bbox.min_y + (bbox.max_y - bbox.min_y) * 0.37;
    if let Some(pt) = scanline_probe_at_y(vi, node_indices, y_alt, xs_buf) {
        return Some(pt);
    }
    node_indices
        .iter()
        .find_map(|&nid| vi.nodes.get(nid).map(|nd| nd.pos))
}

/// Standard even-odd ray casting test (`+X` ray) for `pt` inside closed polygon `node_indices`.
fn point_in_polygon(pt: Vec2<f64>, vi: &VectorImage, node_indices: &[usize]) -> bool {
    let m = node_indices.len();
    if m < 3 || !pt.x.is_finite() || !pt.y.is_finite() {
        return false;
    }
    let mut inside = false;
    for i in 0..m {
        let (Some(na), Some(nb)) = (
            vi.nodes.get(node_indices[i]),
            vi.nodes.get(node_indices[(i + 1) % m]),
        ) else {
            continue;
        };
        let (a, b) = (na.pos, nb.pos);
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            continue;
        }
        if (a.y > pt.y) != (b.y > pt.y) {
            let x_int = a.x + (pt.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if pt.x < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn single_neighbor_parent(vi: &VectorImage, r: usize, n_reg: usize) -> Option<usize> {
    let mut unique_nb: Option<usize> = None;
    for ce in &vi.regions[r].contour_elements {
        let nb = ce.neighbor_region;
        if nb >= 0 && (nb as usize) < n_reg && nb as usize != r {
            let nbu = nb as usize;
            match unique_nb {
                None => unique_nb = Some(nbu),
                Some(prev) if prev != nbu => return None,
                _ => {}
            }
        }
    }
    unique_nb
}

/// Recomputes `parent_region`, `children`, and `is_hole` for the `VectorGraph v2` pipeline
/// using bounding-box prefiltering and ray-casting containment sorted by ascending area.
pub(super) fn compute_geometric_nesting(
    vi: &VectorImage,
) -> (Vec<i32>, Vec<Vec<usize>>, Vec<bool>) {
    const BBOX_EPS: f64 = 1e-6;
    let n_reg = vi.regions.len();
    let mut face_parent = vec![-1i32; n_reg];
    let mut face_children = vec![Vec::new(); n_reg];
    let mut is_hole = vec![false; n_reg];

    let mut areas = vec![0.0_f64; n_reg];
    let mut bboxes: Vec<Option<BBox>> = Vec::with_capacity(n_reg);
    let mut touches_border = vec![false; n_reg];
    let mut probes: Vec<Option<Vec2<f64>>> = Vec::with_capacity(n_reg);
    let mut xs_buf = Vec::new();

    for (r, reg) in vi.regions.iter().enumerate() {
        let a = if reg.area.is_finite() && reg.area.abs() > 0.0 {
            reg.area.abs()
        } else {
            polygon_abs_area(vi, &reg.node_indices)
        };
        areas[r] = a;
        let bb = BBox::from_polygon(vi, &reg.node_indices);
        probes.push(bb.and_then(|b| interior_probe_point(vi, &reg.node_indices, b, &mut xs_buf)));
        bboxes.push(bb);
        touches_border[r] = reg.contour_elements.iter().any(|ce| ce.neighbor_region < 0);
    }

    let mut order: Vec<usize> = (0..n_reg).collect();
    order.sort_by(|&a, &b| areas[a].total_cmp(&areas[b]).then_with(|| a.cmp(&b)));

    for (pos, &r) in order.iter().enumerate() {
        if touches_border[r] || vi.regions[r].node_indices.len() < 3 || areas[r] <= 0.0 {
            continue;
        }
        let mut found_parent =
            single_neighbor_parent(vi, r, n_reg).filter(|&p| areas[p] > areas[r]);
        if found_parent.is_none()
            && let (Some(inner_bb), Some(probe)) = (bboxes[r], probes[r])
        {
            for &p in &order[(pos + 1)..] {
                if areas[p] <= areas[r] {
                    continue;
                }
                let Some(outer_bb) = bboxes[p] else {
                    continue;
                };
                if outer_bb.contains(inner_bb, BBOX_EPS)
                    && point_in_polygon(probe, vi, &vi.regions[p].node_indices)
                {
                    found_parent = Some(p);
                    break;
                }
            }
        }

        if let Some(par) = found_parent {
            face_parent[r] = par as i32;
            face_children[par].push(r);
            is_hole[r] = true;
        }
    }

    (face_parent, face_children, is_hole)
}
