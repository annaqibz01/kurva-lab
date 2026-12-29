//! Deterministic non-semantic z-order (painter's order) solver for SVG stacking.
//!
//! Orders visible regions bottom-to-top using pure geometry and topology:
//! 1. Topological containment depth (`parent_region` strictly below children)
//! 2. Canvas border contact (`touches_border` before interior regions)
//! 3. Absolute region area descending (larger underlayers before fine details)
//! 4. Neighbor degree descending, then region ID ascending for determinism

use kurva_lab_core::{ExporterSettings, VectorImage};

fn region_touches_border(vi: &VectorImage, rid: usize) -> bool {
    let reg = &vi.regions[rid];
    if reg.curve_refs.iter().any(|cr| cr.neighbor_region < 0) {
        return true;
    }
    let wf = vi.width as f64;
    let hf = vi.height as f64;
    if wf <= 0.0 || hf <= 0.0 {
        return false;
    }
    reg.node_indices.iter().any(|&nid| {
        vi.nodes.get(nid).is_some_and(|nd| {
            nd.pos.x <= 0.0 || nd.pos.x >= wf || nd.pos.y <= 0.0 || nd.pos.y >= hf
        })
    })
}

fn compute_depths(vi: &VectorImage) -> Vec<usize> {
    let n = vi.regions.len();
    let mut depths = vec![0usize; n];
    for (r, slot) in depths.iter_mut().enumerate().take(n) {
        let mut cur = r;
        let mut depth = 0usize;
        for _ in 0..n {
            let par = vi.regions[cur].parent_region;
            if par < 0 || par as usize >= n || par as usize == cur {
                break;
            }
            cur = par as usize;
            depth += 1;
        }
        *slot = depth;
    }
    depths
}

/// Returns visible region IDs sorted in bottom-to-top painter's order.
pub fn compute_non_semantic_z_order(
    vi: &VectorImage,
    settings: &ExporterSettings,
    alpha_threshold: u8,
) -> Vec<usize> {
    let depths = compute_depths(vi);
    let mut entries: Vec<(usize, usize, bool, f64, usize)> = vi
        .regions
        .iter()
        .enumerate()
        .filter(|&(rid, reg)| settings.is_shape_visible(rid) && reg.color.d[3] > alpha_threshold)
        .map(|(rid, reg)| {
            let area = if reg.area.is_finite() {
                reg.area.abs()
            } else {
                0.0
            };
            let touches = region_touches_border(vi, rid);
            (rid, depths[rid], touches, area, reg.neighbors.len())
        })
        .collect();

    entries.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| (!a.2).cmp(&(!b.2)))
            .then_with(|| b.3.total_cmp(&a.3))
            .then_with(|| b.4.cmp(&a.4))
            .then_with(|| a.0.cmp(&b.0))
    });

    entries.into_iter().map(|e| e.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurva_lab_core::{Color4, Node, Region, Vec2};

    fn make_vi_with_regions(
        width: usize,
        height: usize,
        nodes: Vec<Node>,
        regions: Vec<Region>,
    ) -> VectorImage {
        VectorImage {
            width,
            height,
            nodes,
            regions,
            ..VectorImage::default()
        }
    }

    fn opaque(r: u8, g: u8, b: u8) -> Color4<u8> {
        Color4::new(b, g, r, 255)
    }

    #[test]
    fn parent_renders_before_child_and_border_before_interior() {
        let mut n_border = Node::new();
        n_border.pos = Vec2::new(0.0, 0.0);
        let mut n_inner = Node::new();
        n_inner.pos = Vec2::new(5.0, 5.0);

        let vi = make_vi_with_regions(
            10,
            10,
            vec![n_border, n_inner],
            vec![
                // Interior region, same area as border region -> must render after border.
                Region {
                    id: 0,
                    area: 10.0,
                    color: opaque(255, 0, 0),
                    node_indices: vec![1],
                    parent_region: -1,
                    ..Region::default()
                },
                // Border-touching region, same area -> must render first.
                Region {
                    id: 1,
                    area: 10.0,
                    color: opaque(0, 255, 0),
                    node_indices: vec![0],
                    parent_region: -1,
                    ..Region::default()
                },
                // Child of region 0 with huge area -> must still render AFTER parent 0.
                Region {
                    id: 2,
                    area: 999.0,
                    color: opaque(0, 0, 255),
                    node_indices: vec![1],
                    parent_region: 0,
                    is_hole: true,
                    ..Region::default()
                },
            ],
        );

        let order = compute_non_semantic_z_order(&vi, &ExporterSettings::default(), 10);
        assert_eq!(order, vec![1, 0, 2]);
    }

    #[test]
    fn larger_area_renders_under_smaller_detail_at_equal_depth() {
        let mut n = Node::new();
        n.pos = Vec2::new(5.0, 5.0);
        let vi = make_vi_with_regions(
            20,
            20,
            vec![n],
            vec![
                Region {
                    id: 0,
                    area: 4.0,
                    color: opaque(255, 0, 0),
                    node_indices: vec![0],
                    parent_region: -1,
                    ..Region::default()
                },
                Region {
                    id: 1,
                    area: 100.0,
                    color: opaque(0, 255, 0),
                    node_indices: vec![0],
                    parent_region: -1,
                    ..Region::default()
                },
                Region {
                    id: 2,
                    area: 25.0,
                    color: opaque(0, 0, 255),
                    node_indices: vec![0],
                    parent_region: -1,
                    ..Region::default()
                },
            ],
        );
        let order = compute_non_semantic_z_order(&vi, &ExporterSettings::default(), 10);
        assert_eq!(order, vec![1, 2, 0]);
    }
}
