//! Grid-corner boundary tracing from `PixelMap` into `VectorImage` topology.

use std::collections::BTreeMap;

use kurva_lab_core::{ContourElement, Node, PixelSegmentation, Region, Vec2, VectorImage};

/// Traces exact 4-connected region boundaries on the integer pixel-corner grid.
pub fn trace_boundaries(pseg: &PixelSegmentation) -> VectorImage {
    let mut vi = VectorImage::default();
    let w = pseg.seg_map.width();
    let h = pseg.seg_map.height();
    vi.width = w;
    vi.height = h;
    if w == 0 || h == 0 || pseg.segments.is_empty() {
        return vi;
    }

    let map = pseg.seg_map.map.data();
    let n_seg = pseg.segments.len();
    let mut corner_to_node: BTreeMap<(usize, usize), usize> = BTreeMap::new();

    let mut get_or_add_node = |x: usize, y: usize, nodes: &mut Vec<Node>| -> usize {
        if let Some(&id) = corner_to_node.get(&(x, y)) {
            return id;
        }
        let id = nodes.len();
        let mut n = Node::new();
        n.pos = Vec2::new(x as f64, y as f64);
        n.init_pos = n.pos;
        nodes.push(n);
        corner_to_node.insert((x, y), id);
        id
    };

    for sid in 0..n_seg {
        let seg = &pseg.segments[sid];
        if !seg.active || seg.num_pixels == 0 {
            continue;
        }
        let color = if seg.palette_idx >= 0 && (seg.palette_idx as usize) < pseg.palette.len() {
            pseg.palette.get_color_u8(seg.palette_idx as usize)
        } else {
            seg.mean_color.to_u8()
        };

        // Collect directed boundary half-edges around region `sid` (CW in screen coords).
        let mut adj: BTreeMap<(usize, usize), Vec<((usize, usize), i32)>> = BTreeMap::new();
        for &k in &seg.pixels {
            let x = k % w;
            let y = k / w;
            // Top edge: (x, y) -> (x+1, y)
            let top = if y > 0 { map[x + (y - 1) * w] } else { -1 };
            if top != sid as i32 {
                adj.entry((x, y)).or_default().push(((x + 1, y), top));
            }
            // Right edge: (x+1, y) -> (x+1, y+1)
            let right = if x + 1 < w { map[(x + 1) + y * w] } else { -1 };
            if right != sid as i32 {
                adj.entry((x + 1, y))
                    .or_default()
                    .push(((x + 1, y + 1), right));
            }
            // Bottom edge: (x+1, y+1) -> (x, y+1)
            let bot = if y + 1 < h { map[x + (y + 1) * w] } else { -1 };
            if bot != sid as i32 {
                adj.entry((x + 1, y + 1))
                    .or_default()
                    .push(((x, y + 1), bot));
            }
            // Left edge: (x, y+1) -> (x, y)
            let left = if x > 0 { map[(x - 1) + y * w] } else { -1 };
            if left != sid as i32 {
                adj.entry((x, y + 1)).or_default().push(((x, y), left));
            }
        }

        let Some(&start) = adj.keys().next() else {
            continue;
        };
        let mut cur = start;
        let mut node_indices = Vec::new();
        let mut contour_elements = Vec::new();

        for _ in 0..=w * h * 4 {
            let nid = get_or_add_node(cur.0, cur.1, &mut vi.nodes);
            vi.nodes[nid].ref_count += 1;
            node_indices.push(nid);

            let Some(edges) = adj.get_mut(&cur) else {
                break;
            };
            if edges.is_empty() {
                break;
            }
            let (next, nbr) = edges.remove(0);
            contour_elements.push(ContourElement {
                neighbor_region: nbr,
                step_length: 1,
                flags: 0,
            });
            cur = next;
            if cur == start {
                break;
            }
        }

        if node_indices.len() >= 3 {
            let rid = vi.regions.len();
            vi.regions.push(Region {
                id: rid,
                area: 0.0,
                palette_idx: seg.palette_idx,
                color,
                node_indices,
                contour_elements,
                neighbors: Vec::new(),
                parent_region: -1,
                children: Vec::new(),
                curve_refs: Vec::new(),
                is_hole: false,
                is_shadowing: false,
            });
        }
    }

    vi.update_all_areas();
    vi
}
