//! AA sub-pixel node initialization and corner puncturing for legacy `contour_smoother`.

use kurva_lab_core::{
    Array2, Color4, INV_255_F32, Palette, PixelMap, Vec2, VectorImage, my_prng_vm,
};
use kurva_lab_segment::WeightsFinder;

use super::is_probably_punctured_node;

pub(super) fn initialize_node_positions_aa(
    vi: &mut VectorImage,
    src: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    pal: &Palette,
    perturbation_range: f64,
) {
    let (w, h) = (vi.width as i32, vi.height as i32);
    let can_init = seg_map.width() == vi.width
        && seg_map.height() == vi.height
        && src.width() == vi.width
        && src.height() == vi.height
        && !pal.is_empty()
        && !vi.regions.is_empty();

    let mut wf = WeightsFinder::default();
    for i in 0..vi.nodes.len() {
        let init_pos = vi.nodes[i].init_pos;
        vi.nodes[i].pos = init_pos;
        let (ix, iy) = (init_pos.x.round() as i32, init_pos.y.round() as i32);
        if ix <= 0 || ix >= w || iy <= 0 || iy >= h {
            continue;
        }
        if can_init {
            let (d0, d1) = compute_node_subpixel_shift(vi, src, seg_map, pal, &mut wf, ix, iy);
            vi.nodes[i].pos.x += d0;
            vi.nodes[i].pos.y += d1;
        }
        if perturbation_range > 0.0 {
            let range = perturbation_range + perturbation_range;
            vi.nodes[i].pos.x += my_prng_vm() * range - perturbation_range;
            vi.nodes[i].pos.y += my_prng_vm() * range - perturbation_range;
        }
    }
}

fn compute_node_subpixel_shift(
    vi: &VectorImage,
    src: &Array2<Color4<u8>>,
    seg_map: &PixelMap,
    pal: &Palette,
    wf: &mut WeightsFinder,
    ix: i32,
    iy: i32,
) -> (f64, f64) {
    const NB8_X: [i32; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];
    const NB8_Y: [i32; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];
    const C: f64 = std::f64::consts::FRAC_1_SQRT_2;

    let (w, h) = (vi.width as i32, vi.height as i32);
    let mut p4 = [-1i32; 4];
    for dy in 0..2_i32 {
        for dx in 0..2_i32 {
            let (px, py) = (ix - 1 + dx, iy - 1 + dy);
            if px >= 0 && px < w && py >= 0 && py < h {
                let rid = *seg_map.map.get(px as usize, py as usize);
                if rid >= 0 && (rid as usize) < vi.regions.len() {
                    p4[(dy * 2 + dx) as usize] = vi.regions[rid as usize].palette_idx;
                }
            }
        }
    }

    let mut wt = [[0.0_f64; 2]; 2];
    for oy in 0..2_i32 {
        for ox in 0..2_i32 {
            let (px, py) = (ix - 1 + ox, iy - 1 + oy);
            if px < 0 || px >= w || py < 0 || py >= h {
                continue;
            }
            wf.reset();
            let add_nb = |wf: &mut WeightsFinder, nx: i32, ny: i32| {
                if nx < 0 || nx >= w || ny < 0 || ny >= h {
                    return;
                }
                let rid = *seg_map.map.get(nx as usize, ny as usize);
                if rid < 0 || (rid as usize) >= vi.regions.len() {
                    return;
                }
                let pid = vi.regions[rid as usize].palette_idx;
                if pid < 0 || (pid as usize) >= pal.len() {
                    return;
                }
                wf.add_segment(pid, pal.colors[pid as usize]);
            };
            add_nb(wf, px, py);
            for n in 0..8 {
                add_nb(wf, px + NB8_X[n], py + NB8_Y[n]);
            }
            let uc = *src.get(px as usize, py as usize);
            let target = Color4::new(
                uc.d[0] as f32 * INV_255_F32,
                uc.d[1] as f32 * INV_255_F32,
                uc.d[2] as f32 * INV_255_F32,
                uc.d[3] as f32 * INV_255_F32,
            );
            wf.solve(target, 0.01);
            for &want in &p4 {
                for r in 0..wf.num_segs {
                    if wf.seg_ids[r] == want {
                        if r != 0 {
                            wt[oy as usize][ox as usize] += wf.weights[r];
                        }
                        break;
                    }
                }
            }
        }
    }
    let d0 = ((-C) * (wt[1][0] - wt[0][1]) + (-C) * (wt[0][0] - wt[1][1])) * 0.5;
    let d1 = ((wt[0][0] - wt[1][1]) * (-C) + (wt[1][0] - wt[0][1]) * C) * 0.5;
    // Clamp sub-pixel displacement to 1/3 px so nodes do not cross neighboring pixel centers (0.5 px).
    const AA_INIT_MAX_SHIFT_PX: f64 = 1.0 / 3.0;
    (
        d0.clamp(-AA_INIT_MAX_SHIFT_PX, AA_INIT_MAX_SHIFT_PX),
        d1.clamp(-AA_INIT_MAX_SHIFT_PX, AA_INIT_MAX_SHIFT_PX),
    )
}

fn extract_features_21(wp: &[Vec2<f64>; 7]) -> ([f64; 21], bool) {
    let mut u = [Vec2::new(0.0, 0.0); 6];
    let mut l = [0.0_f64; 6];
    for m in 0..6 {
        let e = wp[m + 1].sub(wp[m]);
        l[m] = e.norm();
        u[m] = if l[m] > 0.0 { e.scale(1.0 / l[m]) } else { e };
    }
    let mut a = [0.0_f64; 5];
    for m in 0..5 {
        a[m] = 2.0 - 2.0 * u[m].dot(u[m + 1]);
    }
    let (s_out, s_in, o_in, o_out) = if a[1] <= a[3] {
        (a[0], a[1], a[3], a[4])
    } else {
        (a[4], a[3], a[1], a[0])
    };
    let mut f = [0.0_f64; 21];
    f[0] = a[0] + a[1] + a[3] + a[4];
    f[1] = a[1] + a[3];
    f[2] = s_out + s_in + o_out;
    f[3] = s_out + s_in;
    f[4] = s_out;
    f[5] = s_in;
    f[6] = a[2];
    f[7] = o_in;
    f[8] = o_out;
    f[9..15].copy_from_slice(&l);
    let max_a = a.into_iter().fold(f64::MIN, f64::max);
    let is_peak = a[2] == max_a;
    f[15] = if is_peak { 1.0 } else { 0.0 };

    let mut flk = [a[0], a[1], a[3], a[4]];
    flk.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    f[16] = flk[0];
    f[17] = flk[1];
    let mean4 = 0.25 * (flk[0] + flk[1] + flk[2] + flk[3]);
    let var4: f64 = flk.iter().map(|v| (v - mean4).powi(2)).sum();
    f[18] = (var4 * 0.25).sqrt();

    let mut tri = [s_out, s_in, o_out];
    tri.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    f[19] = tri[1];
    let mean3 = (tri[0] + tri[1] + tri[2]) / 3.0;
    let var3: f64 = tri.iter().map(|v| (v - mean3).powi(2)).sum();
    f[20] = (var3 / 3.0).sqrt();

    (f, is_peak)
}

pub(super) fn puncture_corners(vi: &mut VectorImage) {
    for r in 0..vi.regions.len() {
        let n = vi.regions[r].node_indices.len();
        if n <= 6 {
            continue;
        }
        for k in 0..n {
            let mut wp = [Vec2::new(0.0, 0.0); 7];
            for (m, p) in wp.iter_mut().enumerate() {
                let idx = (k + n + m - 3) % n;
                *p = vi.nodes[vi.regions[r].node_indices[idx]].pos;
            }
            let (f, is_peak) = extract_features_21(&wp);
            if is_peak {
                vi.regions[r].contour_elements[k].flags |= 0x08;
            }
            if is_probably_punctured_node(&f) {
                let nid = vi.regions[r].node_indices[k];
                vi.nodes[nid].node_type = 3;
                vi.regions[r].contour_elements[k].flags |= 0x01;
            }
        }
    }
}
