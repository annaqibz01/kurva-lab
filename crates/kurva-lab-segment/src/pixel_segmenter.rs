//! Pixel-level connected-component segmentation and merging matching `segmenters.cpp`.

use kurva_lab_core::{Array2, Color4, Palette, PixelSegment, PixelSegmentation};

/// Initializes `PixelSegmentation` from the closest palette index for each pixel.
pub fn init_pixel_segmentation(img: &Array2<Color4<u8>>, pal: &Palette) -> PixelSegmentation {
    let w = img.width();
    let h = img.height();
    let mut seg = PixelSegmentation::default();
    seg.seg_map.set_size(w, h);
    seg.palette = pal.clone();

    if pal.is_empty() || w == 0 || h == 0 {
        return seg;
    }

    for k in 0..(w * h) {
        let (idx, _) = pal.find_closest_color_index(img.data()[k].to_f32());
        seg.seg_map.map.data_mut()[k] = idx as i32;
    }
    relabel_connected_components(&mut seg, img);
    seg
}

/// Relabels 4-connected regions sequentially and updates segment statistics.
pub fn relabel_connected_components(seg: &mut PixelSegmentation, img: &Array2<Color4<u8>>) {
    let w = seg.seg_map.width();
    let h = seg.seg_map.height();
    let n = w * h;
    let map = seg.seg_map.map.data_mut();
    let mut stack = Vec::with_capacity(1024);
    let mut new_id = 0i32;

    for k in 0..n {
        let old_id = map[k];
        if old_id >= 0 {
            let marker = !new_id;
            stack.clear();
            stack.push(k);
            map[k] = marker;
            while let Some(cur) = stack.pop() {
                let cx = cur % w;
                let cy = cur / w;
                if cx + 1 < w && map[cur + 1] == old_id {
                    map[cur + 1] = marker;
                    stack.push(cur + 1);
                }
                if cx > 0 && map[cur - 1] == old_id {
                    map[cur - 1] = marker;
                    stack.push(cur - 1);
                }
                if cy + 1 < h && map[cur + w] == old_id {
                    map[cur + w] = marker;
                    stack.push(cur + w);
                }
                if cy > 0 && map[cur - w] == old_id {
                    map[cur - w] = marker;
                    stack.push(cur - w);
                }
            }
            new_id += 1;
        }
    }
    for v in map.iter_mut() {
        *v = !*v;
    }
    let n_seg = new_id.max(0) as usize;
    seg.seg_map.num_ids = n_seg;
    seg.segments = (0..n_seg)
        .map(|id| PixelSegment {
            id,
            palette_idx: -1,
            active: false,
            x_min: w,
            y_min: h,
            ..PixelSegment::default()
        })
        .collect();

    let mut sum_f = vec![[0.0_f32; 4]; n_seg];
    for y in 0..h {
        for x in 0..w {
            let k = x + y * w;
            let id = map[k];
            if id < 0 || id as usize >= n_seg {
                continue;
            }
            let sid = id as usize;
            let s = &mut seg.segments[sid];
            s.num_pixels += 1;
            s.active = true;
            s.pixels.push(k);
            s.x_min = s.x_min.min(x);
            s.x_max = s.x_max.max(x);
            s.y_min = s.y_min.min(y);
            s.y_max = s.y_max.max(y);
            let px = img.data()[k];
            for c in 0..4 {
                sum_f[sid][c] += px.d[c] as f32 * 0.003_921_569_f32;
            }
        }
    }

    for (sid, s) in seg.segments.iter_mut().enumerate() {
        if s.num_pixels == 0 {
            continue;
        }
        let inv = 1.0_f32 / s.num_pixels as f32;
        for c in 0..4 {
            s.sum_color[c] = sum_f[sid][c] as f64;
            s.mean_color.d[c] = sum_f[sid][c] * inv;
        }
        if !seg.palette.is_empty() {
            let (pidx, _) = seg.palette.find_closest_color_index(s.mean_color);
            s.palette_idx = pidx as i32;
        }
    }
}

/// Exact float32 merge metric matching `ExactSegState::computeMergeMetric`.
#[inline]
pub fn compute_merge_metric(
    n1: usize,
    sum1: [f32; 4],
    n2: usize,
    sum2: [f32; 4],
    spw: f32,
    spp: f32,
) -> f32 {
    let fn1 = n1 as f32;
    let fn2 = n2 as f32;
    let fn12 = (n1 + n2) as f32;
    let a0 = sum1[0] * sum1[0];
    let a1 = sum1[1] * sum1[1];
    let a2 = sum1[2] * sum1[2];
    let a3 = sum1[3] * sum1[3];
    let b0 = sum2[0] * sum2[0];
    let b1 = sum2[1] * sum2[1];
    let b2 = sum2[2] * sum2[2];
    let b3 = sum2[3] * sum2[3];
    let t0 = sum1[0] + sum2[0];
    let t1 = sum1[1] + sum2[1];
    let t2 = sum1[2] + sum2[2];
    let t3 = sum1[3] + sum2[3];
    let c0 = t0 * t0;
    let c1 = t1 * t1;
    let c2 = t2 * t2;
    let c3 = t3 * t3;
    let e1 = (a3 + (a2 + (a1 + a0))) / fn1;
    let e2 = (b3 + (b2 + (b1 + b0))) / fn2;
    let e12 = (c3 + (c2 + (c1 + c0))) / fn12;
    let mut m = (e1 + e2) - e12;
    if spw > 0.0_f32 {
        let p1 = 1.0_f32 / (fn1 as f64).powf(spp as f64) as f32;
        let p2 = 1.0_f32 / (fn2 as f64).powf(spp as f64) as f32;
        let p12 = 1.0_f32 / (fn12 as f64).powf(spp as f64) as f32;
        m -= ((p1 + p2) - p12) * spw;
    }
    m
}
