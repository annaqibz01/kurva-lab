use kurva_lab_core::{Array2, Color4, PixelSegmentation};

use super::preconvert_image_colors;
use super::rag::run_rag_merge;
use super::state::ExactSegState;

#[test]
fn rag_merge_merges_closest_oklab_neighbor_first() {
    let (w, h) = (3usize, 3usize);
    let mut img = Array2::new(w, h);
    for y in 0..h {
        *img.get_mut(0, y) = Color4::new(0, 0, 0, 255);
        *img.get_mut(2, y) = Color4::new(255, 255, 255, 255);
        *img.get_mut(1, y) = if y == 1 {
            Color4::new(220, 220, 220, 255)
        } else {
            Color4::new(0, 0, 0, 255)
        };
    }
    let mut pseg = PixelSegmentation::default();
    pseg.seg_map.set_size(w, h);
    for y in 0..h {
        *pseg.seg_map.map.get_mut(0, y) = 0;
        *pseg.seg_map.map.get_mut(2, y) = 2;
        *pseg.seg_map.map.get_mut(1, y) = if y == 1 { 1 } else { 0 };
    }
    let colors = preconvert_image_colors(&img);
    let mut st = ExactSegState::from_segmentation(&pseg);
    st.update_statistics(&colors);
    run_rag_merge(&mut st, 0.0, 2, 0.0, 1.0);
    st.update_statistics(&colors);
    assert_eq!(st.map[1 + w], st.map[2 + w]);
    assert_ne!(st.map[1 + w], st.map[w]);
}
