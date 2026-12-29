use super::state::{ExactSubPixelState, SubSeg};

#[test]
fn union_find_redirect_chains_correctly() {
    let mut st = ExactSubPixelState {
        w: 4,
        h: 1,
        max_id: 3,
        map: vec![0, 1, 2, 3],
        redir: vec![0, 1, 2, 3],
        redir_dirty: false,
        segs: vec![SubSeg::default(); 4],
        pixel_costs: Vec::new(),
        use_pal_indices: false,
        use_24: false,
        self_weight_eps: 0.1,
        self_weight_pen_low: 0.01,
        self_weight_pen_high: 1.0,
        lambda_f: 0.1,
        beach_lambda_f: 1e-5,
        use_connected_24_iter: false,
        max_iter: 20,
    };

    st.redirect(1, 2); // 2 -> 1
    st.redirect(0, 1); // 1 -> 0 (so 2 -> 1 -> 0)
    st.redirect(2, 3); // 3 -> root(2) = 0

    assert_eq!(st.id_of(0), 0);
    assert_eq!(st.id_of(1), 0);
    assert_eq!(st.id_of(2), 0);
    assert_eq!(st.id_of(3), 0);

    st.flush_redirects();
    assert_eq!(st.map, vec![0, 0, 0, 0]);
    assert_eq!(st.redir, vec![0, 1, 2, 3]);
    assert!(!st.redir_dirty);
}

#[test]
fn sorted_boundary_merge_promotes_shared_interior_pixel() {
    use kurva_lab_core::{Array2, Color4, Palette};

    // 4x1 row: [seg0, seg0, seg1, seg1]. Pixel 1 (owned by seg0) and pixel 2
    // (owned by seg1) are on both boundaries and become interior after merge.
    let (w, h) = (4usize, 1usize);
    let mut img = Array2::new(w, h);
    for x in 0..w {
        *img.get_mut(x, 0) = Color4::new(100, 120, 140, 255);
    }
    let pal = Palette::default();
    let mut st = ExactSubPixelState {
        w,
        h,
        max_id: 1,
        map: vec![0, 0, 1, 1],
        redir: vec![0, 1],
        redir_dirty: false,
        segs: vec![SubSeg::default(); 2],
        pixel_costs: vec![0.0; w * h],
        use_pal_indices: false,
        use_24: false,
        self_weight_eps: 0.1,
        self_weight_pen_low: 0.01,
        self_weight_pen_high: 1.0,
        lambda_f: 0.1,
        beach_lambda_f: 1e-5,
        use_connected_24_iter: false,
        max_iter: 20,
    };
    st.segs[0].num_pixels = 2;
    st.segs[0].interior_count = 1;
    st.segs[0].boundary_pixels = vec![1, 2];
    st.segs[1].num_pixels = 2;
    st.segs[1].interior_count = 1;
    st.segs[1].boundary_pixels = vec![1, 2, 3];

    st.merge_segments(&img, &pal, 0, 1);

    assert!(
        st.segs[1].boundary_pixels.is_empty(),
        "merged src boundary should be drained"
    );
    // Pixels 1 and 2 are shared and now fully surrounded by seg 0 -> promoted.
    // Pixel 3 was only in src's boundary -> stays sorted in target's boundary.
    assert_eq!(st.segs[0].boundary_pixels, vec![3]);
    assert_eq!(st.segs[0].interior_count, 4);
    assert_eq!(st.segs[0].num_pixels, 4);
}

#[test]
fn snap_colors_to_palette_picks_nearest_oklab_color() {
    use kurva_lab_core::{Color4, Palette};

    let mut pal = Palette::default();
    // Index 0: warm dark brown, index 1: bright green (BGRA float [0..1]).
    pal.colors.push(Color4::new(0.10, 0.20, 0.35, 1.0));
    pal.colors.push(Color4::new(0.15, 0.80, 0.15, 1.0));
    let mut st = ExactSubPixelState {
        w: 2,
        h: 1,
        max_id: 0,
        map: vec![0, 0],
        redir: vec![0],
        redir_dirty: false,
        segs: vec![SubSeg {
            palette_idx: -1,
            interior_count: 2,
            mean_color_f: [0.11, 0.22, 0.33, 1.0],
            ..SubSeg::default()
        }],
        pixel_costs: Vec::new(),
        use_pal_indices: false,
        use_24: false,
        self_weight_eps: 0.1,
        self_weight_pen_low: 0.01,
        self_weight_pen_high: 1.0,
        lambda_f: 0.1,
        beach_lambda_f: 1e-5,
        use_connected_24_iter: false,
        max_iter: 20,
    };

    st.snap_colors_to_palette(&pal, 1);
    assert_eq!(st.segs[0].palette_idx, 0);
    assert_eq!(st.segs[0].mean_color_f, pal.colors[0].d);
}
