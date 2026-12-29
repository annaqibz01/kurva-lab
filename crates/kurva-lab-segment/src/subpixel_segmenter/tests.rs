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
