//! Priority-queue Region Adjacency Graph (RAG) merging in Oklab space.

use std::collections::BinaryHeap;

use super::compute_merge_metric;
use super::state::ExactSegState;

#[derive(Debug, Clone, Copy)]
struct RagEdge {
    cost: f32,
    u: usize,
    v: usize,
    vu: u32,
    vv: u32,
}

impl PartialEq for RagEdge {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits()
            && self.u == other.u
            && self.v == other.v
            && self.vu == other.vu
            && self.vv == other.vv
    }
}

impl Eq for RagEdge {}

impl PartialOrd for RagEdge {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RagEdge {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap order: lowest cost popped first, deterministic (u, v) tie-breaker.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
            .then_with(|| other.vu.cmp(&self.vu))
            .then_with(|| other.vv.cmp(&self.vv))
    }
}

struct RagGraph {
    adj: Vec<Vec<usize>>,
    alive: Vec<bool>,
    ver: Vec<u32>,
    spw: f32,
    spp: f32,
}

impl RagGraph {
    fn absorb(&mut self, st: &mut ExactSegState, a: usize, b: usize) -> usize {
        let (keep, drop) = if st.cnt[a] >= st.cnt[b] {
            (a, b)
        } else {
            (b, a)
        };
        st.merge_segments(keep, drop);
        self.alive[drop] = false;
        self.ver[keep] = self.ver[keep].wrapping_add(1);

        let moved = std::mem::take(&mut self.adj[drop]);
        if let Ok(pos) = self.adj[keep].binary_search(&drop) {
            self.adj[keep].remove(pos);
        }
        for nb in moved {
            if let Ok(pos) = self.adj[nb].binary_search(&drop) {
                self.adj[nb].remove(pos);
            }
            if nb != keep && self.alive[nb] {
                if let Err(pos) = self.adj[keep].binary_search(&nb) {
                    self.adj[keep].insert(pos, nb);
                }
                if let Err(pos) = self.adj[nb].binary_search(&keep) {
                    self.adj[nb].insert(pos, keep);
                }
            }
        }
        keep
    }

    fn push_edge(
        &self,
        st: &ExactSegState,
        heap: &mut BinaryHeap<RagEdge>,
        a: usize,
        b: usize,
        max_cost: Option<f32>,
    ) {
        if !self.alive[a] || !self.alive[b] {
            return;
        }
        let cost = compute_merge_metric(
            st.cnt[a], st.sum[a], st.cnt[b], st.sum[b], self.spw, self.spp,
        );
        if !cost.is_finite() || max_cost.is_some_and(|lim| cost >= lim) {
            return;
        }
        let (u, v, vu, vv) = if a < b {
            (a, b, self.ver[a], self.ver[b])
        } else {
            (b, a, self.ver[b], self.ver[a])
        };
        heap.push(RagEdge { cost, u, v, vu, vv });
    }
}

fn build_rag_adjacency(st: &ExactSegState, n_seg: usize) -> (Vec<(usize, usize)>, Vec<Vec<usize>>) {
    let (w, h) = (st.w, st.h);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut last_pair = (usize::MAX, usize::MAX);
    let mut push_pair = |au: usize, bu: usize| {
        let p = if au < bu { (au, bu) } else { (bu, au) };
        if p != last_pair {
            pairs.push(p);
            last_pair = p;
        }
    };
    for y in 0..h {
        let row = y * w;
        let has_down = y + 1 < h;
        for x in 0..w {
            let k = row + x;
            let a = st.map[k];
            if a < 0 || a as usize >= n_seg {
                continue;
            }
            let au = a as usize;
            if x + 1 < w {
                let b = st.map[k + 1];
                if b >= 0 && (b as usize) < n_seg && b != a {
                    push_pair(au, b as usize);
                }
            }
            if has_down {
                let b = st.map[k + w];
                if b >= 0 && (b as usize) < n_seg && b != a {
                    push_pair(au, b as usize);
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_seg];
    for &(u, v) in &pairs {
        adj[u].push(v);
        adj[v].push(u);
    }
    (pairs, adj)
}

fn execute_rag_merges(
    rag: &mut RagGraph,
    st: &mut ExactSegState,
    heap: &mut BinaryHeap<RagEdge>,
    lam_fin: f32,
) -> usize {
    let mut merges = 0usize;
    while let Some(edge) = heap.pop() {
        if edge.cost >= lam_fin {
            break;
        }
        if !rag.alive[edge.u]
            || !rag.alive[edge.v]
            || rag.ver[edge.u] != edge.vu
            || rag.ver[edge.v] != edge.vv
        {
            continue;
        }
        let keep = rag.absorb(st, edge.u, edge.v);
        merges += 1;
        let nbs: Vec<usize> = rag.adj[keep].clone();
        for nb in nbs {
            rag.push_edge(st, heap, keep, nb, Some(lam_fin));
        }
    }
    merges
}

fn merge_small_specks(rag: &mut RagGraph, st: &mut ExactSegState, min_px: usize) -> usize {
    if min_px == 0 {
        return 0;
    }
    let mut merges = 0usize;
    let mut specks = BinaryHeap::new();
    for (u, &is_alive) in rag.alive.iter().enumerate() {
        if is_alive && st.cnt[u] < min_px {
            for &v in &rag.adj[u] {
                rag.push_edge(st, &mut specks, u, v, None);
            }
        }
    }
    while let Some(edge) = specks.pop() {
        if !rag.alive[edge.u]
            || !rag.alive[edge.v]
            || rag.ver[edge.u] != edge.vu
            || rag.ver[edge.v] != edge.vv
            || (st.cnt[edge.u] >= min_px && st.cnt[edge.v] >= min_px)
        {
            continue;
        }
        let keep = rag.absorb(st, edge.u, edge.v);
        merges += 1;
        if st.cnt[keep] < min_px {
            let nbs: Vec<usize> = rag.adj[keep].clone();
            for nb in nbs {
                rag.push_edge(st, &mut specks, keep, nb, None);
            }
        }
    }
    merges
}

/// Global priority-queue Region Adjacency Graph (RAG) merge in Oklab space.
pub(super) fn run_rag_merge(
    st: &mut ExactSegState,
    lam_fin: f32,
    min_px: usize,
    spw: f32,
    spp: f32,
) -> usize {
    let n_seg = (st.max_id + 1).max(0) as usize;
    if n_seg <= 1 {
        return 0;
    }
    let (pairs, adj) = build_rag_adjacency(st, n_seg);
    let mut rag = RagGraph {
        adj,
        alive: (0..n_seg).map(|i| st.cnt[i] > 0).collect(),
        ver: vec![0u32; n_seg],
        spw,
        spp,
    };
    let mut heap = BinaryHeap::with_capacity(pairs.len());
    for &(u, v) in &pairs {
        rag.push_edge(st, &mut heap, u, v, Some(lam_fin));
    }
    execute_rag_merges(&mut rag, st, &mut heap, lam_fin)
        + merge_small_specks(&mut rag, st, min_px)
}
