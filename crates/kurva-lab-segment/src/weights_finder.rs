//! Regularized convex weight solver matching `WeightsFinder` (`generative_model.cpp`).
//!
//! Preserves exact `f32` arithmetic order for `m == 2` so palette pairs match bit-for-bit.

use kurva_lab_core::Color4;

pub const MAX_SEGS: usize = 10;

#[derive(Debug, Clone)]
pub struct WeightsFinder {
    pub num_segs: usize,
    pub seg_ids: [i32; MAX_SEGS],
    pub seg_colors: [Color4<f32>; MAX_SEGS],
    pub weights: [f64; MAX_SEGS],
}

impl Default for WeightsFinder {
    fn default() -> Self {
        Self {
            num_segs: 0,
            seg_ids: [-1; MAX_SEGS],
            seg_colors: [Color4::new(0.0, 0.0, 0.0, 0.0); MAX_SEGS],
            weights: [0.0; MAX_SEGS],
        }
    }
}

impl WeightsFinder {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn add_segment(&mut self, id: i32, color: Color4<f32>) {
        if self.num_segs >= MAX_SEGS {
            return;
        }
        if self.seg_ids[..self.num_segs].contains(&id) {
            return;
        }
        let i = self.num_segs;
        self.seg_ids[i] = id;
        self.seg_colors[i] = color;
        self.weights[i] = 0.0;
        self.num_segs += 1;
    }

    pub fn solve(&mut self, target: Color4<f32>, reg: f64) -> bool {
        let m = self.num_segs;
        if m == 0 {
            return false;
        }
        if m == 1 {
            self.weights[0] = 1.0;
            return true;
        }
        if m == 2 {
            // Exact float32 closed-form order from `WeightsFinder.c:1076-1120`.
            let d0 = self.seg_colors[1].d[0] - self.seg_colors[0].d[0];
            let d1 = self.seg_colors[1].d[1] - self.seg_colors[0].d[1];
            let d2 = self.seg_colors[1].d[2] - self.seg_colors[0].d[2];
            let d3 = self.seg_colors[1].d[3] - self.seg_colors[0].d[3];
            let s = d1 * d1 + d0 * d0 + 0.0_f32 + d2 * d2 + d3 * d3;
            if s > 0.0_f32 {
                let ds = s as f64;
                let num = (target.d[1] - self.seg_colors[0].d[1]) * d1
                    + (target.d[0] - self.seg_colors[0].d[0]) * d0
                    + 0.0_f32
                    + (target.d[2] - self.seg_colors[0].d[2]) * d2
                    + (target.d[3] - self.seg_colors[0].d[3]) * d3;
                let t0 = num as f64 / ds;
                let t = ((1.0 - (t0 + t0)) * (reg / (ds + 2.0 * reg)) + t0).clamp(0.0, 1.0);
                self.weights[0] = 1.0 - t;
                self.weights[1] = t;
            } else {
                self.weights[0] = 0.5;
                self.weights[1] = 0.5;
            }
            return true;
        }

        let m = m.min(9);
        let mut a = [0.0_f64; 81];
        let mut g = [0.0_f64; 9];
        for j in 0..m {
            for i in 0..m {
                let mut dot = 0.0;
                for c in 0..3 {
                    dot += self.seg_colors[i].d[c] as f64 * self.seg_colors[j].d[c] as f64;
                }
                a[i + j * m] = dot;
            }
            a[j + j * m] += reg;
            let mut gj = 0.0;
            for c in 0..3 {
                gj += self.seg_colors[j].d[c] as f64 * target.d[c] as f64;
            }
            g[j] = gj;
        }

        let mut active = [false; 9];
        let mut b = [0.0_f64; 81];
        for v in &mut b[..m] {
            *v = 1.0;
        }
        let mut b_rhs = [0.0_f64; 9];
        b_rhs[0] = 1.0;
        let mut w = [0.0_f64; 9];
        let mut a_inv_b = [0.0_f64; 81];
        let mut schur = [0.0_f64; 81];
        let mut rhs = [0.0_f64; 9];
        let mut lam = [0.0_f64; 9];
        let mut g_mod = [0.0_f64; 9];

        for nc in 1..=m {
            for c in 0..nc {
                if !cholesky_solve(
                    m,
                    &a[..m * m],
                    &b[c * m..(c + 1) * m],
                    &mut a_inv_b[c * m..(c + 1) * m],
                ) {
                    let u = 1.0 / self.num_segs as f64;
                    self.weights[..self.num_segs].fill(u);
                    return false;
                }
            }
            for j in 0..nc {
                for i in 0..nc {
                    let mut s = 0.0;
                    for k in 0..m {
                        s += b[k + i * m] * a_inv_b[k + j * m];
                    }
                    schur[i + j * nc] = s;
                }
                schur[j + j * nc] += 1e-12;
            }
            for c in 0..nc {
                let mut s = 0.0;
                for k in 0..m {
                    s += a_inv_b[k + c * m] * g[k];
                }
                rhs[c] = s - b_rhs[c];
            }
            if !cholesky_solve(nc, &schur[..nc * nc], &rhs[..nc], &mut lam[..nc]) {
                break;
            }
            g_mod[..m].copy_from_slice(&g[..m]);
            for c in 0..nc {
                let lc = lam[c];
                for k in 0..m {
                    g_mod[k] -= b[k + c * m] * lc;
                }
            }
            if !cholesky_solve(m, &a[..m * m], &g_mod[..m], &mut w[..m]) {
                break;
            }

            const KKT_VIOLATION_TOL: f64 = -1e-4;
            let mut worst_idx: Option<usize> = None;
            let mut worst_val = KKT_VIOLATION_TOL;
            for i in 0..m {
                if !active[i] && w[i] < worst_val {
                    worst_val = w[i];
                    worst_idx = Some(i);
                }
            }
            let Some(wi) = worst_idx else { break };
            if nc >= m {
                break;
            }
            active[wi] = true;
            let col_start = nc * m;
            b[col_start..col_start + m].fill(0.0);
            b[col_start + wi] = 1.0;
            b_rhs[nc] = 0.0;
        }

        let mut sum = 0.0;
        for i in 0..m {
            self.weights[i] = w[i].max(0.0);
            sum += self.weights[i];
        }
        if sum > 0.0 {
            for weight in &mut self.weights[..m] {
                *weight /= sum;
            }
        } else {
            self.weights[0] = 1.0;
        }
        true
    }
}

fn cholesky_solve(n: usize, a: &[f64], b: &[f64], x: &mut [f64]) -> bool {
    if n == 0 || n > 9 {
        return false;
    }
    let mut l = [0.0_f64; 81];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i + j * n];
            for k in 0..j {
                sum -= l[i + k * n] * l[j + k * n];
            }
            if i == j {
                if sum <= 1e-18 {
                    return false;
                }
                l[i + j * n] = sum.sqrt();
            } else {
                l[i + j * n] = sum / l[j + j * n];
            }
        }
    }
    let mut y = [0.0_f64; 9];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i + k * n] * y[k];
        }
        y[i] = sum / l[i + i * n];
    }
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k + i * n] * x[k];
        }
        x[i] = sum / l[i + i * n];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one_for_two_and_three_segments() {
        let mut wf2 = WeightsFinder::default();
        wf2.add_segment(0, Color4::new(0.0, 0.0, 0.0, 1.0));
        wf2.add_segment(1, Color4::new(1.0, 1.0, 1.0, 1.0));
        assert!(wf2.solve(Color4::new(0.25, 0.25, 0.25, 1.0), 0.0));
        assert!((wf2.weights[0] - 0.75).abs() < 1e-5);
        assert!((wf2.weights[1] - 0.25).abs() < 1e-5);

        let mut wf3 = WeightsFinder::default();
        wf3.add_segment(0, Color4::new(1.0, 0.0, 0.0, 1.0));
        wf3.add_segment(1, Color4::new(0.0, 1.0, 0.0, 1.0));
        wf3.add_segment(2, Color4::new(0.0, 0.0, 1.0, 1.0));
        assert!(wf3.solve(Color4::new(0.5, 0.5, 0.0, 1.0), 0.01));
        let sum: f64 = wf3.weights[..3].iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        assert!(wf3.weights[..3].iter().all(|&w| w >= 0.0));
    }
}
