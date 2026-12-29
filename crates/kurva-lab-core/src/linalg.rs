//! Pure-Rust linear algebra and Bezier curve utilities matching BLAS/LAPACK rounding order.
//!
//! Specifically preserves:
//! - `J^T J` accumulated from `0.0`, then `+ 1e-5` on diagonal (`dgemm_` order).
//! - LU column scaling with `factor = mat[row][col] * (1.0 / diag)` (`dgetrf_` order).

use crate::math::{Array2, Vec2};

/// Solves `A * X = B` in-place via Gaussian elimination with partial pivoting.
/// Column-major layout matches LAPACK `dgesv_`.
/// Returns `0` on success, or `k + 1` if pivot `k` is singular.
pub fn solve_linear_system(a: &mut Array2<f64>, b: &mut Array2<f64>) -> i32 {
    let n = a.dim0();
    if n == 0 {
        return 0;
    }
    let nrhs = b.dim1();
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a.get(k, k).abs();
        for i in (k + 1)..n {
            let v = a.get(i, k).abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = i;
            }
        }
        if pivot_abs == 0.0 {
            return (k + 1) as i32;
        }
        if pivot_row != k {
            for j in 0..n {
                let tmp = *a.get(k, j);
                *a.get_mut(k, j) = *a.get(pivot_row, j);
                *a.get_mut(pivot_row, j) = tmp;
            }
            for j in 0..nrhs {
                let tmp = *b.get(k, j);
                *b.get_mut(k, j) = *b.get(pivot_row, j);
                *b.get_mut(pivot_row, j) = tmp;
            }
        }
        let inv_diag = 1.0 / *a.get(k, k);
        for i in (k + 1)..n {
            // Exact LAPACK `dgetrf_` scaling order.
            let factor = *a.get(i, k) * inv_diag;
            *a.get_mut(i, k) = factor;
            for j in (k + 1)..n {
                let sub = factor * *a.get(k, j);
                *a.get_mut(i, j) -= sub;
            }
        }
    }
    // Forward substitution (L * Y = P * B).
    for k in 0..n {
        for i in (k + 1)..n {
            let factor = *a.get(i, k);
            for j in 0..nrhs {
                let sub = factor * *b.get(k, j);
                *b.get_mut(i, j) -= sub;
            }
        }
    }
    // Back substitution (U * X = Y).
    for k in (0..n).rev() {
        let diag = *a.get(k, k);
        for j in 0..nrhs {
            let xk = *b.get(k, j) / diag;
            *b.get_mut(k, j) = xk;
            for i in 0..k {
                let sub = xk * *a.get(i, k);
                *b.get_mut(i, j) -= sub;
            }
        }
    }
    0
}

/// 2D cubic Bezier curve with Bernstein control points and power-basis coefficients.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CubicBezier2 {
    pub cp: [Vec2<f64>; 4],
    pub coeffs: [Vec2<f64>; 4],
}

impl CubicBezier2 {
    #[inline]
    pub fn eval(&self, t: f64) -> Vec2<f64> {
        let u = 1.0 - t;
        let b0 = u * u * u;
        let b1 = 3.0 * u * u * t;
        let b2 = 3.0 * u * t * t;
        let b3 = t * t * t;
        Vec2::new(
            self.cp[0].x * b0 + self.cp[1].x * b1 + self.cp[2].x * b2 + self.cp[3].x * b3,
            self.cp[0].y * b0 + self.cp[1].y * b1 + self.cp[2].y * b2 + self.cp[3].y * b3,
        )
    }

    #[inline]
    pub fn eval_d1(&self, t: f64) -> Vec2<f64> {
        let omt = 1.0 - t;
        let a = 3.0 * omt * omt;
        let b = 6.0 * omt * t;
        let c = 3.0 * t * t;
        Vec2::new(
            a * (self.cp[1].x - self.cp[0].x)
                + b * (self.cp[2].x - self.cp[1].x)
                + c * (self.cp[3].x - self.cp[2].x),
            a * (self.cp[1].y - self.cp[0].y)
                + b * (self.cp[2].y - self.cp[1].y)
                + c * (self.cp[3].y - self.cp[2].y),
        )
    }

    #[inline]
    pub fn eval_d2(&self, t: f64) -> Vec2<f64> {
        let omt = 1.0 - t;
        let ax = self.cp[2].x - 2.0 * self.cp[1].x + self.cp[0].x;
        let ay = self.cp[2].y - 2.0 * self.cp[1].y + self.cp[0].y;
        let bx = self.cp[3].x - 2.0 * self.cp[2].x + self.cp[1].x;
        let by = self.cp[3].y - 2.0 * self.cp[2].y + self.cp[1].y;
        Vec2::new(6.0 * (omt * ax + t * bx), 6.0 * (omt * ay + t * by))
    }

    #[inline]
    pub fn de_casteljau_split(&self, t: f64) -> (Self, Self, Vec2<f64>) {
        let lerp =
            |a: Vec2<f64>, b: Vec2<f64>| Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
        let p01 = lerp(self.cp[0], self.cp[1]);
        let p12 = lerp(self.cp[1], self.cp[2]);
        let p23 = lerp(self.cp[2], self.cp[3]);
        let p012 = lerp(p01, p12);
        let p123 = lerp(p12, p23);
        let mid = lerp(p012, p123);
        let mut left = Self {
            cp: [self.cp[0], p01, p012, mid],
            ..Self::default()
        };
        let mut right = Self {
            cp: [mid, p123, p23, self.cp[3]],
            ..Self::default()
        };
        left.get_coefficients();
        right.get_coefficients();
        (left, right, mid)
    }

    pub fn get_coefficients(&mut self) {
        self.coeffs[0] = self.cp[0];
        self.coeffs[1] = self.cp[1].sub(self.cp[0]).scale(3.0);
        self.coeffs[2] = self.cp[0]
            .sub(self.cp[1].scale(2.0))
            .add(self.cp[2])
            .scale(3.0);
        self.coeffs[3] = Vec2::new(
            -self.cp[0].x + self.cp[1].x * 3.0 - self.cp[2].x * 3.0 + self.cp[3].x,
            -self.cp[0].y + self.cp[1].y * 3.0 - self.cp[2].y * 3.0 + self.cp[3].y,
        );
    }

    pub fn set_coefficients(&mut self) {
        let third = 1.0 / 3.0;
        let two_thirds = 2.0 / 3.0;
        self.cp[0] = self.coeffs[0];
        self.cp[1] = self.coeffs[0].add(self.coeffs[1].scale(third));
        self.cp[2] = self.coeffs[0]
            .add(self.coeffs[1].scale(two_thirds))
            .add(self.coeffs[2].scale(third));
        self.cp[3] = self.coeffs[0]
            .add(self.coeffs[1])
            .add(self.coeffs[2])
            .add(self.coeffs[3]);
    }

    /// Least-squares cubic fit with fixed endpoints `p0`, `p_end`.
    /// Accumulates `J^T J` from `0.0` before adding `1e-5` diagonal regularization.
    pub fn fit_data_fixed_ends(
        &mut self,
        t: &[f64],
        pts: &[Vec2<f64>],
        p0: Vec2<f64>,
        p_end: Vec2<f64>,
    ) -> bool {
        let n = pts.len();
        if n == 0 {
            return false;
        }
        let mut a = Array2::from_val(4, 4, 0.0);
        let mut b = Array2::from_val(4, 1, 0.0);

        for i in 0..n {
            let ti = t[i];
            let ui = 1.0 - ti;
            let tt = ti * ti;
            let b3 = tt * ti;
            let uu = ui * ui;
            let b0 = uu * ui;
            let rx = pts[i].x - (p0.x * b0 + p_end.x * b3);
            let ry = pts[i].y - (b0 * p0.y + b3 * p_end.y);
            let b1 = (uu * 3.0) * ti;
            let b2 = (ui * 3.0) * tt;

            *a.get_mut(0, 0) += b1 * b1;
            *a.get_mut(0, 2) += b1 * b2;
            *a.get_mut(2, 0) += b2 * b1;
            *a.get_mut(2, 2) += b2 * b2;
            *a.get_mut(1, 1) += b1 * b1;
            *a.get_mut(1, 3) += b1 * b2;
            *a.get_mut(3, 1) += b2 * b1;
            *a.get_mut(3, 3) += b2 * b2;

            *b.get_mut(0, 0) += b1 * rx;
            *b.get_mut(1, 0) += b1 * ry;
            *b.get_mut(2, 0) += b2 * rx;
            *b.get_mut(3, 0) += b2 * ry;
        }
        for d in 0..4 {
            *a.get_mut(d, d) += 1e-5;
        }
        let info = solve_linear_system(&mut a, &mut b);
        self.cp[0] = p0;
        self.cp[1] = Vec2::new(*b.get(0, 0), *b.get(1, 0));
        self.cp[2] = Vec2::new(*b.get(2, 0), *b.get(3, 0));
        self.cp[3] = p_end;
        self.get_coefficients();
        info == 0
    }
}

/// 2D quadratic Bezier curve with Bernstein control points and power-basis coefficients.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QuadBezier2 {
    pub cp: [Vec2<f64>; 3],
    pub coeffs: [Vec2<f64>; 3],
}

impl QuadBezier2 {
    #[inline]
    pub fn eval(&self, t: f64) -> Vec2<f64> {
        let u = 1.0 - t;
        let b0 = u * u;
        let b1 = 2.0 * u * t;
        let b2 = t * t;
        Vec2::new(
            self.cp[0].x * b0 + self.cp[1].x * b1 + self.cp[2].x * b2,
            self.cp[0].y * b0 + self.cp[1].y * b1 + self.cp[2].y * b2,
        )
    }

    pub fn get_coefficients(&mut self) {
        self.coeffs[0] = self.cp[0];
        self.coeffs[1] = self.cp[1].sub(self.cp[0]).scale(2.0);
        self.coeffs[2] = self.cp[0].sub(self.cp[1].scale(2.0)).add(self.cp[2]);
    }

    pub fn fit_data_fixed_ends(
        &mut self,
        t: &[f64],
        pts: &[Vec2<f64>],
        p0: Vec2<f64>,
        p_end: Vec2<f64>,
    ) -> bool {
        let n = pts.len();
        if n == 0 {
            return false;
        }
        let mut a = 0.0;
        let mut rhs_x = 0.0;
        let mut rhs_y = 0.0;
        for i in 0..n {
            let ti = t[i];
            let ui = 1.0 - ti;
            let b0 = ui * ui;
            let b1 = 2.0 * ui * ti;
            let b2 = ti * ti;
            let rx = pts[i].x - (b0 * p0.x + b2 * p_end.x);
            let ry = pts[i].y - (b0 * p0.y + b2 * p_end.y);
            a += b1 * b1;
            rhs_x += b1 * rx;
            rhs_y += b1 * ry;
        }
        a += 1e-5;
        self.cp[0] = p0;
        self.cp[1] = Vec2::new(rhs_x / a, rhs_y / a);
        self.cp[2] = p_end;
        self.get_coefficients();
        true
    }
}
