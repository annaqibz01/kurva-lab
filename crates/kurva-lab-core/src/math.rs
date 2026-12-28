//! Core numeric primitives, color types, column-major arrays, and deterministic PRNG.
//!
//! Matches `sla.hpp` / `sla.cpp` semantics from `vector-machine-re`.

use std::cell::Cell;

/// Exact IEEE-754 float32 representation of `1.0 / 255.0` (`0x3b808081`).
pub const INV_255_F32: f32 = 0.003_921_569_f32;
pub const INV_255_F64: f64 = 0.003_921_568_627_450_98_f64;

/// 2D vector matching `sla::Vec<T, 2>`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec2<T> {
    pub x: T,
    pub y: T,
}

impl<T> Vec2<T> {
    #[inline]
    pub const fn new(x: T, y: T) -> Self {
        Self { x, y }
    }
}

impl Vec2<f64> {
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn dist_sq(self, o: Self) -> f64 {
        self.sub(o).norm_sq()
    }

    #[inline]
    pub fn dist(self, o: Self) -> f64 {
        self.dist_sq(o).sqrt()
    }
}

/// BGRA 4-channel color matching `sla::Color4<T>` memory layout (`[B, G, R, A]`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Color4<T> {
    pub d: [T; 4],
}

impl<T: Copy> Color4<T> {
    #[inline]
    pub const fn new(b: T, g: T, r: T, a: T) -> Self {
        Self { d: [b, g, r, a] }
    }

    #[inline]
    pub const fn b(self) -> T {
        self.d[0]
    }
    #[inline]
    pub const fn g(self) -> T {
        self.d[1]
    }
    #[inline]
    pub const fn r(self) -> T {
        self.d[2]
    }
    #[inline]
    pub const fn a(self) -> T {
        self.d[3]
    }
}

impl Color4<u8> {
    #[inline]
    pub fn pack_le(self) -> u32 {
        u32::from_le_bytes(self.d)
    }

    #[inline]
    pub fn to_f32(self) -> Color4<f32> {
        Color4::new(
            self.d[0] as f32 * INV_255_F32,
            self.d[1] as f32 * INV_255_F32,
            self.d[2] as f32 * INV_255_F32,
            self.d[3] as f32 * INV_255_F32,
        )
    }

    #[inline]
    pub fn dist_sq_f64(self, o: Self) -> f64 {
        let d0 = self.d[0] as f64 - o.d[0] as f64;
        let d1 = self.d[1] as f64 - o.d[1] as f64;
        let d2 = self.d[2] as f64 - o.d[2] as f64;
        let d3 = self.d[3] as f64 - o.d[3] as f64;
        d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
    }

    #[inline]
    pub fn dist_sq3_f64(self, o: Self) -> f64 {
        let d0 = self.d[0] as f64 - o.d[0] as f64;
        let d1 = self.d[1] as f64 - o.d[1] as f64;
        let d2 = self.d[2] as f64 - o.d[2] as f64;
        d0 * d0 + d1 * d1 + d2 * d2
    }
}

impl Color4<f32> {
    #[inline]
    pub fn to_u8(self) -> Color4<u8> {
        let conv = |v: f32| -> u8 {
            let iv = (v * 255.0_f32 + 0.5_f32) as i32;
            iv.clamp(0, 255) as u8
        };
        Color4::new(
            conv(self.d[0]),
            conv(self.d[1]),
            conv(self.d[2]),
            conv(self.d[3]),
        )
    }

    /// Exact float32 channel-wise squared distance (`d0*d0 + d1*d1 + d2*d2 + d3*d3`).
    #[inline]
    pub fn dist_sq_f32(self, o: Self) -> f32 {
        let d0 = self.d[0] - o.d[0];
        let d1 = self.d[1] - o.d[1];
        let d2 = self.d[2] - o.d[2];
        let d3 = self.d[3] - o.d[3];
        d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
    }

    #[inline]
    pub fn dist_sq_f64(self, o: Self) -> f64 {
        let d0 = self.d[0] as f64 - o.d[0] as f64;
        let d1 = self.d[1] as f64 - o.d[1] as f64;
        let d2 = self.d[2] as f64 - o.d[2] as f64;
        let d3 = self.d[3] as f64 - o.d[3] as f64;
        d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
    }

    #[inline]
    pub fn to_vm(self) -> VmColor {
        VmColor::new(self.d[3], self.d[2], self.d[1], self.d[0])
    }
}

/// ARGB float color matching `vm::VmColor` (`[A, R, G, B]`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VmColor {
    pub d: [f32; 4],
}

impl VmColor {
    #[inline]
    pub const fn new(a: f32, r: f32, g: f32, b: f32) -> Self {
        Self { d: [a, r, g, b] }
    }

    #[inline]
    pub fn to_color4_f32(self) -> Color4<f32> {
        Color4::new(self.d[3], self.d[2], self.d[1], self.d[0])
    }

    #[inline]
    pub fn to_color4_u8(self) -> Color4<u8> {
        let conv = |v: f32| -> u8 { ((v * 255.0_f32 + 0.5_f32) as i32).clamp(0, 255) as u8 };
        Color4::new(
            conv(self.d[3]),
            conv(self.d[2]),
            conv(self.d[1]),
            conv(self.d[0]),
        )
    }
}

/// Column-major 2D array matching `sla::Array2<T>` (`index = x + y * width`).
#[derive(Debug, Clone, Default)]
pub struct Array2<T> {
    buf: Vec<T>,
    dim0: usize,
    dim1: usize,
}

impl<T: Clone + Default> Array2<T> {
    pub fn new(dim0: usize, dim1: usize) -> Self {
        Self {
            buf: vec![T::default(); dim0 * dim1],
            dim0,
            dim1,
        }
    }

    pub fn from_val(dim0: usize, dim1: usize, val: T) -> Self {
        Self {
            buf: vec![val; dim0 * dim1],
            dim0,
            dim1,
        }
    }

    pub fn reset(&mut self, dim0: usize, dim1: usize) {
        self.dim0 = dim0;
        self.dim1 = dim1;
        self.buf.clear();
        self.buf.resize(dim0 * dim1, T::default());
    }

    pub fn fill(&mut self, val: T) {
        self.buf.fill(val);
    }

    #[inline]
    pub fn dim0(&self) -> usize {
        self.dim0
    }
    #[inline]
    pub fn dim1(&self) -> usize {
        self.dim1
    }
    #[inline]
    pub fn width(&self) -> usize {
        self.dim0
    }
    #[inline]
    pub fn height(&self) -> usize {
        self.dim1
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn index_of(&self, x: usize, y: usize) -> usize {
        x + y * self.dim0
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> &T {
        &self.buf[x + y * self.dim0]
    }

    #[inline]
    pub fn get_mut(&mut self, x: usize, y: usize) -> &mut T {
        &mut self.buf[x + y * self.dim0]
    }

    #[inline]
    pub fn data(&self) -> &[T] {
        &self.buf
    }

    #[inline]
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.buf
    }
}

/// Deterministic PRNG matching `myPrngVm()`: `s = (s * 2003) % 9973; s / 9973.0`.
#[derive(Debug, Clone)]
pub struct VmPrng {
    state: i32,
}

impl Default for VmPrng {
    fn default() -> Self {
        Self::new(1)
    }
}

impl VmPrng {
    pub const fn new(seed: i32) -> Self {
        Self { state: seed }
    }

    pub fn reset(&mut self, seed: i32) {
        self.state = seed;
    }

    pub fn state(&self) -> i32 {
        self.state
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.state = (self.state.wrapping_mul(2003)) % 9973;
        self.state as f64 / 9973.0
    }
}

thread_local! {
    static GLOBAL_PRNG: Cell<i32> = const { Cell::new(1) };
}

pub fn reset_my_prng_vm(seed: i32) {
    GLOBAL_PRNG.with(|s| s.set(seed));
}

pub fn my_prng_vm() -> f64 {
    GLOBAL_PRNG.with(|s| {
        let next = (s.get().wrapping_mul(2003)) % 9973;
        s.set(next);
        next as f64 / 9973.0
    })
}

pub fn my_prng_vm_state() -> i32 {
    GLOBAL_PRNG.with(|s| s.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prng_matches_reference_sequence() {
        reset_my_prng_vm(1);
        let v1 = my_prng_vm();
        assert_eq!(my_prng_vm_state(), 2003);
        assert!((v1 - 2003.0 / 9973.0).abs() == 0.0);
        let _v2 = my_prng_vm();
        assert_eq!(my_prng_vm_state(), (2003 * 2003) % 9973);
    }

    #[test]
    fn color_roundtrip_bgra_vm() {
        let c = Color4::new(10u8, 20u8, 30u8, 255u8);
        let f = c.to_f32();
        let vm = f.to_vm();
        assert_eq!(vm.to_color4_u8(), c);
    }
}
