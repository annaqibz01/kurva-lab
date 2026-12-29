//! Perceptual Oklab color space conversions and distance utilities.
//!
//! Layout for 4-channel vectors is `[L, a, b, alpha]` (`[f32; 4]`) so existing
//! AVX2-accelerated `simd::nearest_center_f32` primitives work without modification.

use std::sync::LazyLock;

use crate::math::{Color4, INV_255_F32};

static SRGB_TO_LINEAR_U8: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0_f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let c = i as f64 / 255.0;
        *slot = srgb_to_linear_f64(c) as f32;
    }
    lut
});

/// IEC 61966-2-1 sRGB to linear-light transfer (`f64`).
#[inline]
pub fn srgb_to_linear_f64(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 sRGB to linear-light transfer (`f32`).
#[inline]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    if c <= 0.04045_f32 {
        c / 12.92_f32
    } else {
        ((c + 0.055_f32) / 1.055_f32).powf(2.4_f32)
    }
}

/// IEC 61966-2-1 linear-light to sRGB transfer (`f32`, clamped to `[0.0, 1.0]`).
#[inline]
pub fn linear_to_srgb_f32(c: f32) -> f32 {
    let x = c.clamp(0.0_f32, 1.0_f32);
    if x <= 0.003_130_8_f32 {
        x * 12.92_f32
    } else {
        1.055_f32 * x.powf(1.0_f32 / 2.4_f32) - 0.055_f32
    }
}

/// Converts BGRA `[0..255]` to Oklab `(L, a, b)` in `f64`.
#[inline]
pub fn bgra_u8_to_oklab_f64(b: u8, g: u8, r: u8) -> (f64, f64, f64) {
    let rl = srgb_to_linear_f64(r as f64 / 255.0);
    let gl = srgb_to_linear_f64(g as f64 / 255.0);
    let bl = srgb_to_linear_f64(b as f64 / 255.0);

    let l = 0.412_221_470_8 * rl + 0.536_332_536_3 * gl + 0.051_445_992_9 * bl;
    let m = 0.211_903_498_2 * rl + 0.680_699_545_1 * gl + 0.107_396_956_6 * bl;
    let s = 0.088_302_461_9 * rl + 0.281_718_837_6 * gl + 0.629_978_700_5 * bl;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    (
        0.210_454_255_3 * l_ + 0.793_617_785_0 * m_ - 0.004_072_046_8 * s_,
        1.977_998_495_1 * l_ - 2.428_592_205_0 * m_ + 0.450_593_709_9 * s_,
        0.025_904_037_1 * l_ + 0.782_771_766_2 * m_ - 0.808_675_766_0 * s_,
    )
}

#[inline]
fn linear_rgb_to_oklaba_f32(rl: f32, gl: f32, bl: f32, alpha: f32) -> [f32; 4] {
    let l = 0.412_221_46_f32 * rl + 0.536_332_55_f32 * gl + 0.051_445_995_f32 * bl;
    let m = 0.211_903_5_f32 * rl + 0.680_699_5_f32 * gl + 0.107_396_96_f32 * bl;
    let s = 0.088_302_46_f32 * rl + 0.281_718_85_f32 * gl + 0.629_978_7_f32 * bl;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    [
        0.210_454_26_f32 * l_ + 0.793_617_8_f32 * m_ - 0.004_072_047_f32 * s_,
        1.977_998_5_f32 * l_ - 2.428_592_2_f32 * m_ + 0.450_593_7_f32 * s_,
        0.025_904_037_f32 * l_ + 0.782_771_77_f32 * m_ - 0.808_675_77_f32 * s_,
        alpha,
    ]
}

/// Converts BGRA `u8` pixel to `[L, a, b, alpha]` in `f32` using a 256-entry LUT.
#[inline]
pub fn bgra_u8_to_oklaba_f32(c: Color4<u8>) -> [f32; 4] {
    let lut = &*SRGB_TO_LINEAR_U8;
    let bl = lut[c.d[0] as usize];
    let gl = lut[c.d[1] as usize];
    let rl = lut[c.d[2] as usize];
    linear_rgb_to_oklaba_f32(rl, gl, bl, c.d[3] as f32 * INV_255_F32)
}

/// Converts BGRA `f32` pixel (`[0.0, 1.0]`) to `[L, a, b, alpha]` in `f32`.
#[inline]
pub fn bgra_f32_to_oklaba_f32(c: Color4<f32>) -> [f32; 4] {
    let bl = srgb_to_linear_f32(c.d[0].clamp(0.0, 1.0));
    let gl = srgb_to_linear_f32(c.d[1].clamp(0.0, 1.0));
    let rl = srgb_to_linear_f32(c.d[2].clamp(0.0, 1.0));
    linear_rgb_to_oklaba_f32(rl, gl, bl, c.d[3].clamp(0.0, 1.0))
}

/// Converts `[L, a, b, alpha]` in `f32` back to clamped sRGB BGRA `f32` (`[0.0, 1.0]`).
#[inline]
pub fn oklaba_f32_to_bgra_f32(lab: [f32; 4]) -> Color4<f32> {
    let l_ = lab[0] + 0.396_337_78_f32 * lab[1] + 0.215_803_76_f32 * lab[2];
    let m_ = lab[0] - 0.105_561_346_f32 * lab[1] - 0.063_854_17_f32 * lab[2];
    let s_ = lab[0] - 0.089_484_18_f32 * lab[1] - 1.291_485_5_f32 * lab[2];

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let rl = 4.076_741_7_f32 * l - 3.307_711_6_f32 * m + 0.230_969_94_f32 * s;
    let gl = -1.268_438_f32 * l + 2.609_757_4_f32 * m - 0.341_319_38_f32 * s;
    let bl = -0.004_196_086_3_f32 * l - 0.703_418_6_f32 * m + 1.707_614_7_f32 * s;

    Color4::new(
        linear_to_srgb_f32(bl),
        linear_to_srgb_f32(gl),
        linear_to_srgb_f32(rl),
        lab[3].clamp(0.0, 1.0),
    )
}

/// Squared perceptual distance in `[L, a, b, alpha]`.
#[inline]
pub fn oklaba_dist_sq_f32(a: [f32; 4], b: [f32; 4]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
}

/// Converts BGRA `u8` to linear-light `[r_lin, g_lin, b_lin, alpha]` in `f32`.
#[inline]
pub fn bgra_u8_to_linear_rgba_f32(c: Color4<u8>) -> [f32; 4] {
    let lut = &*SRGB_TO_LINEAR_U8;
    [
        lut[c.d[2] as usize],
        lut[c.d[1] as usize],
        lut[c.d[0] as usize],
        c.d[3] as f32 * INV_255_F32,
    ]
}

/// Converts linear-light `[r_lin, g_lin, b_lin, alpha]` to Oklab `[L, a, b, alpha]`.
#[inline]
pub fn linear_rgba_to_oklaba_f32(c: [f32; 4]) -> [f32; 4] {
    linear_rgb_to_oklaba_f32(c[0], c[1], c[2], c[3])
}

/// Converts linear-light `[r_lin, g_lin, b_lin, alpha]` to clamped sRGB BGRA `u8`.
#[inline]
pub fn linear_rgba_f32_to_bgra_u8(c: [f32; 4]) -> Color4<u8> {
    Color4::new(
        (linear_to_srgb_f32(c[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (linear_to_srgb_f32(c[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (linear_to_srgb_f32(c[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_primary_and_neutral_colors() {
        let samples = [
            Color4::new(0u8, 0, 0, 255),
            Color4::new(255, 255, 255, 255),
            Color4::new(0, 0, 255, 255),
            Color4::new(0, 255, 0, 255),
            Color4::new(255, 0, 0, 255),
            Color4::new(128, 128, 128, 255),
            Color4::new(64, 180, 220, 128),
            Color4::new(0, 0, 0, 0),
        ];
        for c in samples {
            let lab = bgra_u8_to_oklaba_f32(c);
            let back = oklaba_f32_to_bgra_f32(lab).to_u8();
            for ch in 0..4 {
                assert!(
                    (back.d[ch] as i32 - c.d[ch] as i32).abs() <= 1,
                    "roundtrip mismatch for {c:?}: got {back:?}"
                );
            }
        }
    }

    #[test]
    fn f32_and_f64_oklab_agree() {
        let c = Color4::new(42u8, 137, 211, 255);
        let (l64, a64, b64) = bgra_u8_to_oklab_f64(c.d[0], c.d[1], c.d[2]);
        let lab32 = bgra_u8_to_oklaba_f32(c);
        assert!((lab32[0] as f64 - l64).abs() < 1e-5);
        assert!((lab32[1] as f64 - a64).abs() < 1e-5);
        assert!((lab32[2] as f64 - b64).abs() < 1e-5);
    }

    #[test]
    fn perceptual_distance_separates_black_and_white() {
        let black = bgra_u8_to_oklaba_f32(Color4::new(0, 0, 0, 255));
        let white = bgra_u8_to_oklaba_f32(Color4::new(255, 255, 255, 255));
        let d2 = oklaba_dist_sq_f32(black, white);
        assert!((d2 - 1.0).abs() < 1e-4, "expected ~1.0, got {d2}");
    }

    #[test]
    fn linear_rgba_roundtrip_matches_bgra_u8() {
        let samples = [
            Color4::new(0u8, 0, 0, 255),
            Color4::new(255, 255, 255, 255),
            Color4::new(12, 128, 243, 200),
            Color4::new(255, 0, 127, 0),
        ];
        for c in samples {
            let lin = bgra_u8_to_linear_rgba_f32(c);
            let back = linear_rgba_f32_to_bgra_u8(lin);
            assert_eq!(back, c, "expected exact roundtrip for {c:?}, got {back:?}");
            let lab_via_lin = linear_rgba_to_oklaba_f32(lin);
            let lab_direct = bgra_u8_to_oklaba_f32(c);
            assert!(oklaba_dist_sq_f32(lab_via_lin, lab_direct) < 1e-12);
        }
    }
}
