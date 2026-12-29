//! Image file I/O and SVG rasterization helpers for `kurva-lab-cli`.

use std::fs;
use std::path::Path;

pub(crate) fn load_input_image(path: &Path) -> Option<(usize, usize, Vec<u8>, String)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_ascii_lowercase()))
        .unwrap_or_default();
    if ext == ".bgra" {
        let (w, h, bgra) = read_bgra_with_header(path)?;
        return Some((w, h, bgra, ext));
    }
    let rgba = image::open(path).ok()?.to_rgba8();
    let w = rgba.width() as usize;
    let h = rgba.height() as usize;
    let mut bgra = rgba.into_raw();
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2); // RGBA -> BGRA
    }
    Some((w, h, bgra, ext))
}

pub(crate) fn read_bgra_with_header(path: &Path) -> Option<(usize, usize, Vec<u8>)> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 8 {
        return None;
    }
    let w = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let h = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if w <= 0 || h <= 0 {
        return None;
    }
    let expected = (w as usize) * (h as usize) * 4;
    if bytes.len() < 8 + expected {
        return None;
    }
    Some((w as usize, h as usize, bytes[8..8 + expected].to_vec()))
}

pub(crate) fn rasterize_svg_bgra(svg: &str, w: usize, h: usize, tag: &str) -> Option<Vec<u8>> {
    let tmp_dir = std::env::temp_dir();
    let svg_path = tmp_dir.join(format!("kurva_score_{tag}.svg"));
    let png_path = tmp_dir.join(format!("kurva_score_{tag}.png"));
    fs::write(&svg_path, svg.as_bytes()).ok()?;
    let status = std::process::Command::new("rsvg-convert")
        .arg("-w")
        .arg(w.to_string())
        .arg("-h")
        .arg(h.to_string())
        .arg("-o")
        .arg(&png_path)
        .arg(&svg_path)
        .status()
        .ok()?;
    let _ = fs::remove_file(&svg_path);
    if !status.success() {
        let _ = fs::remove_file(&png_path);
        return None;
    }
    let rgba = image::open(&png_path).ok()?.to_rgba8();
    let _ = fs::remove_file(&png_path);
    if rgba.width() as usize != w || rgba.height() as usize != h {
        return None;
    }
    let mut bgra = rgba.into_raw();
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    Some(bgra)
}
