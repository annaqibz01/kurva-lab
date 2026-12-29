//! Exact DXF R2000 (AC1015) writer matching `dxflib_writer.cpp` and `DxfWriter` in `exporters.cpp`.

mod entities;
mod objects;
mod tables;

use std::fmt::Write as _;

use kurva_lab_core::{Color4, ExporterSettings, Palette, VectorImage};

use crate::group_regions_by_color;
use entities::{EmitCfg, emit_dxf_refs};

pub(super) fn hex_rgba(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0], c.d[3])
}

pub(super) struct DxfWriter {
    out: String,
    handle: i32,
}

impl DxfWriter {
    fn new() -> Self {
        Self {
            out: String::new(),
            handle: 0x30,
        }
    }

    pub(super) fn next_handle(&mut self) -> i32 {
        let h = self.handle;
        self.handle += 1;
        h
    }

    fn gc(&mut self, code: i32) {
        if code <= 9 {
            let _ = writeln!(self.out, "  {code}");
        } else if code <= 99 {
            let _ = writeln!(self.out, " {code}");
        } else {
            let _ = writeln!(self.out, "{code}");
        }
    }

    pub(super) fn str_val(&mut self, code: i32, val: &str) {
        self.gc(code);
        self.out.push_str(val);
        self.out.push('\n');
    }

    pub(super) fn int_val(&mut self, code: i32, val: i32) {
        self.gc(code);
        let _ = writeln!(self.out, "{val}");
    }

    pub(super) fn hex_val(&mut self, code: i32, val: i32) {
        self.gc(code);
        let _ = writeln!(self.out, "{val:X}");
    }

    pub(super) fn real_val(&mut self, code: i32, val: f64) {
        let mut s = format!("{val:.16}");
        if let Some(dot) = s.find('.') {
            while s.len() > dot + 2 && s.ends_with('0') {
                s.pop();
            }
        }
        self.gc(code);
        self.out.push_str(&s);
        self.out.push('\n');
    }

    pub(super) fn section(&mut self, name: &str) {
        self.str_val(0, "SECTION");
        self.str_val(2, name);
    }

    pub(super) fn section_end(&mut self) {
        self.str_val(0, "ENDSEC");
    }

    pub(super) fn table(&mut self, name: &str, handle: i32, num_entries: i32) {
        self.str_val(0, "TABLE");
        self.str_val(2, name);
        self.hex_val(5, handle);
        self.str_val(100, "AcDbSymbolTable");
        self.int_val(70, num_entries);
    }

    pub(super) fn table_end(&mut self) {
        self.str_val(0, "ENDTAB");
    }

    fn write_header(&mut self) {
        self.str_val(999, "dxflib 2.2.0.0");
        self.section("HEADER");
        self.str_val(9, "$ACADVER");
        self.str_val(1, "AC1015");
        self.str_val(9, "$HANDSEED");
        self.str_val(5, "FFFF");
        self.str_val(9, "$INSUNITS");
        self.int_val(70, 4);
        self.str_val(9, "$DIMEXE");
        self.real_val(40, 1.25);
        self.str_val(9, "$TEXTSTYLE");
        self.str_val(7, "Standard");
        self.str_val(9, "$LIMMIN");
        self.real_val(10, 0.0);
        self.real_val(20, 0.0);
        self.section_end();
    }

    fn write_blocks(&mut self) {
        self.section("BLOCKS");
        for &(name, hb, he) in &[
            ("*Model_Space", 0x20, 0x21),
            ("*Paper_Space", 0x1C, 0x1D),
            ("*Paper_Space0", 0x24, 0x25),
        ] {
            self.str_val(0, "BLOCK");
            self.hex_val(5, hb);
            self.str_val(100, "AcDbEntity");
            if name == "*Paper_Space" {
                self.int_val(67, 1);
            }
            self.str_val(8, "0");
            self.str_val(100, "AcDbBlockBegin");
            self.str_val(2, name);
            self.int_val(70, 0);
            self.real_val(10, 0.0);
            self.real_val(20, 0.0);
            self.real_val(30, 0.0);
            self.str_val(3, name);
            self.str_val(1, "");

            self.str_val(0, "ENDBLK");
            self.hex_val(5, he);
            self.str_val(100, "AcDbEntity");
            if name == "*Paper_Space" {
                self.int_val(67, 1);
            }
            self.str_val(8, "0");
            self.str_val(100, "AcDbBlockEnd");
        }
        self.section_end();
    }

    pub(super) fn write_line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, layer: &str) {
        self.str_val(0, "LINE");
        let h = self.next_handle();
        self.hex_val(5, h);
        self.str_val(100, "AcDbEntity");
        self.str_val(100, "AcDbLine");
        self.str_val(8, layer);
        self.int_val(62, 256);
        self.int_val(370, -1);
        self.str_val(6, "BYLAYER");
        self.real_val(10, x1);
        self.real_val(20, y1);
        self.real_val(30, 0.0);
        self.real_val(11, x2);
        self.real_val(21, y2);
        self.real_val(31, 0.0);
    }

    pub(super) fn write_spline(&mut self, cp: &[(f64, f64); 4], layer: &str) {
        self.str_val(0, "SPLINE");
        let h = self.next_handle();
        self.hex_val(5, h);
        self.str_val(8, layer);
        self.int_val(62, 256);
        self.int_val(370, -1);
        self.str_val(6, "BYLAYER");
        self.str_val(100, "AcDbEntity");
        self.str_val(100, "AcDbSpline");
        self.int_val(70, 8);
        self.int_val(71, 3);
        self.int_val(72, 8);
        self.int_val(73, 4);
        self.int_val(74, 0);
        for _ in 0..4 {
            self.real_val(40, 0.0);
        }
        for _ in 0..4 {
            self.real_val(40, 1.0);
        }
        for &(x, y) in cp {
            self.real_val(10, x);
            self.real_val(20, y);
            self.real_val(30, 0.0);
        }
    }
}

/// Renders `vi` to an exact DXF R2000 byte string (LF endings).
pub fn export_dxf(
    vi: &VectorImage,
    palette: &Palette,
    pt_size: (usize, usize),
    settings: &ExporterSettings,
) -> String {
    let im = (vi.width, vi.height);
    let mut dw = DxfWriter::new();
    dw.write_header();
    dw.write_tables(palette, settings, vi.regions.len());
    dw.write_blocks();
    dw.section("ENTITIES");

    let use_compound = settings.cake_stack_mode == 1 || settings.cake_stack_mode == 2;
    let groups = group_regions_by_color(vi, settings, 50);

    for (color, region_ids) in groups {
        let layer = format!("color#{}", hex_rgba(color));
        let cfg = EmitCfg {
            im,
            pt: pt_size,
            dxf_mode: settings.dxf_mode,
            layer: &layer,
        };
        for rid in region_ids {
            let reg = &vi.regions[rid];
            emit_dxf_refs(&mut dw, vi, &reg.curve_refs, false, cfg);
            if use_compound {
                for &ch in &reg.children {
                    if let Some(child_reg) = vi.regions.get(ch) {
                        emit_dxf_refs(&mut dw, vi, &child_reg.curve_refs, true, cfg);
                    }
                }
            }
        }
    }

    dw.section_end();
    dw.write_objects();
    dw.str_val(0, "EOF");
    dw.out
}
