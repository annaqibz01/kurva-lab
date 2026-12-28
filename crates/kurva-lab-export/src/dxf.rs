//! Exact DXF R2000 (AC1015) writer matching `dxflib_writer.cpp` and `DxfWriter` in `exporters.cpp`.

use std::fmt::Write as _;

use kurva_lab_core::{Color4, CurveReference, ExporterSettings, Palette, Vec2, VectorImage};

use crate::group_regions_by_color;

fn hex_rgba(c: Color4<u8>) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}", c.d[2], c.d[1], c.d[0], c.d[3])
}

fn inch_flip(p: Vec2<f64>, im: (usize, usize), pt: (usize, usize)) -> (f64, f64) {
    let iw72 = (im.0 as i32).wrapping_mul(72);
    let ih72 = (im.1 as i32).wrapping_mul(72);
    let x = pt.0 as f64 * p.x / iw72 as f64;
    let y = (im.1 as f64 - p.y) * pt.1 as f64 / ih72 as f64;
    (x, y)
}

struct DxfWriter {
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

    fn next_handle(&mut self) -> i32 {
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

    fn str_val(&mut self, code: i32, val: &str) {
        self.gc(code);
        self.out.push_str(val);
        self.out.push('\n');
    }

    fn int_val(&mut self, code: i32, val: i32) {
        self.gc(code);
        let _ = writeln!(self.out, "{val}");
    }

    fn hex_val(&mut self, code: i32, val: i32) {
        self.gc(code);
        let _ = writeln!(self.out, "{val:X}");
    }

    fn real_val(&mut self, code: i32, val: f64) {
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

    fn section(&mut self, name: &str) {
        self.str_val(0, "SECTION");
        self.str_val(2, name);
    }

    fn section_end(&mut self) {
        self.str_val(0, "ENDSEC");
    }

    fn table(&mut self, name: &str, handle: i32, num_entries: i32) {
        self.str_val(0, "TABLE");
        self.str_val(2, name);
        self.hex_val(5, handle);
        self.str_val(100, "AcDbSymbolTable");
        self.int_val(70, num_entries);
    }

    fn table_end(&mut self) {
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

    fn write_vport(&mut self) {
        self.table("VPORT", 8, 1);
        self.str_val(0, "VPORT");
        let h = self.next_handle();
        self.hex_val(5, h);
        self.str_val(100, "AcDbSymbolTableRecord");
        self.str_val(100, "AcDbViewportTableRecord");
        self.str_val(2, "*Active");
        self.int_val(70, 0);
        for (c, v) in [
            (10, 0.0),
            (20, 0.0),
            (11, 1.0),
            (21, 1.0),
            (12, 286.3055555555555),
            (22, 148.5),
            (13, 0.0),
            (23, 0.0),
            (14, 10.0),
            (24, 10.0),
            (15, 10.0),
            (25, 10.0),
            (16, 0.0),
            (26, 0.0),
            (36, 1.0),
            (17, 0.0),
            (27, 0.0),
            (37, 0.0),
            (40, 297.0),
            (41, 1.92798353909465),
            (42, 50.0),
            (43, 0.0),
            (44, 0.0),
            (50, 0.0),
            (51, 0.0),
        ] {
            self.real_val(c, v);
        }
        for (c, v) in [
            (71, 0),
            (72, 100),
            (73, 1),
            (74, 3),
            (75, 1),
            (76, 1),
            (77, 0),
            (78, 0),
            (281, 0),
            (65, 1),
        ] {
            self.int_val(c, v);
        }
        for (c, v) in [
            (110, 0.0),
            (120, 0.0),
            (130, 0.0),
            (111, 1.0),
            (121, 0.0),
            (131, 0.0),
            (112, 0.0),
            (122, 1.0),
            (132, 0.0),
        ] {
            self.real_val(c, v);
        }
        self.int_val(79, 0);
        self.real_val(146, 0.0);
        self.table_end();
    }

    fn write_linetypes(&mut self) {
        let types: &[(&str, i32, &str, f64, &[f64])] = &[
            ("BYBLOCK", 0x14, "", 0.0, &[]),
            ("BYLAYER", 0x15, "", 0.0, &[]),
            ("CONTINUOUS", 0x16, "Solid line", 0.0, &[]),
            (
                "ACAD_ISO02W100",
                0,
                "ISO Dashed __ __ __ __ __ __ __ __ __ __ _",
                15.0,
                &[12.0, -3.0],
            ),
            (
                "ACAD_ISO03W100",
                0,
                "ISO Dashed with Distance __    __    __    _",
                30.0,
                &[12.0, -18.0],
            ),
            (
                "ACAD_ISO04W100",
                0,
                "ISO Long Dashed Dotted ____ . ____ . __",
                30.0,
                &[24.0, -3.0, 0.0, -3.0],
            ),
            (
                "ACAD_ISO05W100",
                0,
                "ISO Long Dashed Double Dotted ____ .. __",
                33.0,
                &[24.0, -3.0, 0.0, -3.0, 0.0, -3.0],
            ),
            (
                "BORDER",
                0,
                "Border __ __ . __ __ . __ __ . __ __ . __ __ .",
                44.45,
                &[12.7, -6.35, 12.7, -6.35, 0.0, -6.35],
            ),
            (
                "BORDER2",
                0,
                "Border (.5x) __.__.__.__.__.__.__.__.__.__.__.",
                22.225,
                &[6.35, -3.175, 6.35, -3.175, 0.0, -3.175],
            ),
            (
                "BORDERX2",
                0,
                "Border (2x) ____  ____  .  ____  ____  .  ___",
                88.9,
                &[25.4, -12.7, 25.4, -12.7, 0.0, -12.7],
            ),
            (
                "CENTER",
                0,
                "Center ____ _ ____ _ ____ _ ____ _ ____ _ ____",
                50.8,
                &[31.75, -6.35, 6.35, -6.35],
            ),
            (
                "CENTER2",
                0,
                "Center (.5x) ___ _ ___ _ ___ _ ___ _ ___ _ ___",
                28.575,
                &[19.05, -3.175, 3.175, -3.175],
            ),
            (
                "CENTERX2",
                0,
                "Center (2x) ________  __  ________  __  _____",
                101.6,
                &[63.5, -12.7, 12.7, -12.7],
            ),
            (
                "DASHDOT",
                0,
                "Dash dot __ . __ . __ . __ . __ . __ . __ . __",
                25.4,
                &[12.7, -6.35, 0.0, -6.35],
            ),
            (
                "DASHDOT2",
                0,
                "Dash dot (.5x) _._._._._._._._._._._._._._._.",
                12.7,
                &[6.35, -3.175, 0.0, -3.175],
            ),
            (
                "DASHDOTX2",
                0,
                "Dash dot (2x) ____  .  ____  .  ____  .  ___",
                50.8,
                &[25.4, -12.7, 0.0, -12.7],
            ),
            (
                "DASHED",
                0,
                "Dashed __ __ __ __ __ __ __ __ __ __ __ __ __ _",
                19.05,
                &[12.7, -6.35],
            ),
            (
                "DASHED2",
                0,
                "Dashed (.5x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _",
                9.525,
                &[6.35, -3.175],
            ),
            (
                "DASHEDX2",
                0,
                "Dashed (2x) ____  ____  ____  ____  ____  ___",
                38.1,
                &[25.4, -12.7],
            ),
            (
                "DIVIDE",
                0,
                "Divide ____ . . ____ . . ____ . . ____ . . ____",
                31.75,
                &[12.7, -6.35, 0.0, -6.35, 0.0, -6.35],
            ),
            (
                "DIVIDE2",
                0,
                "Divide (.5x) __..__..__..__..__..__..__..__.._",
                15.875,
                &[6.35, -3.175, 0.0, -3.175, 0.0, -3.175],
            ),
            (
                "DIVIDEX2",
                0,
                "Divide (2x) ________  .  .  ________  .  .  _",
                63.5,
                &[25.4, -12.7, 0.0, -12.7, 0.0, -12.7],
            ),
            (
                "DOT",
                0,
                "Dot . . . . . . . . . . . . . . . . . . . . . .",
                6.35,
                &[0.0, -6.35],
            ),
            (
                "DOT2",
                0,
                "Dot (.5x) .....................................",
                3.175,
                &[0.0, -3.175],
            ),
            (
                "DOTX2",
                0,
                "Dot (2x) .  .  .  .  .  .  .  .  .  .  .  .  .",
                12.7,
                &[0.0, -12.7],
            ),
        ];
        self.table("LTYPE", 5, 25);
        for &(name, fixed, desc, total, pat) in types {
            self.str_val(0, "LTYPE");
            let h = if fixed != 0 {
                fixed
            } else {
                self.next_handle()
            };
            self.hex_val(5, h);
            self.str_val(100, "AcDbSymbolTableRecord");
            self.str_val(100, "AcDbLinetypeTableRecord");
            self.str_val(2, name);
            self.int_val(70, 0);
            self.str_val(3, desc);
            self.int_val(72, 65);
            self.int_val(73, pat.len() as i32);
            self.real_val(40, total);
            for &pv in pat {
                self.real_val(49, pv);
                self.int_val(74, 0);
            }
        }
        self.table_end();
    }

    fn write_layer(&mut self, name: &str, color: i32) {
        self.str_val(0, "LAYER");
        let h = if name == "0" {
            0x10
        } else {
            self.next_handle()
        };
        self.hex_val(5, h);
        self.str_val(100, "AcDbSymbolTableRecord");
        self.str_val(100, "AcDbLayerTableRecord");
        self.str_val(2, name);
        self.int_val(70, 0);
        self.int_val(62, color);
        self.str_val(6, "CONTINUOUS");
        self.int_val(370, 100);
        self.str_val(390, "F");
    }

    fn write_tables(&mut self, palette: &Palette, settings: &ExporterSettings, num_shapes: usize) {
        self.section("TABLES");
        self.write_vport();
        self.write_linetypes();

        let n_layers = if settings.cake_stack_mode == 2 {
            palette.len() + 1
        } else {
            num_shapes + 1
        };
        self.table("LAYER", 2, n_layers as i32);
        self.write_layer("0", 250);
        if settings.cake_stack_mode == 2 {
            for i in 0..palette.len() {
                let name = format!("color#{}", hex_rgba(palette.get_color_u8(i)));
                self.write_layer(&name, 7);
            }
        } else {
            let digits = if num_shapes > 0 {
                (num_shapes as f64).log10().floor() as usize + 1
            } else {
                1
            };
            for i in 0..num_shapes {
                let name = format!("shape{i:0digits$}");
                self.write_layer(&name, 7);
            }
        }
        self.table_end();

        // STYLE
        self.table("STYLE", 3, 1);
        self.str_val(0, "STYLE");
        self.hex_val(5, 0x11);
        self.str_val(100, "AcDbSymbolTableRecord");
        self.str_val(100, "AcDbTextStyleTableRecord");
        self.str_val(2, "Standard");
        self.int_val(70, 0);
        self.real_val(40, 0.0);
        self.real_val(41, 0.75);
        self.real_val(50, 0.0);
        self.int_val(71, 0);
        self.real_val(42, 2.5);
        self.str_val(3, "txt");
        self.str_val(4, "");
        self.table_end();

        self.table("VIEW", 6, 0);
        self.table_end();
        self.table("UCS", 7, 0);
        self.table_end();

        self.table("APPID", 9, 1);
        self.str_val(0, "APPID");
        self.hex_val(5, 0x12);
        self.str_val(100, "AcDbSymbolTableRecord");
        self.str_val(100, "AcDbRegAppTableRecord");
        self.str_val(2, "ACAD");
        self.int_val(70, 0);
        self.table_end();

        self.table("DIMSTYLE", 0xA, 1);
        self.str_val(100, "AcDbDimStyleTable");
        self.int_val(71, 0);
        self.str_val(0, "DIMSTYLE");
        self.hex_val(105, 0x27);
        self.str_val(100, "AcDbSymbolTableRecord");
        self.str_val(100, "AcDbDimStyleTableRecord");
        self.str_val(2, "Standard");
        self.real_val(41, 1.0);
        self.real_val(42, 1.0);
        self.real_val(43, 3.75);
        self.real_val(44, 1.0);
        self.int_val(70, 0);
        self.int_val(73, 0);
        self.int_val(74, 0);
        self.int_val(77, 1);
        self.int_val(78, 8);
        self.real_val(140, 1.0);
        self.real_val(141, 2.5);
        self.real_val(143, 0.03937007874016);
        self.real_val(147, 1.0);
        self.int_val(171, 3);
        self.int_val(172, 1);
        self.int_val(271, 2);
        self.int_val(272, 2);
        self.int_val(274, 3);
        self.int_val(278, 44);
        self.int_val(283, 0);
        self.int_val(284, 8);
        self.str_val(340, "11");
        self.table_end();

        self.table("BLOCK_RECORD", 1, 1);
        for &(name, h, layout) in &[
            ("*Model_Space", 0x1F, "22"),
            ("*Paper_Space", 0x1B, "1E"),
            ("*Paper_Space0", 0x23, "26"),
        ] {
            self.str_val(0, "BLOCK_RECORD");
            self.hex_val(5, h);
            self.str_val(100, "AcDbSymbolTableRecord");
            self.str_val(100, "AcDbBlockTableRecord");
            self.str_val(2, name);
            self.str_val(340, layout);
        }
        self.table_end();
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

    fn write_line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, layer: &str) {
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

    fn write_spline(&mut self, cp: &[(f64, f64); 4], layer: &str) {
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

    fn write_objects(&mut self) {
        const PC3: &str =
            "C:\\Program Files\\AutoCAD 2002\\plotters\\DWF ePlot (optimized for plotting).pc3";
        let h_var_dict = self.next_handle();
        let h_hide_text = self.next_handle();
        let h_dim_assoc = self.next_handle();

        self.section("OBJECTS");
        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0xC);
        self.str_val(100, "AcDbDictionary");
        self.int_val(280, 0);
        self.int_val(281, 1);
        self.str_val(3, "ACAD_GROUP");
        self.hex_val(350, 0xD);
        self.str_val(3, "ACAD_LAYOUT");
        self.hex_val(350, 0x1A);
        self.str_val(3, "ACAD_MLINESTYLE");
        self.hex_val(350, 0x17);
        self.str_val(3, "ACAD_PLOTSETTINGS");
        self.hex_val(350, 0x19);
        self.str_val(3, "ACAD_PLOTSTYLENAME");
        self.hex_val(350, 0xE);
        self.str_val(3, "AcDbVariableDictionary");
        self.hex_val(350, h_var_dict);

        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0xD);
        self.str_val(100, "AcDbDictionary");
        self.int_val(280, 0);
        self.int_val(281, 1);
        self.str_val(0, "ACDBDICTIONARYWDFLT");
        self.hex_val(5, 0xE);
        self.str_val(100, "AcDbDictionary");
        self.int_val(281, 1);
        self.str_val(3, "Normal");
        self.hex_val(350, 0xF);
        self.str_val(100, "AcDbDictionaryWithDefault");
        self.hex_val(340, 0xF);
        self.str_val(0, "ACDBPLACEHOLDER");
        self.hex_val(5, 0xF);

        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0x17);
        self.str_val(100, "AcDbDictionary");
        self.int_val(280, 0);
        self.int_val(281, 1);
        self.str_val(3, "Standard");
        self.hex_val(350, 0x18);
        self.str_val(0, "MLINESTYLE");
        self.hex_val(5, 0x18);
        self.str_val(100, "AcDbMlineStyle");
        self.str_val(2, "STANDARD");
        self.int_val(70, 0);
        self.str_val(3, "");
        self.int_val(62, 256);
        self.real_val(51, 90.0);
        self.real_val(52, 90.0);
        self.int_val(71, 2);
        self.real_val(49, 0.5);
        self.int_val(62, 256);
        self.str_val(6, "BYLAYER");
        self.real_val(49, -0.5);
        self.int_val(62, 256);
        self.str_val(6, "BYLAYER");

        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0x19);
        self.str_val(100, "AcDbDictionary");
        self.int_val(280, 0);
        self.int_val(281, 1);
        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0x1A);
        self.str_val(100, "AcDbDictionary");
        self.int_val(281, 1);
        self.str_val(3, "Layout1");
        self.hex_val(350, 0x1E);
        self.str_val(3, "Layout2");
        self.hex_val(350, 0x26);
        self.str_val(3, "Model");
        self.hex_val(350, 0x22);

        for &(h, name, f70, f74, f75, tab, w, ht, ext, owner) in &[
            (0x1E, "Layout1", 688, 5, 16, 1, 420.0, 297.0, 1e20, 0x1B),
            (0x22, "Model", 1712, 0, 0, 0, 12.0, 9.0, 0.0, 0x1F),
            (0x26, "Layout2", 688, 5, 16, 2, 12.0, 9.0, 0.0, 0x23),
        ] {
            let neg_ext = if ext == 0.0 { 0.0 } else { -ext };
            self.str_val(0, "LAYOUT");
            self.hex_val(5, h);
            self.str_val(100, "AcDbPlotSettings");
            self.str_val(1, "");
            self.str_val(2, PC3);
            self.str_val(4, "");
            self.str_val(6, "");
            for &c in &[40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 140, 141] {
                self.real_val(c, 0.0);
            }
            self.real_val(142, 1.0);
            self.real_val(143, 1.0);
            self.int_val(70, f70);
            self.int_val(72, 0);
            self.int_val(73, 0);
            self.int_val(74, f74);
            self.str_val(7, "");
            self.int_val(75, f75);
            self.real_val(147, 1.0);
            self.real_val(148, 0.0);
            self.real_val(149, 0.0);
            self.str_val(100, "AcDbLayout");
            self.str_val(1, name);
            self.int_val(70, 1);
            self.int_val(71, tab);
            self.real_val(10, 0.0);
            self.real_val(20, 0.0);
            self.real_val(11, w);
            self.real_val(21, ht);
            self.real_val(12, 0.0);
            self.real_val(22, 0.0);
            self.real_val(32, 0.0);
            self.real_val(14, ext);
            self.real_val(24, ext);
            self.real_val(34, ext);
            self.real_val(15, neg_ext);
            self.real_val(25, neg_ext);
            self.real_val(35, neg_ext);
            self.real_val(146, 0.0);
            self.real_val(13, 0.0);
            self.real_val(23, 0.0);
            self.real_val(33, 0.0);
            self.real_val(16, 1.0);
            self.real_val(26, 0.0);
            self.real_val(36, 0.0);
            self.real_val(17, 0.0);
            self.real_val(27, 1.0);
            self.real_val(37, 0.0);
            self.int_val(76, 0);
            self.hex_val(330, owner);
        }

        self.str_val(0, "DICTIONARY");
        self.hex_val(5, h_var_dict);
        self.str_val(100, "AcDbDictionary");
        self.int_val(281, 1);
        self.str_val(3, "DIMASSOC");
        self.hex_val(350, h_dim_assoc);
        self.str_val(3, "HIDETEXT");
        self.hex_val(350, h_hide_text);
        self.str_val(0, "DICTIONARYVAR");
        self.hex_val(5, h_hide_text);
        self.str_val(100, "DictionaryVariables");
        self.int_val(280, 0);
        self.int_val(1, 2);
        self.str_val(0, "DICTIONARYVAR");
        self.hex_val(5, h_dim_assoc);
        self.str_val(100, "DictionaryVariables");
        self.int_val(280, 0);
        self.int_val(1, 1);
        self.section_end();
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
        for rid in region_ids {
            let reg = &vi.regions[rid];
            emit_dxf_refs(
                &mut dw,
                vi,
                &reg.curve_refs,
                false,
                im,
                pt_size,
                settings.dxf_mode,
                &layer,
            );
            if use_compound {
                for &ch in &reg.children {
                    if let Some(child_reg) = vi.regions.get(ch) {
                        emit_dxf_refs(
                            &mut dw,
                            vi,
                            &child_reg.curve_refs,
                            true,
                            im,
                            pt_size,
                            settings.dxf_mode,
                            &layer,
                        );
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

#[allow(clippy::too_many_arguments)]
fn emit_dxf_refs(
    dw: &mut DxfWriter,
    vi: &VectorImage,
    refs: &[CurveReference],
    reverse: bool,
    im: (usize, usize),
    pt: (usize, usize),
    dxf_mode: i32,
    layer: &str,
) {
    let iter: Box<dyn Iterator<Item = &CurveReference>> = if reverse {
        Box::new(refs.iter().rev())
    } else {
        Box::new(refs.iter())
    };
    for cr in iter {
        if cr.curve_type == 0 {
            let mut p0 = vi.nodes[cr.start_node as usize].pos;
            let mut p1 = vi.nodes[cr.end_node as usize].pos;
            if reverse {
                std::mem::swap(&mut p0, &mut p1);
            }
            let (x0, y0) = inch_flip(p0, im, pt);
            let (x1, y1) = inch_flip(p1, im, pt);
            dw.write_line(x0, y0, x1, y1, layer);
        } else if let Some(bez) = vi.bezier_curves.get(cr.index as usize) {
            let rev = (cr.curve_type == 2) != reverse;
            let cp = if rev {
                [bez.cp[3], bez.cp[2], bez.cp[1], bez.cp[0]]
            } else {
                bez.cp
            };
            if dxf_mode == 1 || dxf_mode == 2 {
                emit_dxf_polyline(dw, &cp, reverse, im, pt, dxf_mode, layer);
            } else {
                let pts = [
                    inch_flip(cp[0], im, pt),
                    inch_flip(cp[1], im, pt),
                    inch_flip(cp[2], im, pt),
                    inch_flip(cp[3], im, pt),
                ];
                dw.write_spline(&pts, layer);
            }
        }
    }
}

fn emit_dxf_polyline(
    dw: &mut DxfWriter,
    cp: &[Vec2<f64>; 4],
    reverse: bool,
    im: (usize, usize),
    pt: (usize, usize),
    dxf_mode: i32,
    layer: &str,
) {
    let thresh = if dxf_mode == 1 { 0.002 } else { 0.0005 };
    let lp = if reverse {
        [cp[3], cp[2], cp[1], cp[0]]
    } else {
        *cp
    };
    let mut s = [Vec2::new(0.0, 0.0); 30];
    let mut keep = [true; 30];
    for (i, sp) in s.iter_mut().enumerate() {
        let t = i as f64 / 29.0;
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        let uuu = u2 * u;
        let ttt = t2 * t;
        let b1 = (t * 3.0) * u2;
        let b2 = (t2 * 3.0) * u;
        sp.x = ((uuu * lp[0].x + b1 * lp[1].x) + b2 * lp[2].x) + ttt * lp[3].x;
        sp.y = ((uuu * lp[0].y + b1 * lp[1].y) + b2 * lp[2].y) + ttt * lp[3].y;
    }
    let mut err = 0.0;
    for k in 2..=29 {
        let dx0 = s[k - 1].x - s[k - 2].x;
        let dy0 = s[k - 1].y - s[k - 2].y;
        let dx1 = s[k].x - s[k - 1].x;
        let dy1 = s[k].y - s[k - 1].y;
        let ddx = dx1 - dx0;
        let ddy = dy1 - dy0;
        err = err + ddy * ddy + ddx * ddx;
        if err >= thresh {
            keep[k - 1] = true;
            err = 0.0;
        } else {
            keep[k - 1] = false;
        }
    }
    let mut prev = cp[0];
    if !reverse {
        for i in 1..=29 {
            if keep[i] {
                let (x0, y0) = inch_flip(prev, im, pt);
                let (x1, y1) = inch_flip(s[i], im, pt);
                dw.write_line(x0, y0, x1, y1, layer);
                prev = s[i];
            }
        }
    } else {
        for i in (0..=28).rev() {
            if keep[i] {
                let (x0, y0) = inch_flip(prev, im, pt);
                let (x1, y1) = inch_flip(s[i], im, pt);
                dw.write_line(x0, y0, x1, y1, layer);
                prev = s[i];
            }
        }
    }
}
