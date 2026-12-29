//! DXF R2000 TABLES section (VPORT, LTYPE, LAYER, STYLE, VIEW, UCS, APPID, DIMSTYLE, BLOCK_RECORD).

use kurva_lab_core::{ExporterSettings, Palette};

use super::{DxfWriter, hex_rgba};

impl DxfWriter {
    pub(super) fn write_vport(&mut self) {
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

    pub(super) fn write_linetypes(&mut self) {
        const TYPES: &[(&str, i32, &str, f64, &[f64])] = &[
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
        for &(name, fixed, desc, total, pat) in TYPES {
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

    fn write_style_and_appids(&mut self) {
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
    }

    fn write_dimstyle_and_block_records(&mut self) {
        self.table("DIMSTYLE", 0xA, 1);
        self.str_val(100, "AcDbDimStyleTable");
        self.int_val(71, 0);
        self.str_val(0, "DIMSTYLE");
        self.hex_val(105, 0x27);
        self.str_val(100, "AcDbSymbolTableRecord");
        self.str_val(100, "AcDbDimStyleTableRecord");
        self.str_val(2, "Standard");
        for (c, v) in [(41, 1.0), (42, 1.0), (43, 3.75), (44, 1.0)] {
            self.real_val(c, v);
        }
        for (c, v) in [(70, 0), (73, 0), (74, 0), (77, 1), (78, 8)] {
            self.int_val(c, v);
        }
        for (c, v) in [(140, 1.0), (141, 2.5), (143, 0.03937007874016), (147, 1.0)] {
            self.real_val(c, v);
        }
        for (c, v) in [
            (171, 3),
            (172, 1),
            (271, 2),
            (272, 2),
            (274, 3),
            (278, 44),
            (283, 0),
            (284, 8),
        ] {
            self.int_val(c, v);
        }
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
    }

    pub(super) fn write_tables(
        &mut self,
        palette: &Palette,
        settings: &ExporterSettings,
        num_shapes: usize,
    ) {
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

        self.write_style_and_appids();
        self.write_dimstyle_and_block_records();
        self.section_end();
    }
}
