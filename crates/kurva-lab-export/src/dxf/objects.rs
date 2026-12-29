//! DXF R2000 OBJECTS section (dictionaries, mlinestyle, layouts, dictionary vars).

use super::DxfWriter;

impl DxfWriter {
    pub(super) fn write_objects(&mut self) {
        let h_var_dict = self.next_handle();
        let h_hide_text = self.next_handle();
        let h_dim_assoc = self.next_handle();

        self.section("OBJECTS");
        self.write_root_dictionary(h_var_dict);
        self.write_default_style_objects();
        self.write_layout_objects();
        self.write_var_dictionary(h_var_dict, h_dim_assoc, h_hide_text);
        self.section_end();
    }

    fn write_root_dictionary(&mut self, h_var_dict: i32) {
        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0xC);
        self.str_val(100, "AcDbDictionary");
        self.int_val(280, 0);
        self.int_val(281, 1);
        for &(name, h) in &[
            ("ACAD_GROUP", 0xD),
            ("ACAD_LAYOUT", 0x1A),
            ("ACAD_MLINESTYLE", 0x17),
            ("ACAD_PLOTSETTINGS", 0x19),
            ("ACAD_PLOTSTYLENAME", 0xE),
            ("AcDbVariableDictionary", h_var_dict),
        ] {
            self.str_val(3, name);
            self.hex_val(350, h);
        }
    }

    fn write_default_style_objects(&mut self) {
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
    }

    fn write_layout_objects(&mut self) {
        const PC3: &str =
            "C:\\Program Files\\AutoCAD 2002\\plotters\\DWF ePlot (optimized for plotting).pc3";
        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0x19);
        self.str_val(100, "AcDbDictionary");
        self.int_val(280, 0);
        self.int_val(281, 1);
        self.str_val(0, "DICTIONARY");
        self.hex_val(5, 0x1A);
        self.str_val(100, "AcDbDictionary");
        self.int_val(281, 1);
        for &(name, h) in &[("Layout1", 0x1E), ("Layout2", 0x26), ("Model", 0x22)] {
            self.str_val(3, name);
            self.hex_val(350, h);
        }

        // AutoCAD DXF `Layout1` unset plot-window extent sentinel per DXF spec.
        const DXF_LAYOUT_UNSET_EXTENT: f64 = 1e20;
        for &(h, name, f70, f74, f75, tab, w, ht, ext, owner) in &[
            (
                0x1E,
                "Layout1",
                688,
                5,
                16,
                1,
                420.0,
                297.0,
                DXF_LAYOUT_UNSET_EXTENT,
                0x1B,
            ),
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
            for (c, v) in [
                (14, ext),
                (24, ext),
                (34, ext),
                (15, neg_ext),
                (25, neg_ext),
                (35, neg_ext),
            ] {
                self.real_val(c, v);
            }
            for (c, v) in [
                (146, 0.0),
                (13, 0.0),
                (23, 0.0),
                (33, 0.0),
                (16, 1.0),
                (26, 0.0),
                (36, 0.0),
                (17, 0.0),
                (27, 1.0),
                (37, 0.0),
            ] {
                self.real_val(c, v);
            }
            self.int_val(76, 0);
            self.hex_val(330, owner);
        }
    }

    fn write_var_dictionary(&mut self, h_var_dict: i32, h_dim_assoc: i32, h_hide_text: i32) {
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
    }
}
