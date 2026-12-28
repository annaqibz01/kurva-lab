//! Embedded engine presets and key-value parameter parser matching `presets.cpp`.

use std::collections::BTreeMap;

pub const EP_PRESETS: [&str; 10] = [
    include_str!("../presets/EP_LOGO_LOW.txt"),
    include_str!("../presets/EP_LOGO_MED.txt"),
    include_str!("../presets/EP_LOGO_HIG.txt"),
    include_str!("../presets/EP_LOGO_LOW_AA.txt"),
    include_str!("../presets/EP_LOGO_MED_AA.txt"),
    include_str!("../presets/EP_LOGO_HIG_AA.txt"),
    include_str!("../presets/EP_PHOTO_LOW.txt"),
    include_str!("../presets/EP_PHOTO_MED.txt"),
    include_str!("../presets/EP_PHOTO_HIG.txt"),
    include_str!("../presets/EP_CLASSIFY.txt"),
];

/// Parsed key-value map from an `EP_*.txt` preset file.
#[derive(Debug, Clone, Default)]
pub struct PresetParams {
    entries: BTreeMap<String, String>,
}

impl PresetParams {
    /// Parses `key ... value` lines, ignoring blank lines and `#` comments.
    pub fn parse(text: &str) -> Self {
        let mut entries = BTreeMap::new();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((key, val)) = line.split_once(char::is_whitespace) {
                let cleaned_val = val.trim_start_matches(['.', ' ', '\t']).trim();
                entries.insert(key.trim().to_string(), cleaned_val.to_string());
            }
        }
        Self { entries }
    }

    pub fn from_code(code: usize) -> Self {
        Self::parse(EP_PRESETS[code.min(9)])
    }

    pub fn get_raw(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(|s| s.as_str())
    }

    pub fn get_i32(&self, key: &str, default: i32) -> i32 {
        self.get_raw(key)
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(default)
    }

    pub fn get_f64(&self, key: &str, default: f64) -> f64 {
        self.get_raw(key)
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(default)
    }

    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        self.get_raw(key)
            .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
            .unwrap_or(default)
    }

    pub fn get_f64_array3(&self, key: &str, default: [f64; 3]) -> [f64; 3] {
        let Some(raw) = self.get_raw(key) else {
            return default;
        };
        let vals: Vec<f64> = raw
            .split_whitespace()
            .filter_map(|t| t.parse::<f64>().ok())
            .collect();
        if vals.len() >= 3 {
            [vals[0], vals[1], vals[2]]
        } else {
            default
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_ten_presets() {
        for i in 0..10 {
            let p = PresetParams::from_code(i);
            assert!(!p.is_empty(), "preset {i} should not be empty");
        }
    }
}
