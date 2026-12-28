//! Byte-for-byte parity comparison and `v1.1`-anchored quality scoring utilities.

pub mod scorer;

pub use scorer::{
    FixtureMetrics, ScoreBreakdown, ScoreVerdict, TopologyReport, VisualMetrics, check_topology,
    compute_visual_metrics, score_against_baseline,
};

/// Result of comparing actual output bytes against an expected golden baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParityResult {
    ExactMatch {
        len: usize,
    },
    Mismatch {
        first_diff_offset: usize,
        expected_byte: Option<u8>,
        actual_byte: Option<u8>,
        expected_len: usize,
        actual_len: usize,
    },
}

/// Compares `actual` against `expected` byte-for-byte and reports the first mismatch offset.
pub fn compare_bytes(expected: &[u8], actual: &[u8]) -> ParityResult {
    if expected == actual {
        return ParityResult::ExactMatch { len: actual.len() };
    }

    let first_diff_offset = expected
        .iter()
        .zip(actual.iter())
        .position(|(e, a)| e != a)
        .unwrap_or_else(|| expected.len().min(actual.len()));

    ParityResult::Mismatch {
        first_diff_offset,
        expected_byte: expected.get(first_diff_offset).copied(),
        actual_byte: actual.get(first_diff_offset).copied(),
        expected_len: expected.len(),
        actual_len: actual.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_passes() {
        assert_eq!(
            compare_bytes(b"kurva", b"kurva"),
            ParityResult::ExactMatch { len: 5 }
        );
    }

    #[test]
    fn detects_first_byte_diff() {
        assert_eq!(
            compare_bytes(b"abc", b"axc"),
            ParityResult::Mismatch {
                first_diff_offset: 1,
                expected_byte: Some(b'b'),
                actual_byte: Some(b'x'),
                expected_len: 3,
                actual_len: 3,
            }
        );
    }

    #[test]
    fn detects_length_mismatch() {
        assert_eq!(
            compare_bytes(b"ab", b"abc"),
            ParityResult::Mismatch {
                first_diff_offset: 2,
                expected_byte: None,
                actual_byte: Some(b'c'),
                expected_len: 2,
                actual_len: 3,
            }
        );
    }
}
