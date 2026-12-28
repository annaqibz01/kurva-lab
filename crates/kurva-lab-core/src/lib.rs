//! Core primitives and shared types for `kurva-lab` algorithm experiments.

/// Returns a static readiness identifier for workspace smoke checks.
pub fn status() -> &'static str {
    "kurva-lab-core ready"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_smoke_test() {
        assert_eq!(status(), "kurva-lab-core ready");
    }
}
