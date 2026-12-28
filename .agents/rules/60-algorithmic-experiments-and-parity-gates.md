# Algorithmic Experiments and Byte-for-Byte Parity Gates

## 1. Byte-for-Byte Parity Contract
When porting algorithms from a reference implementation (e.g., `vector-machine-re`):
- Treat the reference output on identical inputs as the **golden baseline**.
- Compare serialized outputs **byte-for-byte** (or hash-for-hash with SHA-256) in automated tests.
- Lock down exact numeric semantics:
  - Integer widths, signedness, and wrapping/saturating behavior
  - Floating-point precision (`f32` vs `f64`), operation order, and formatting/rounding rules
  - Byte order (endianness), text encoding (UTF-8 / LF), and deterministic traversal order
- Any intentional deviation from the reference **must** be explicitly documented and gated behind a feature flag or config option — never silent.

## 2. Experiment Structure
- Every experiment should be reproducible with a single command (`cargo test -p <crate>` or `cargo run -p <cli> -- ...`).
- Keep fixtures small, deterministic, and clearly named (e.g., `fixtures/<suite>/input.*` and `expected.*`).
- Do not optimize away readability before parity passes:
  1. **Match** (exact byte-for-byte parity)
  2. **Verify** (golden fixture tests green)
  3. **Refactor** (align to SIG/ISO maintainability without breaking parity)
  4. **Optimize** (benchmark before and after; keep parity green)

## 3. Promotion to `kurva`
- Only promote algorithms/architectures to `annaqibz01/kurva` after parity tests, determinism checks, and SIG/ISO maintainability reviews are green.
