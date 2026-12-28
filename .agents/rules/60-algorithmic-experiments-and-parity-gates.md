# Algorithmic Experiments and Quality Gates

## 1. Scoring & Topology Contract
Byte-for-byte parity against legacy `v1.1` has been retired so `VectorGraph v2` and future architectures can evolve freely. Instead, every change is validated against:
- **Topology & numeric safety (hard gate)**: `kurva-lab score` must report `100.0` topology (`0` errors: no `NaN`/`Inf`, valid node refs, non-degenerate loops).
- **Visual fidelity & efficiency**: PSNR (dB), 8x8 luminance SSIM, mean Oklab ΔE, SVG byte size, and curve count compared against the frozen scoring reference `benchmarks/v1.1_baseline.tsv` (`100.0`).
- **Performance**: log-scaled runtime speedup relative to the baseline.

> `benchmarks/v1.1_baseline.tsv` is kept solely as a **scoring anchor** (`100.0`), not a byte-for-byte output target. Do not overwrite it during experiments.

## 2. Experiment Structure
- Every experiment should be reproducible with a single command (`cargo test --workspace` or `./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2`).
- Keep fixtures small, deterministic, and clearly named.
- Follow the iteration loop:
  1. **Implement** (one focused pipeline stage or feature at a time on a feature branch)
  2. **Verify** (`cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace`)
  3. **Score** (`kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2`)
  4. **Inspect** (render SVGs with `rsvg-convert` when changing visual output)

## 3. Promotion to `kurva`
- Only promote algorithms/architectures to `annaqibz01/kurva` after topology passes (`100.0`, `0` errors), tests/clippy are green, and overall score improves or stays equivalent with clear rationale.
