---
name: kurva-lab
description: Guidelines for fast-iteration Rust algorithm and architecture R&D in kurva-lab.
---
# kurva-lab Workflow

`kurva-lab` is a lightweight Rust R&D Cargo workspace for **kurva** (porting and experimenting with byte-for-byte parity from reference implementations).

## Rules Reference

Follow all rules in `.agents/rules/`:
- `00-governance-and-language.md`
- `10-iso-25010-and-sig-maintainability.md`
- `20-international-security-standards.md`
- `30-rust-quality-and-verification.md`
- `40-git-and-commit-workflow.md`
- `50-release-and-versioning.md`
- `60-algorithmic-experiments-and-parity-gates.md`

## Iteration Loop

1. `cargo check -q --workspace` for fast feedback.
2. `cargo clippy -q --workspace --all-targets -- -D warnings` to keep lints clean.
3. `cargo test -q --workspace` (or `-p <crate>`) to run unit tests.
4. Choose the right verification gate:
   - **Legacy / parity work**: `kurva-lab parity` (or `--strict-crlf`) must stay `13/13`.
   - **Modern / hybrid R&D (beyond `v1.1` byte-for-byte)**: run `kurva-lab score` against the frozen `v1.1` baseline.
5. Keep dev profiles fast (`debug = 1`, `incremental = true`, `opt-level = 2` for dependencies).

## Testing & Scoring Commands

Build release once for realistic timing:

```bash
cargo build --release -q -p kurva-lab-cli
```

- **Byte-for-byte parity (13 golden fixtures)**:
  ```bash
  ./target/release/kurva-lab parity
  ./target/release/kurva-lab parity --strict-crlf
  ```
- **Score a candidate engine against frozen `v1.1` (`100.0`)**:
  ```bash
  ./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv
  ```
  Include extra images (`.bgra`, `.png`, `.jpg`, `.bmp`):
  ```bash
  ./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --extra path/to/image.jpg
  ```
  *(Requires `rsvg-convert` from `librsvg2-bin` for raster-back PSNR/SSIM/Oklab ΔE metrics.)*
- **Auto-classify an image**:
  ```bash
  ./target/release/kurva-lab classify path/to/image.jpg
  ```
- **Vectorize a single image**:
  ```bash
  ./target/release/kurva-lab run path/to/image.jpg out.svg auto [--detail low|med|high] [--fixed <k>] [--aa] [--stroke]
  ```

## `v1.1` Scoring Rubric

- **Frozen reference**: tag `v1.1` (`47f60e0`) and [benchmarks/v1.1_baseline.tsv](../../../benchmarks/v1.1_baseline.tsv) must **not** be overwritten.
- **Weights (`v1.1` = `100.0`)**:
  - Visual fidelity (`40%`): PSNR (dB), 8x8 luminance SSIM, mean Oklab ΔE
  - Vector efficiency (`20%`): SVG byte size & Bezier curve count ratio
  - Topology & numeric safety (`20%`, **hard gate**): finiteness (`NaN`/`Inf`), node index bounds, non-degenerate loops (`>= 3` nodes)
  - Performance (`20%`): log-scaled speedup (`2x` faster = `120`, `2x` slower = `80`)
- **Verdicts**: `PASS(IMPROVED)` (`>= 101.0`), `PASS(EQUIV)` (`98.0..101.0`), `WARN(REGRESS)` (`< 98.0`), `FAIL(TOPO)` (exit code `1`).

## Post-`v1.1` Evolution Rules

- Experiment freely on a feature branch (e.g. `feat/v2-hybrid`) while changing **one pipeline stage at a time**.
- Promote an experiment to the main `kurva` repository only when topology passes (`0` errors) and overall score improves or stays equivalent with clear rationale.

