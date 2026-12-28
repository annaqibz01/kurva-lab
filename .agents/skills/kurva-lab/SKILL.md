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

1. `cargo check --workspace` for fast feedback.
2. `cargo test -p <crate>` (or `cargo test --workspace`) to verify behavior and byte-for-byte parity.
3. Refactor for SIG/ISO maintainability only after parity passes.
4. Keep dev profiles fast (`debug = 1`, `incremental = true`, `opt-level = 2` for dependencies).
