---
name: kurva-lab
description: Guidelines for fast-iteration Rust algorithm and architecture R&D in kurva-lab.
---
# kurva-lab Workflow

`kurva-lab` is a lightweight Rust research lab for **kurva** (porting & experimenting from `vector-machine-re`).

## Principles

- Prioritize **fast iteration** over production ceremony.
- Keep abstractions minimal until an experiment proves its architecture.
- Use `cargo check` for quick syntax/type checks, `cargo test` for targeted unit tests, and `cargo run` for quick runs.
- `Cargo.toml` uses `debug = 1` and `incremental = true` in `[profile.dev]` to keep compile/link times fast.
