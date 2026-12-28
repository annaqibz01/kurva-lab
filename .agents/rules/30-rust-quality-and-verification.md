# Rust Quality, Determinism, and Verification Standards

## Toolchain & Formatting
- Follow standard Rust formatting (`cargo fmt --check`) and idioms (`cargo clippy --all-targets`).
- Use Rust **2024 edition** and workspace-level dependency/profile management in the root `Cargo.toml`.
- Keep dev profiles tuned for fast iteration (`debug = 1`, `incremental = true`, `opt-level = 2` for dependencies).

## Determinism & Numerical Parity
- Algorithms must be **deterministic**: given identical inputs and configuration, outputs must be identical across runs (no unseeded randomness, no reliance on `HashMap` iteration order in serialized output).
- When porting from a reference codebase, document any deliberate deviation (floating-point order, rounding, endianness, integer wrapping) explicitly in code comments and tests.

## Minimum Verification Loop
Before committing changes to a crate:
1. `cargo check --workspace` (fast type/borrow check)
2. `cargo test -p <changed-crate>` (or `cargo test --workspace` when interfaces change)
3. `cargo clippy --all-targets` when finalizing a module or PR

Do not introduce heavy production CI/audit gates unless explicitly requested.
