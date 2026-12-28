# International Security Standards (R&D Profile)

Aligned with **OWASP**, **CWE**, and **ISO/IEC 27001** principles, adapted lightly for an offline-first Rust research repository.

## Memory & Language Safety (Rust / CWE-119, CWE-190, CWE-476)
- Prefer safe Rust by default. Avoid `unsafe` unless required for verified SIMD, FFI, or low-level parity.
- Every `unsafe` block **must** include a `// SAFETY:` comment stating the exact invariants upheld.
- Watch for integer overflow, truncation, division by zero, and NaN/Inf propagation during numeric porting (especially when matching C/C++/JS/Python semantics).
- Do not silently swallow errors in public APIs; use `thiserror` for library crates and `anyhow` for CLI/experiment binaries when added.

## Secrets & Repository Hygiene (ISO/IEC 27001 / OWASP)
- Never commit API keys, tokens, credentials, or `.env` files.
- Keep external reference repositories and temporary fixtures out of Git (e.g., gitignored under `.refs/` or cloned outside the repo root).

## Supply Chain & Dependencies
- Keep external crate dependencies lean and purposeful; prefer well-maintained crates from crates.io.
- Commit `Cargo.lock` so experiments and parity checks stay reproducible.
- Avoid arbitrary unverified build scripts or remote downloads inside `build.rs`.
