# Release and Versioning Standards (R&D Profile)

`kurva-lab` is an internal R&D lab and does **not** publish crates (`publish = false`). Versioning is kept lightweight and follows **Semantic Versioning (SemVer 2.0.0)** concepts for tracking milestones.

## Versioning Policy
- Use `0.x.y` workspace versioning while APIs and architectures are actively evolving:
  - **MINOR (`0.x.0`)**: major architecture shift or completed milestone port.
  - **PATCH (`0.x.y`)**: incremental improvements, parity fixes, or new experiment modules.
- Keep all workspace crates aligned via `version.workspace = true` in `Cargo.toml` unless a crate specifically needs independent tracking.

## Milestone Notes
- A heavy per-commit `CHANGELOG.md` is **not** required for routine R&D commits.
- Record significant milestones, verified parity checkpoints, and promotion decisions (ready to upstream into `annaqibz01/kurva`) in concise release/tag notes or `README.md`.
