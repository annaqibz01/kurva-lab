# kurva-lab

Fast-iteration Rust R&D workspace for **kurva**, focused on algorithm research, architecture exploration, and measurable visual/topology/performance improvements anchored to the frozen `v1.1` scoring baseline.

## Workspace Structure

```text
kurva-lab/
├── .agents/
│   ├── environment.json    # Reproducible VM bootstrap config
│   ├── rules/              # International engineering standards (R&D profile)
│   └── skills/kurva-lab/   # Repo-specific agent workflow
├── crates/
│   ├── kurva-lab-core/     # Shared primitives, SIMD, Oklab, and domain types
│   ├── kurva-lab-color/    # Edge weights, histograms, palette finder, classifiers
│   ├── kurva-lab-segment/  # Pixel and sub-pixel segmentation
│   ├── kurva-lab-geom/     # Boundary tracer, smoothers, graph builder, bezier splat
│   ├── kurva-lab-export/   # SVG, EPS, AI, PDF, and DXF exporters
│   ├── kurva-lab-engine/   # End-to-end pipeline orchestration
│   ├── kurva-lab-parity/   # Scoring, topology, and visual fidelity harness
│   └── kurva-lab-cli/      # Experiment runner binary (`kurva-lab`)
├── Cargo.toml              # Workspace manifest with fast-iteration profiles
└── Cargo.lock
```

## Quick Commands

```bash
cargo check --workspace                                                  # Fastest compile check
cargo test --workspace                                                   # Run all unit tests
cargo clippy --workspace --all-targets -- -D warnings                    # Lint workspace
cargo build --release -p kurva-lab-cli                                   # Build release CLI
./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2
./target/release/kurva-lab profile --engine v2
```

## Standards

All engineering rules live in [`.agents/rules/`](.agents/rules/):
- **Governance & Language** — English for all code, comments, docs, and commits
- **ISO/IEC 25010 & SIG Maintainability** — crate isolation, DAG dependencies, cohesive small units
- **Security (OWASP / CWE / ISO 27001)** — safe Rust default, explicit `// SAFETY:` invariants, clean repo hygiene
- **Rust Quality & Safety** — `rustfmt`, `clippy`, numeric safety and topology validation
- **Git Workflow** — Conventional Commits and atomic changes
- **Versioning** — lightweight SemVer milestones (`0.x.y`, `publish = false`)
- **Experiments & Quality Gates** — Implement -> Verify -> Score -> Inspect
