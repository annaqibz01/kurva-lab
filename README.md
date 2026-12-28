# kurva-lab

Fast-iteration Rust R&D workspace for **kurva**, focused on algorithm research, architecture exploration, and byte-for-byte porting from reference implementations (e.g., `vector-machine-re`).

## Workspace Structure

```text
kurva-lab/
├── .agents/
│   ├── environment.json    # Reproducible VM bootstrap config
│   ├── rules/              # International engineering standards (R&D profile)
│   └── skills/kurva-lab/   # Repo-specific agent workflow
├── crates/
│   ├── kurva-lab-core/     # Shared primitives and domain types
│   ├── kurva-lab-parity/   # Byte-for-byte golden baseline comparison harness
│   └── kurva-lab-cli/      # Experiment runner binary (`kurva-lab`)
├── Cargo.toml              # Workspace manifest with fast-iteration profiles
└── Cargo.lock
```

## Quick Commands

```bash
cargo check --workspace      # Fastest compile check
cargo test --workspace       # Run all unit and parity tests
cargo run -p kurva-lab-cli   # Run the experiment CLI
cargo clippy --all-targets   # Lint workspace
```

## Standards

All engineering rules live in [`.agents/rules/`](.agents/rules/):
- **Governance & Language** — English for all code, comments, docs, and commits
- **ISO/IEC 25010 & SIG Maintainability** — crate isolation, DAG dependencies, cohesive small units
- **Security (OWASP / CWE / ISO 27001)** — safe Rust default, explicit `// SAFETY:` invariants, clean repo hygiene
- **Rust Quality & Determinism** — `rustfmt`, `clippy`, deterministic traversal and numeric parity
- **Git Workflow** — Conventional Commits and atomic changes
- **Versioning** — lightweight SemVer milestones (`0.x.y`, `publish = false`)
- **Experiments & Parity Gates** — Match -> Verify -> Refactor -> Optimize
