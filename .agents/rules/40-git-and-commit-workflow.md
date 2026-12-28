# Git and Commit Workflow Standards

## Conventional Commits (v1.0.0)
All commit messages must be written in English using Conventional Commits:
- `feat(<scope>): ...` — new algorithm, port module, or capability
- `fix(<scope>): ...` — bug fix or parity mismatch fix
- `refactor(<scope>): ...` — structural cleanup without behavior change
- `perf(<scope>): ...` — benchmarked performance improvement
- `test(<scope>): ...` — parity fixtures, unit tests, or regression tests
- `docs(<scope>): ...` — documentation, ADRs, or `.agents/` rules
- `chore(<scope>): ...` — tooling, Cargo workspace, or CI updates

Use short, imperative subjects (`<= 72` chars). Scope should match the crate name when touching a single crate (e.g., `feat(kurva-lab-core): ...`).

## Branch & History Hygiene
- Keep `main` always compilable and passing baseline tests.
- Isolate large ports or risky architectural experiments on short-lived feature branches (`feat/...`, `exp/...`, `port/...`).
- Make atomic commits: separate structural refactors from behavioral/algorithmic changes so parity diffs stay easy to review.
- Never force-push `main` or commit unverified/broken states to `main`.
