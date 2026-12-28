# ISO/IEC 25010 & SIG Maintainability Model (R&D Profile)

`kurva-lab` follows the **ISO/IEC 25010** maintainability characteristics and the **Software Improvement Group (SIG)** maintainability model, calibrated for fast R&D iteration.

## 1. Crate Isolation & Modularity
- Every distinct stage or domain lives in its own crate under `crates/<name>/`.
- Enforce a clean **directed acyclic dependency graph (DAG)** — no circular dependencies, no dumping unrelated logic into a catch-all crate.
- Expose minimal public APIs (`pub`); keep internal helpers private (`pub(crate)` or module-private).
- Core algorithm crates must stay pure and I/O-free where practical so they are trivially testable and reusable in `kurva`.

## 2. SIG Maintainability Guidelines
- **Unit Size**: Target `<= 40` lines of logic per function (soft limit `60` for cohesive math kernels/state machines that are clearer unsplit).
- **Unit Complexity**: Keep cyclomatic complexity low (prefer early returns, flat matching, and focused helpers over deep nesting).
- **Duplication**: Avoid copy-pasting core algorithms across crates; extract shared primitives into a common crate only once at least two crates need them.
- **Unit Interfacing**: Keep parameter lists small (prefer typed structs/configs when a function needs more than 4–5 parameters).
- **Cohesion**: One clear responsibility per module/file.

## 3. Pragmatic R&D Flexibility
- During early prototyping or direct byte-for-byte translation from a reference implementation, **exact semantic fidelity comes first**; structural cleanup/splitting follows once the parity test passes.
