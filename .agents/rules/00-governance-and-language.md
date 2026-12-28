# Governance and Language Standards

## Scope & Mode
`kurva-lab` is a **fast-iteration Rust R&D laboratory** for `kurva`, designed primarily for algorithm research, architecture exploration, and byte-for-byte reference porting. Rules in this directory enforce **international engineering standards** adapted to stay lightweight for R&D.

## Language Policy (ISO/IEC/IEEE 26514 & Technical Precision)
- **English is mandatory** for all code identifiers, inline comments, doc comments (`///`, `//!`), test names, error messages, commit messages, PR descriptions, ADR notes, and technical docs inside the repository.
- Use concise, unambiguous technical English: state *why* (invariants, edge cases, numeric/memory assumptions) rather than restating *what* the code does.
- Avoid slang or mixed-language comments in source files.
- Match the user's preferred language in interactive chat responses.

## Lightweight R&D Governance
- Keep architecture decisions concise (short markdown note or doc header when a design choice affects crate boundaries or parity).
- Prioritize strictness at **crate boundaries, public interfaces, and parity gates** while allowing fast experimentation inside private modules.
- Never commit reference clones, large binary datasets, generated dumps, or secrets to Git.
