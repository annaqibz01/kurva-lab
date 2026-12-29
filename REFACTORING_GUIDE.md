# Kurva-Lab Refactoring Guide

> **Purpose**: Self-contained, rule-compliant execution blueprint to bring `kurva-lab` (currently `19,402` LOC across `39` `.rs` files at `main` = `b01ac4c`) back into full compliance with [`.agents/rules/`](.agents/rules/) **without changing algorithm behavior**.
>
> **Language**: All code, comments, tests, docs, and commits **must** be in concise technical English (per `00-governance-and-language.md`).
>
> **Lifecycle**: This guide is temporary. **Delete it once refactoring is completely finished and verified** (see [Final Cleanup](#final-cleanup-mandatory)).

---

## 1. Baseline Snapshot (`main` = `b01ac4c`)

Record exact baseline output before starting Phase 0 and compare after **every** phase.

- **Build / Lint / Tests**:
  - `cargo check --workspace` — OK
  - `cargo clippy --workspace --all-targets -- -D warnings` — OK (0 warnings, **29 `#[allow(...)]` suppressions**)
  - `cargo test --workspace` — **55/55 passed**
  - `cargo fmt --all -- --check` — **FAILS (`46` diffs)**
- **Quality & Performance Anchor** (`./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2`):
  - **Overall**: **`107.10`** (`6/6 PASS(IMPROVED)`, `6/6 topology = 100.0`)
  - `logo_sharp`: `108.2` | `30.58 dB` | `1099 B` | `5.80 ms`
  - `transparent`: `103.5` | `27.67 dB` | `874 B` | `19.41 ms`
  - `transparent_flat`: `106.2` | `34.15 dB` | `1003 B` | `19.73 ms`
  - `tiny_edge`: `104.2` | `99.00 dB` | `451 B` | `1.11 ms`
  - `logo_aa`: `108.3` | `30.23 dB` | `2430 B` | `68.22 ms`
  - `photo_grad`: `112.1` | `26.87 dB` | `22020 B` | `68.62 ms`
- **Profile Anchor** (`./target/release/kurva-lab profile --engine v2`):
  - `synth_aa_1024`: `pseg=363.55ms`, `subpixel=260.94ms`, `smooth=300.72ms`, `bezier=3.58ms`, `splat=0.04ms`, `total=1011.73ms`

> **Hard Rule (`60-algorithmic-experiments-and-parity-gates.md`)**: Never overwrite `benchmarks/v1.1_baseline.tsv`. Structural refactors must preserve **identical** PSNR, SVG byte counts, and `topology = 100.0` across all 6 fixtures.

---

## 2. Rule Compliance Audit

### Passing Rules
- **Crate DAG (`10-iso-25010`)**: Clean acyclic graph (`core` -> `color`/`segment`/`export`/`parity`; `segment` -> `geom`; `color+segment+geom+export` -> `engine`; `core+color+engine+parity` -> `cli`). Zero circular dependencies.
- **`unsafe` Safety (`20-international-security-standards`)**: All `unsafe` blocks are isolated inside `crates/kurva-lab-core/src/simd.rs`, each backed by a `// SAFETY:` invariant comment and a portable scalar fallback.
- **Dependency Hygiene (`20-international-security-standards`)**: Only `rayon = "1.10"` external dep; `Cargo.lock` committed.
- **Zero Repo Secrets / Private Data**: Repository is clean of reference clones and private photos.

### Active Violations to Resolve

| Rule | Current Debt | Target |
|---|---|---|
| `30-rust-quality` — Formatting | **`46` files** fail `cargo fmt --all -- --check` | `0` diffs |
| `10-iso-25010` — Cohesion / File Size | **`9` files > `700` LOC**; worst: `bezier_splat.rs` (**`2,661` LOC**) | `<= 400` LOC per source module (tests in separate `tests.rs`) |
| `10-iso-25010` — Unit Size | **`86` functions > `60` LOC** (target `<= 40`, soft `60`) | Split non-generated logic functions to `<= 40–60` LOC |
| `10-iso-25010` — Unit Interfacing | **`27` `#[allow(clippy::too_many_arguments)]`** (`2` `should_implement_trait` in `math.rs` are valid) | `<= 5` params via typed context/view structs (`0` `too_many_arguments` allows on refactored modules) |
| `10-iso-25010` — Duplication & Dead Code | Duplicate `eval_cubic_pt` vs `CubicBezier2::eval`; duplicate `clamp_radial` vs `clamp_node_disp`; unused `_face_lin` arg in `bezier_splat.rs` | Reuse single source of truth |
| `30-rust-quality` — Determinism | `HashSet<usize>` / `HashSet<u64>` in `subpixel_segmenter.rs` (`boundary_pixels`, `tested`) | Document order-insensitivity or migrate in a dedicated commit (see Phase 5) |
| `00-governance` / `50-release` — Docs | `README.md` lists only `3/8` crates (`core`, `parity`, `cli`) | Document all `8` workspace crates & `profile --engine v2` |

---

## 3. Complete File Size Map (`19,402` LOC)

| Priority | File | LOC | Key Issues |
|---|---|---:|---|
| **P0** | `crates/kurva-lab-geom/src/bezier_splat.rs` | **2,661** | `8` `too_many_arguments`, `process_edge_pass` (339), `relax_junctions` (276), `run_lm_5x5_on_band` (170), `solve_global_region_colors` (164), dead `_face_lin`, dup `eval_cubic_pt` & `clamp_radial` |
| **P1** | `crates/kurva-lab-segment/src/subpixel_segmenter.rs` | **1,472** | `2` `too_many_arguments`, `flag_shadow_segments` (113), `HashSet` iteration determinism |
| **P1** | `crates/kurva-lab-geom/src/edge_smoother.rs` | **1,391** | `3` `too_many_arguments`, `find_gradient_graph` (170), `guarded_line_search` (142), `run_cg_phase_graph` (116), dup `clamp_node_disp` |
| **P1** | `crates/kurva-lab-geom/src/graph_builder.rs` | **1,248** | `build_vector_graph` (128), `5` `.unwrap()` calls |
| **P2** | `crates/kurva-lab-geom/src/contour_smoother.rs` | **1,054** | `3` `too_many_arguments`, `find_gradient` (120), `run_cg_phase` (110) *(legacy `v1.1`)* |
| **P2** | `crates/kurva-lab-segment/src/pixel_segmenter.rs` | **924** | `2` `too_many_arguments`, `run_rag_merge` (204), `init_pixel_segmentation_quadtree` (138) |
| **P2** | `crates/kurva-lab-export/src/dxf.rs` | **913** | `1` `too_many_arguments`, `write_linetypes` (184), `write_objects` (160), `write_tables` (109) |
| **P2** | `crates/kurva-lab-geom/src/exact_gm.rs` | **780** | `1` `too_many_arguments`, `find_pixel_gradient` (110) *(legacy AA)* |
| **P2** | `crates/kurva-lab-cli/src/main.rs` | **724** | `1` `too_many_arguments`, `run_score` (261), `run_single_image` (150) |
| **P3** | `crates/kurva-lab-color/src/classifier.rs` | **709** | `compute_image_features` (247); `classify_image_type_with_ext` (155, generated tree — leave flat & annotate) |
| **P3** | `crates/kurva-lab-color/src/palette_finder.rs` | **618** | `1` `too_many_arguments`, `run_kmeans_preconverted` (120) |
| **P3** | `crates/kurva-lab-core/src/simd.rs` | **582** | `4` `too_many_arguments`, `splat_accum_5x5_avx2` (139) |
| **P3** | `crates/kurva-lab-geom/src/boundary_tracer.rs` | **511** | `remove_redundant_nodes` (122) |
| **P3** | `crates/kurva-lab-engine/src/lib.rs` | **499** | `run_pipeline_with_preset_profiled` (164) |
| **OK** | Remaining 25 files (`<= 489` LOC) | — | Only `cargo fmt` + minor cleanups (`edge_fitter.rs`, `scorer.rs`, `bezier_fitter.rs`, `svg.rs`, etc.) |

---

## 4. Non-Negotiable Ground Rules

1. **Zero behavioral drift in `refactor` commits** (`40-git-and-commit-workflow.md`): Separate pure structural refactors from algorithmic changes (e.g., migrating `solve_global_region_colors` to Oklab or replacing `HashSet` with `BTreeSet` MUST be separate `fix`/`feat` branches/commits, never hidden inside `refactor(...)`).
2. **One atomic commit per phase** on a feature branch (e.g., `refactor/sig-compliance`), using Conventional Commits (`refactor(<crate>): ...`, `<= 72` chars, imperative English).
3. **Never change public API signatures unnecessarily** — keep `pub use` re-exports in each crate's `lib.rs` identical so downstream crates compile without churn.
4. **Never drop `// SAFETY:` comments** when refactoring `simd.rs`.
5. **Do not commit external reference datasets, generated dumps, or private test images**.
6. **Verify after every phase**:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
   And after **P0, P1, and final phase**, also run:
   ```bash
   cargo build --release -p kurva-lab-cli
   ./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2
   ./target/release/kurva-lab profile --engine v2
   ```
   Confirm **exact** match with baseline PSNR, SVG bytes, and `topology = 100.0` (wall-time noise ±5–10% is normal).

---

## 5. Phased Execution Plan

### Phase 0: Workspace Formatting Baseline
**Scope**: Mechanical `rustfmt` only (no logic edits).
1. Create branch: `git checkout -b refactor/sig-compliance main`
2. Run `cargo fmt --all`.
3. Verify `cargo fmt --all -- --check && cargo test --workspace`.
4. Commit: `style: format workspace with rustfmt`
   *(Isolating formatting first keeps every subsequent refactoring diff clean and reviewable.)*

---

### Phase 1 (P0): Decompose `bezier_splat.rs` (`2,661` LOC) + `kurva-lab-core` Shared Primitives
**Goal**: Eliminate the single largest monolith, remove all `8` `too_many_arguments` allows in `bezier_splat.rs` and all `4` in `simd.rs`, eliminate duplicate cubic/clamp helpers, and drop dead `_face_lin` plumbing.

#### 1A. `crates/kurva-lab-core/src/simd.rs`
- Introduce borrowed SoA view struct:
  ```rust
  /// Read-only Structure-of-Arrays view over narrow-band splat samples.
  #[derive(Clone, Copy)]
  pub struct SplatSoaView<'a> {
      pub sd: &'a [f32],
      pub w_ang: &'a [f32],
      pub t_tgt: &'a [f32],
      pub wt: &'a [f32],
      pub b1: &'a [f32],
      pub b2: &'a [f32],
      pub nx: &'a [f32],
      pub ny: &'a [f32],
  }
  ```
- Change `splat_accum_5x5`, `splat_accum_5x5_scalar`, `splat_accum_5x5_avx2` to accept `(view: SplatSoaView<'_>, inv_tau: f32, compute_grad: bool)` (3 args — removes all 4 `#[allow(clippy::too_many_arguments)]` in `simd.rs`!).
- Extract `accumulate_8_lanes_grad` / `accumulate_8_lanes_energy` helpers to keep `splat_accum_5x5_avx2` `<= 60` LOC.
- Keep `// SAFETY:` comments intact on every `unsafe` intrinsic call.

#### 1B. `crates/kurva-lab-core/src/linalg.rs`
- Reuse `CubicBezier2::eval` instead of duplicating `eval_cubic_pt`.
- Add compact cohesive methods on `CubicBezier2`:
  - `eval_d1(&self, t: f64) -> Vec2<f64>` (first derivative)
  - `eval_d2(&self, t: f64) -> Vec2<f64>` (second derivative)
  - `de_casteljau_split(&self, t: f64) -> (CubicBezier2, CubicBezier2, Vec2<f64>)`
  *(Or keep inside `bezier_splat/math.rs` if only `bezier_splat` uses them; `eval` MUST reuse `CubicBezier2::eval` either way.)*

#### 1C. `crates/kurva-lab-geom/src/bezier_splat/` (Directory Module)
Convert `crates/kurva-lab-geom/src/bezier_splat.rs` into:
```text
crates/kurva-lab-geom/src/bezier_splat/
├── mod.rs          (~160 LOC)  BezierSplatParams, refine_graph_bezier_splat_v2, compat wrapper
├── math.rs         (~200 LOC)  smoothstep_alpha, cubic/polyline helpers, solve_spd_5x5, solve_spd_2x2
├── band.rs         (~240 LOC)  BandSamples, ProjBuffers, SplatScratch, extract_band_samples, project_band_to_cubic, scan_polyline_window
├── solver.rs       (~220 LOC)  LmCtx<'a>, LmOutcome, eval_reg_and_add, compute_data_stats, run_lm_5x5_on_band, lm_try_step
├── edge_pass.rs    (~300 LOC)  EdgePassCtx<'a>, SplitProposal, process_edge_pass -> (handle_line_prim, handle_cubic_prim, evaluate_split_candidate), apply_split_proposals, run_edge_stage
├── seam_junc.rs    (~260 LOC)  JunctionCtx<'a>, relax_internal_seams_g1, incident_faces_safe, relax_junctions -> (build_incidence, propose_junction_step, commit_junction_moves)
├── color_solve.rs  (~190 LOC)  EdgeColorTerm, accumulate_edge_color_term, solve_global_region_colors -> (accum_interior_stats, run_damped_jacobi, apply_clamped_colors)
└── tests.rs        (~450 LOC)  Unit tests moved verbatim (#[cfg(test)] mod tests; in mod.rs)
```
Specific cleanups inside Phase 1C:
- Remove unused `_face_lin` / `face_lin` parameter and allocation from `refine_graph_bezier_splat_v2`, `run_edge_stage`, `process_edge_pass`, and `relax_junctions` (saves one full `Vec<[f32; 4]>` alloc per run with zero behavior change!).
- Define `EdgeContrast { cl_ok: [f32; 4], d_ok: [f32; 4], d_ok_sq: f32 }` and `BandInput<'a>` / `SplatCtx<'a>` so **zero** functions need `#[allow(clippy::too_many_arguments)]`.
- Make `clamp_radial` `pub(crate)` in `crates/kurva-lab-geom/src/bezier_splat/math.rs` (or move to a tiny `crates/kurva-lab-geom/src/geom_util.rs` shared with `edge_smoother.rs` in Phase 2!).
- Keep `kurva-lab-geom/src/lib.rs` re-exports **unchanged**: `pub use bezier_splat::{BezierSplatParams, refine_graph_bezier_splat, refine_graph_bezier_splat_v2};`.

Verify Phase 1 gates (exact score match: `107.10`, `logo_aa = 30.23 dB`, `photo_grad = 26.87 dB / 22020 B`, `topology = 100.0`).
Commit:
- `refactor(kurva-lab-core): introduce SplatSoaView and split AVX2 accum`
- `refactor(kurva-lab-geom): split bezier_splat into cohesive submodules`

---

### Phase 2 (P1): Split `edge_smoother.rs`, `graph_builder.rs`, and `subpixel_segmenter.rs`

#### 2A. Shared Geometry Helper (`crates/kurva-lab-geom/src/geom_util.rs`)
- Deduplicate `clamp_radial` (`bezier_splat`) and `clamp_node_disp` (`edge_smoother`) into one `pub(crate) fn clamp_radial(pos: Vec2<f64>, anchor: Vec2<f64>, max_disp: f64) -> Vec2<f64>`.

#### 2B. `crates/kurva-lab-geom/src/edge_smoother/` (`1,391` LOC)
```text
crates/kurva-lab-geom/src/edge_smoother/
├── mod.rs      (~140 LOC)  smooth_graph, smooth_graph_aa, smooth_graph_inner, sync_state_to_graph, area helpers
├── priors.rs   (~280 LOC)  quad/ang prior pot+grad, edge_prior_potential, find_potential_graph, find_gradient_graph
├── cg.rs       (~280 LOC)  CgState<'a>, run_cg_phase_graph, blind_seeing_line_search_graph, guarded_line_search (extract try_quad_step + backtrack_inversion)
├── taubin.rs   (~140 LOC)  TaubinParams, taubin_substep (dedup closed/open node update into update_chain_node!), taubin_smooth_graph
├── corners.rs  (~110 LOC)  puncture_corners_graph (split feature extraction helper)
└── tests.rs    (~220 LOC)
```
- Replace all `3` `#[allow(clippy::too_many_arguments)]` with `CgBuffers<'a>` / `CgPhaseCtx<'a>`.

#### 2C. `crates/kurva-lab-geom/src/graph_builder/` (`1,248` LOC)
```text
crates/kurva-lab-geom/src/graph_builder/
├── mod.rs          (~220 LOC)  build_vector_graph (split edge registration helper), canonicalize_chain
├── corners.rs      (~200 LOC)  find_split_nodes, split_graph_at_corners
├── nesting.rs      (~260 LOC)  BBox, polygon_abs_area, scanline_probe_at_y, interior_probe_point, point_in_polygon, compute_geometric_nesting
├── materialize.rs  (~140 LOC)  sync_positions_to_vector_image, sync_nodes_to_vector_image, materialize_to_vector_image
└── tests.rs        (~350 LOC)
```
- Replace avoidable `.unwrap()` calls with safe `if let` / `let ... else` / `.expect("invariant: ...")`.

#### 2D. `crates/kurva-lab-segment/src/subpixel_segmenter/` (`1,472` LOC)
```text
crates/kurva-lab-segment/src/subpixel_segmenter/
├── mod.rs      (~130 LOC)  SubPixelSegmenterParams, run_subpixel_segmentation, NEIGHBORS24
├── state.rs    (~260 LOC)  SubSeg, ExactSubPixelState, Union-Find redirect/flush, renumber, rebuild_subpixel_segments
├── costs.rs    (~220 LOC)  PixelQuery struct (eliminates too_many_arguments), compute_pixel_cost, compute_interior_cost, compute_boundary_cost, update_all_pixel_costs
├── merge.rs    (~200 LOC)  merge_segments, compute_merge_metric, merge_loop, execute_core, snap_colors_to_palette
├── beaches.rs  (~240 LOC)  split_and_merge_beaches, compute_diag_curvature, would_change_topology, perform_diagonal_extrusions
├── shadow.rs   (~200 LOC)  is_probably_shadowing_segment (documented decision tree), flag_shadow_segments, split_and_merge_flagged, flatten_to
└── tests.rs    (~60 LOC)
```
- Remove both `#[allow(clippy::too_many_arguments)]`.
- Add a brief comment on `HashSet<usize>` (`boundary_pixels`) noting float accumulation order — **do not** swap to `BTreeSet` inside this `refactor` commit unless benchmark confirms identical outputs (otherwise track as a separate `fix(kurva-lab-segment): ensure deterministic boundary cost summation` commit).

Verify Phase 2 gates (exact score match: `107.10`, `topology = 100.0`).
Commit:
- `refactor(kurva-lab-geom): split edge_smoother and graph_builder modules`
- `refactor(kurva-lab-segment): split subpixel_segmenter into submodules`

---

### Phase 3 (P2): Split `pixel_segmenter.rs`, `contour_smoother.rs`, `dxf.rs`, `exact_gm.rs`, and `cli/main.rs`

- **`crates/kurva-lab-segment/src/pixel_segmenter/`** (`924` LOC):
  - `mod.rs` (params, `preconvert_image_colors`), `init.rs` (quadtree & standard init), `rag.rs` (`RagEdge`, `run_rag_merge` split into `build_rag_adjacency`, `init_rag_heap`, `execute_rag_merges`, `merge_small_specks`), `legacy_ops.rs` (`relabel_connected_components`, diag extrusions).
  - Remove both `too_many_arguments` allows using `QuadtreeCtx<'a>`.
- **`crates/kurva-lab-geom/src/contour_smoother/`** (`1,054` LOC):
  - Same compact split as `edge_smoother/` (`priors.rs`, `cg.rs`, `aa_init.rs`), removing all `3` `too_many_arguments` allows via `CgCtx<'a>`.
- **`crates/kurva-lab-export/src/dxf/`** (`913` LOC):
  - `mod.rs`, `tables.rs`, `linetypes.rs` (replace repetitive imperative writes with static data tables where readable!), `entities.rs`, `objects.rs`. Remove `too_many_arguments`.
- **`crates/kurva-lab-geom/src/exact_gm.rs`** (`780` LOC):
  - Introduce `CrumbSpec` struct to remove `too_many_arguments`; split `find_pixel_gradient` into focused helpers (`accumulate_crumb_grad`, `apply_pixel_fallback`).
- **`crates/kurva-lab-cli/src/`** (`724` LOC):
  - `main.rs` (dispatch only, `<= 40` LOC), `io.rs` (`load_input_image`, `read_bgra_with_header`), `commands/run.rs` (split CLI parsing into `RunArgs`), `commands/score.rs` (`ScoreArgs` eliminates `too_many_arguments`, split `run_score` into parsing/measure/print), `commands/profile.rs`.

Verify Phase 3 gates (`cargo fmt --check`, `clippy -D warnings`, `test --workspace`, `score --engine v2`).
Commit atomically per crate (`refactor(kurva-lab-segment): ...`, `refactor(kurva-lab-geom): ...`, `refactor(kurva-lab-export): ...`, `refactor(kurva-lab-cli): ...`).

---

### Phase 4 (P3): Remaining Module Cleanups & Documentation Sync

- **`crates/kurva-lab-color/src/classifier.rs`** (`709` LOC):
  - Split `compute_image_features` into `color_features`, `edge_features`, and `segment_features`.
  - Keep `classify_image_type_with_ext` flat with a top doc comment explaining it is a pre-trained decision tree (exempt from `<= 40` LOC splitting).
- **`crates/kurva-lab-color/src/palette_finder.rs`** (`618` LOC):
  - Wrap `run_kmeans_preconverted` parameters in `KmeansConfig`.
- **`crates/kurva-lab-engine/src/lib.rs`** (`499` LOC):
  - Split `run_pipeline_with_preset_profiled` into focused private stage methods: `prepare_work_image`, `run_segmentation_stage`, `run_v1_geometry_stage`, `run_v2_geometry_stage`.
- **`crates/kurva-lab-geom/src/boundary_tracer.rs`** (`511` LOC):
  - Split `remove_redundant_nodes` into pattern matching vs perimeter pruning helpers.
- **`README.md`**:
  - Update workspace structure tree to list all `8` crates (`core`, `color`, `segment`, `geom`, `export`, `engine`, `parity`, `cli`).
  - Document `kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2` and `kurva-lab profile --engine v2`.

Verify Phase 4 gates.
Commit: `refactor(kurva-lab-color,kurva-lab-engine): split stage helpers` and `docs(readme): list all workspace crates and v2 commands`.

---

### Phase 5: Optional Separate Follow-Up Tasks (NOT Part of Pure Refactor!)

Track these in separate `fix(...)` / `feat(...)` branches **after** the refactor merges cleanly:
1. **Migrate `solve_global_region_colors` to Oklab**: Current implementation averages interior/band pixels in linear-light RGB (`sRGB^2.2`), shifting photo brightness/variance slightly (`-0.18` to `-0.31 dB` on high-res portrait photos vs v1). Moving to Oklab keeps the entire pipeline strictly Oklab-only and removes the remaining `linear_rgba_*` usage in `bezier_splat`.
2. **Deterministic `subpixel_segmenter` boundary iteration**: Replace `HashSet<usize>` with `BTreeSet<usize>` (or sorted `Vec<usize>`) after profiling to ensure bit-identical cross-run float accumulation.
3. **Evaluate retiring `EngineMode::LegacyV1_1` & legacy `contour_smoother` / `bezier_fitter`**: Only remove once confirmed no external experiment or user workflow needs `--engine v1`.

---

## 6. Final Verification Checklist

Before declaring the refactor complete:
- [ ] `cargo fmt --all -- --check` exits `0` (`0` diffs).
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` exits `0` (`0` warnings).
- [ ] `cargo test --workspace` exits `0` (all `>= 55` tests pass).
- [ ] `rg -n "too_many_arguments" crates/` returns `0` (or only justified legacy exemptions explicitly documented).
- [ ] `rg -n "unsafe " crates/` shows `unsafe` strictly inside `crates/kurva-lab-core/src/simd.rs` with `// SAFETY:` comments.
- [ ] Source modules (`*.rs`, excluding `tests.rs` and generated decision tree in `classifier.rs`) are cohesive and `<= 400–500` LOC; logic functions target `<= 40–60` LOC.
- [ ] `./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2` reports **`6/6 topology = 100.0`**, **`6/6 PASS(IMPROVED)`**, and **exact baseline match (`107.10`)**.
- [ ] `./target/release/kurva-lab profile --engine v2` shows no performance regression (`synth_aa_1024` `splat <= 0.1 ms`, `total ~1010 ms`).
- [ ] `benchmarks/v1.1_baseline.tsv` is **unmodified** (`git diff benchmarks/` is empty).

---

## Final Cleanup (Mandatory)

Once **every** phase above is implemented, verified against all checklist gates, and ready to merge/finish:

1. **Delete this guide file** from the repository:
   ```bash
   git rm REFACTORING_GUIDE.md
   git commit -m "docs: remove completed REFACTORING_GUIDE.md"
   ```
2. Verify `REFACTORING_GUIDE.md` no longer exists on `main` (`git status` clean) before finishing the refactoring task.
