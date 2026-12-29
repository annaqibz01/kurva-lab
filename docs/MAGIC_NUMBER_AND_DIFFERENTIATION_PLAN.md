# Magic-Number Elimination, Parameter Provenance & Next-Gen Differentiation Plan (`v2`+)

> **Status:** Planning Document (Architecture & Algorithm Evolution)
> **Companion Docs:**
> - [`docs/AI_MODEL_SPECIFICATIONS.md`](AI_MODEL_SPECIFICATIONS.md) — Target specs for replacing the 4 legacy decision trees with external `.onnx` models.
> - [`docs/OPEN_SOURCE_FALLBACK_TREE_PLAN.md`](OPEN_SOURCE_FALLBACK_TREE_PLAN.md) — Clean-room `clean_v2` rules & shallow decision trees for open-source default/fallback.
> **Scope:** Covers **every remaining magic number, weight, threshold, sentinel, duplicated constant, dead preset key, and legacy parameter** outside the 4 decision trees, plus concrete **optimizations & algorithmic differentiators** that separate `kurva` completely from the legacy `vector-machine-re` baseline.
> **Baseline Anchor:** `benchmarks/v1.1_baseline.tsv` is **frozen** (`100.0`) and must never be overwritten. Current `v2` anchor score: **`108.48`** (6/6 `PASS(IMPROVED)`, topology `100.0`).

---

## 1. Strategic Goal

After removing the 4 legacy decision trees (covered by the companion docs), `kurva-lab` still inherits **200+ hardcoded literals, 1,480 lines of opaque legacy preset `.txt` files, arbitrary float sentinels, duplicated constants, and fixed heuristic weights**.

This plan achieves two goals simultaneously:
1. **Total Traceability & Cleanliness:** Every surviving constant has an explicit name, physical/mathematical unit, derivation or empirical justification, and single source of truth — zero unexplained magic numbers in the active `v2` engine.
2. **True Algorithmic Differentiation (Beyond Porting Legacy):** Replace static legacy constants with **adaptive, perceptual (Oklab), resolution-independent, and noise-aware mechanisms** — plus targeted new optimizations that improve quality, SVG compactness, and speed over legacy `vector-machine-re`.

---

## 2. Complete Audit of Remaining Magic Numbers

Every constant below is verified against the current repository (`main` @ `600585e`) and classified into one of 4 buckets:
- **Bucket A — Duplicated Constants & Ugly Sentinels** (zero visual risk; safe immediate cleanup).
- **Bucket B — Dead / Unread Legacy Preset Keys** (zero runtime impact in `v2`; safe removal after audit).
- **Bucket C — Legacy Hardcoded Algorithm Weights & Fixed Presets** (high differentiation opportunity; replace with typed `PresetsV2` + adaptive Oklab/scale-free formulas).
- **Bucket D — `v2` R&D Tunables & Export Tolerances** (already structured, but need formal rationale, documentation, and adaptive/calibrated upgrades).

---

### 2.1 Bucket A — Duplicated Constants & Arbitrary Sentinels

| Category | Current File & Line(s) | Current Literal | Problem | Replacement |
| :--- | :--- | :--- | :--- | :--- |
| Duplicate `1/255` | `crates/kurva-lab-core/src/simd.rs:8` | `INV_255_GM = 0.003_921_569_f32` | Duplicates `kurva_lab_core::INV_255_F32` | Import `crate::math::INV_255_F32` |
| Duplicate `1/255` | `crates/kurva-lab-geom/src/exact_gm.rs:10` | `INV_255_GM = 0.003_921_569_f32` | Duplicates `kurva_lab_core::INV_255_F32` | Import `kurva_lab_core::INV_255_F32` |
| Duplicate `1/255` | `crates/kurva-lab-geom/src/contour_smoother/aa_init.rs:55` | `INV_255_CS = 0.003_921_569_f32` | Duplicates `kurva_lab_core::INV_255_F32` | Import `kurva_lab_core::INV_255_F32` |
| Duplicate `1/255` | `crates/kurva-lab-segment/src/subpixel_segmenter/mod.rs:23` | `INV_255_SP = 0.003_921_569_f32` | Duplicates `kurva_lab_core::INV_255_F32` | Import `kurva_lab_core::INV_255_F32` |
| Legacy stroke width | `crates/kurva-lab-core/src/settings.rs:183`, `pdf.rs:48`, `eps.rs:42,89`, `ai.rs:65` | `0.09375` (`3/32 px`) | Repeated raw literal in 4 crates/files | Named `pub const LEGACY_SEAM_STROKE_PX: f64 = 3.0 / 32.0;` in `settings.rs` |
| Huge float sentinel | `crates/kurva-lab-color/src/palette_finder.rs:32,33,184,185,354,355,402,403` | `1e6` | Arbitrary uncomputed-cost placeholder (breaks if SSE log scale ever changes) | `Option<f64>` or `f64::INFINITY` (with explicit `.is_finite()` guards) |
| Huge float sentinel | `crates/kurva-lab-color/src/palette_finder.rs:375,404,405` | `1e300_f64` / `-1e300_f64` | Arbitrary min/max initializer | `f64::INFINITY` / `f64::NEG_INFINITY` |
| Huge float sentinel | `crates/kurva-lab-segment/src/subpixel_segmenter/shadow.rs:87` | `1e100_f64` | Arbitrary no-neighbor min distance (leaked into ML feature `f[39]`!) | `Option<f64>` (`f64::INFINITY` internally; finite bounded `2.0` + `has_neighbors` in `ShadowFeaturesV2`) |
| Huge float sentinel | `crates/kurva-lab-segment/src/subpixel_segmenter/shadow.rs:237,248` | `1e10_f32` | Arbitrary swap cost ceiling | `f32::INFINITY` |
| Format constant | `crates/kurva-lab-export/src/dxf/objects.rs:98` | `1e20` | AutoCAD DXF `Layout1` dummy plot-window sentinel | Keep, extract as `DXF_LAYOUT_UNSET_EXTENT: f64 = 1e20` with spec comment |

---

### 2.2 Bucket B — Legacy Preset Files & Dead / Unread Keys

`crates/kurva-lab-core/presets/` contains **10 `.txt` files (`1,480` lines total)** ported verbatim from `vector-machine-re`. Auditing `get_i32` / `get_f64` / `get_f64_array3` call sites across `crates/` shows several keys are **never read in Rust**:

| Unread Key(s) in `presets/*.txt` | Status | Action for `v2` |
| :--- | :--- | :--- |
| `Preprocessor::filter_type`, `Preprocessor::reduce_noise_order` | Unread in Rust `engine` | Move into typed `PreprocessConfigV2` |
| `SuperPixelSegmenter::*`, `SuperPixels::*` | Dead legacy keys | Omit from `PresetsV2` (keep `.txt` only for `LegacyV1_1` parity) |
| `FlowField::affinity_cost_scale` | Dead legacy key | Omit from `PresetsV2` |
| `ContourSmoother::optimizer_type` | Dead legacy key | Omit from `PresetsV2` |
| `ContourSmoother::length_barrier_weight` | Dead legacy key | Omit from `PresetsV2` |
| `ContourSmoother::puncture_flatness_thresh`, `puncture_corner_thresh` | Replaced by M4 (`CornerFeaturesV2`) | Omit from `PresetsV2` |
| `ContourSmoother::anti_inv_pot_meas_scale` | Dead legacy key | Omit from `PresetsV2` |

---

### 2.3 Bucket C — Legacy Hardcoded Algorithm Weights (Core Differentiation Targets)

These constants govern **how `kurva-lab` looks and feels** and currently have no documented derivation:

| Subsystem | File & Line(s) | Current Value(s) | Meaning / Current Flaw | Next-Gen Replacement |
| :--- | :--- | :--- | :--- | :--- |
| **Edge weighting** | `crates/kurva-lab-color/src/edge_image.rs:16-17,32,86` | `scale = 42.0`, `floor = 0.0032`, `SCALE = 1 / 3.464_101_6` (`1/√12`) | Fixed linear sRGB ramp (`w = 1 - b/255 * 42`), hits floor at `b ≈ 6` (~`2.3%` edge!). Ignores image noise floor and perceptual Oklab contrast. | **Noise-Adaptive Oklab Edge Weighting** (§3.1) |
| **Oklab histogram binning** | `crates/kurva-lab-color/src/palette_finder.rs:51-53` | `0.9999`, `(a+0.4)/0.8`, `16.0` | Hardcoded chroma box `[-0.4, 0.4]` (actually sRGB-in-Oklab spans `a ∈ [-0.234, 0.276]`, `b ∈ [-0.312, 0.199]`, wasting ~40% of bins!) | Extract `OKLAB_A_RANGE` / `OKLAB_B_RANGE` exact sRGB gamut bounds in `kurva_lab_core::oklab` (§3.2) |
| **k-means convergence** | `crates/kurva-lab-color/src/palette_finder.rs:317` | `max_diff < 0.004_f32`, `10` iters | Fixed magic `0.004` in Oklab (`< 1/2` JND ≈ `0.01`, actually reasonable, but undocumented & capped at `10` iters) | Named `OKLAB_JND_FRAC` (`0.004 ≈ 0.2 * JND`) + relative energy delta stop |
| **Global preprocessing filter** | `crates/kurva-lab-engine/src/lib.rs:446` | `apply_bilateral_oklab_5x5(..., 1.2, 0.035)` | Hardcoded `sigma_s = 1.2 px`, `sigma_r = 0.035` ΔE for every image regardless of noise/compression | **Noise-Estimated Bilateral Sigma** (`sigma_r` derived from MAD of image Laplacian in Oklab!) (§3.3) |
| **Pixel segmentation** | `crates/kurva-lab-engine/src/lib.rs:132-141`, `pixel_segmenter/mod.rs:52-53` | `lambda_pre = 0.0001..0.001`, `lambda_initial`, `lambda_final = 0.05..0.1`, `rise_fraction = 0.4..0.5`, `min_num_pixels = 0..4` | Tuned in legacy sRGB scale, applied to Oklab `v2`! Causes inconsistent over-/under-segmentation across resolutions. | **Typed `PresetsV2` + Perceptual Scale Calibration** (§3.4) |
| **Sub-pixel segmentation** | `crates/kurva-lab-engine/src/lib.rs:144-154`, `subpixel_segmenter/mod.rs:48` | `lambda_f = 0.1`, `beach_lambda_f = 1e-5`, `color_cluster_margin = 0.1`, `self_weight_eps = 0.1`, `penalty = [0.01, 1.0]` | Magic legacy regularization ratios with no units or comments | Typed `PresetsV2` with documented units (Oklab ΔE² vs coverage variance) |
| **Global penalty tables** | `crates/kurva-lab-core/src/settings.rs:7-14` | `K_LENGTH_PENALTY_*`, `K_PRIOR_STRENGTHS_*` (`[0.5..40.0]`, `[0.05..20.0]`, etc.) | Legacy UI slider bounds copied verbatim | Derive slider ranges cleanly from `PresetsV2` min/max profiles |
| **AA node init clamp** | `crates/kurva-lab-geom/src/contour_smoother/aa_init.rs:120` | `clamp(-0.333, 0.333)` | Undocumented 1/3-pixel sub-pixel displacement limit | Named `AA_INIT_MAX_SHIFT_PX: f64 = 1.0 / 3.0;` (rationale: avoids crossing neighboring pixel center at `0.5 px`) |
| **Curvature smoothing epsilon** | `crates/kurva-lab-geom/src/edge_smoother/priors.rs:59,89` | `+ 0.001` | Undocumented Huber/Charbonnier softening term inside `sqrt(2 - 2 cos θ + ε)` | Named `CURVATURE_SOFTEN_EPS: f64 = 1e-3;` (comment: bounds derivative at `θ = 0`) |
| **Exact GM area guard** | `crates/kurva-lab-geom/src/exact_gm.rs:616` | `\|sum_area - 1.0\| > 0.001` | Undocumented pixel-coverage mass conservation tolerance | Named `GM_AREA_CONSERVATION_TOL: f64 = 1e-3;` |
| **Weights finder KKT tol** | `crates/kurva-lab-segment/src/weights_finder.rs:159` | `worst_val = -0.0001_f64` | Active-set non-negativity tolerance | Named `KKT_VIOLATION_TOL: f64 = -1e-4;` |
| **Bezier fitter thresholds** | `crates/kurva-lab-engine/src/lib.rs:158-160`, `edge_fitter.rs:147` | `stat_thresh_initial = 1e-8..1e-4`, `stat_thresh_final = 0.2..0.5`, `COLLINEAR_LINE_TOL_SQ = 0.04²` | Fixed pixel tolerances regardless of detail level or output DPI | Scale `COLLINEAR_TOL` by target detail tier (§3.5) |
| **CG optimizer params** | `crates/kurva-lab-core/src/settings.rs:130-152`, `presets/*.txt:88-140` | 17 fields × 3 phases × 10 presets (`510` numbers!) | Massive duplicated tables (`cg_num_blind_steps = 50`, `cg_max_step_size = 0.3`, etc.) | Consolidate into 3 named optimizer tiers (`Fast`, `Balanced`, `Accurate`) in `PresetsV2` (§3.4) |

---

### 2.4 Bucket D — `v2` R&D Tunables & Export Parameters

These are **original `v2` parameters** already organized in structs, but several still lack documented derivations or inline extraction:

| Location | Current Parameter(s) | Current Value(s) | Recommended Cleanup / Upgrade |
| :--- | :--- | :--- | :--- |
| `bezier_splat/mod.rs:78-112` | `BezierSplatParams` (28 fields) | `band_radius=2.0`, `init_tau_aa=1.50`, `init_tau_photo=1.80`, `min_tau=0.85`, `max_tau=2.80`, `cauchy_sigma=0.08`, `min_delta_e=0.018`, `line_promote_rms_thresh=0.22`, `split_rms_thresh=0.22`, `split_min_rel_gain=0.25`, etc. | Document units + derivation (`min_delta_e ≈ 0.9 * Oklab JND`, `cauchy_sigma ≈ 4 * JND`, `max_tau ≈ sqrt(2) * 2.0`), move per-preset overrides into `PresetsV2` |
| `bezier_splat/color_solve.rs:10,46` | `MAX_COLOR_DRIFT_DE`, `w_band` | `0.06`, `0.5 / d_ok_sq.max(1e-5)` | Make `MAX_COLOR_DRIFT_DE` configurable per preset (tighter `0.03` for logos, `0.06` for photos); name `BAND_WEIGHT_SCALE` and `MIN_CONTRAST_SQ` |
| `bezier_splat/solver.rs:99,131,139,169,191` | LM damping & acceptance | `mu=1e-3`, `0.3`, `1e-6`, `1e-4` | Move into named `LmConfig` constants with standard Marquardt rationale |
| `bezier_splat/seam_junc.rs:164,170,534` | Seam G1 & junction gates | `lin <= 0.5`, `cos_ang in (0.95, 0.999)` (`~2.5°..18°`), `pred_gain > 1e-5` | Name `SEAM_MIN_HANDLE_PX`, `SEAM_G1_COS_MIN`, `SEAM_G1_COS_MAX` (express angle range explicitly in comments!) |
| `export/svg.rs:23-30,238` | `adaptive_stroke_width`, `COLLINEAR_TOL_SQ` | `min_dim <= 64`, `min_dim / 900.0`, `[0.35, 1.50]`, `0.02²` | Name constants and allow detail-aware precision scaling (`low` looser, `high` tighter) |
| `export/dxf/entities.rs:68` | DXF flattening threshold | `0.002` (mode 1) / `0.0005` (else) | Named `DXF_FLATTEN_TOL_FAST` / `DXF_FLATTEN_TOL_FINE` |

---

## 3. High-Impact Algorithmic Differentiators (New Additions & Optimizations)

To make `kurva-lab` **fundamentally superior and distinct from legacy `vector-machine-re`**, replace static legacy constants with the following concrete upgrades:

### 3.1 Noise-Adaptive Oklab Edge Weighting (`EdgeImageV2`)
- **Legacy flaw:** `EdgeImage` measures 4-neighbor **sRGB/BGRA** Euclidean distance and applies a fixed linear cliff `1 - (b/255) * 42.0` floored at `0.0032`. On noisy JPEG photos, flat skin/sky pixels hit the floor; on low-contrast pastel logos, real edges get ignored.
- **Upgrade:**
  1. Compute 4-neighbor gradient directly in **Oklab** (`ΔE_oklab`).
  2. Estimate the image's **perceptual noise floor `σ_n`** via the robust median absolute deviation (MAD) of high-pass Laplacian Oklab magnitude (`σ_n = 1.4826 * median(|L|)` on a deterministic stride sample — O(0.5 ms)).
  3. Replace the linear cliff `42.0` with a **smooth Cauchy/rational weight** anchored to `σ_n` and Oklab JND (`0.02`):
     $$
     w(x, y) = \frac{1}{1 + \left(\frac{\Delta E(x, y)}{\max(0.02,\ 2.5\,\sigma_n)}\right)^2}
     $$
     clamped cleanly to `[EDGE_WEIGHT_FLOOR, 1.0]`.
- **Differentiator:** Smoothly suppresses JPEG noise and AA fringes without arbitrary cliff constants, adapts automatically between crisp PNG logos (`σ_n ≈ 0`) and noisy camera JPEGs (`σ_n ≈ 0.015–0.04`).

### 3.2 Exact sRGB-in-Oklab Gamut Binning (Fixes ~40% Wasted Histogram Bins)
- **Current flaw:** `palette_finder.rs:52-53` maps `a, b ∈ [-0.4, 0.4]`, leaving ~40% of the `16³` bins permanently unreachable for sRGB images.
- **Upgrade:** Define tight, mathematically verified sRGB-gamut Oklab bounds in `kurva_lab_core::oklab`:
  - `L ∈ [0.0, 1.0]`
  - `a ∈ [-0.24, 0.28]`
  - `b ∈ [-0.32, 0.20]`
  (verified by unit test sweeping all 8 sRGB cube corners + edges!).
- **Benefit:** **~2× finer perceptual resolution** inside the exact same `4096`-bin array with zero extra memory or CPU cost (improves both `find_dominant_oklab_seed` and `PaletteFeaturesV2` peak detection!).

### 3.3 Noise-Estimated Bilateral Denoising (`PreprocessV2`)
- **Current flaw:** `engine/lib.rs:446` hardcodes `sigma_s = 1.2, sigma_r = 0.035`. On clean illustrations, `0.035` can blur subtle pastel details; on noisy high-ISO photos, it under-denoises.
- **Upgrade:** Reuse `σ_n` from §3.1:
  - If `σ_n < 0.004` (clean digital art / crisp logo): **skip bilateral filter entirely** (saves runtime and preserves razor-sharp corners!).
  - Else: scale `sigma_r = (2.5 * σ_n).clamp(0.015, 0.065)` automatically; choose `sigma_s = 1.2` (derived from `5×5` kernel half-width `2 / 1.65`).
- **Benefit:** Zero magic numbers, faster on clean images, visibly cleaner flat zones on compressed JPEGs.

### 3.4 Typed, Compact `PresetsV2` (Replaces 1,480 Lines of Legacy `.txt`)
- **Current flaw:** 10 `.txt` files × 148 lines = 1,480 lines of untyped text with dead keys, duplicate optimizer blocks, and string-lookup overhead.
- **Upgrade:** Introduce `crates/kurva-lab-core/src/presets_v2.rs`:
  - Pure Rust `struct PipelineConfigV2` with strongly typed sub-configs (`PreprocessCfg`, `EdgeCfg`, `PaletteCfg`, `PixelSegCfg`, `SubPixelCfg`, `SmoothCfg`, `CgTier`, `BezierFitCfg`, `SplatCfg`, `ExportCfg`).
  - Only **3 shared `CgTier` definitions** (`Fast`, `Balanced`, `Accurate`) instead of 30 repeated optimizer blocks.
  - Only **9 semantic presets** (`Logo|LogoAa|Photo × Low|Medium|High`) with explicit doc comments stating the perceptual intent of every deviation from defaults.
  - **Resolution-aware scaling helper:** derive `min_num_pixels` / `split_min_chord` / `adaptive_stroke_width` cleanly from canvas scale rather than one-size-fits-all constants (e.g., `16×16` favicon vs `4000×3000` photo).
  - Keep `presets/*.txt` strictly behind `LegacyV1_1` parity mode so historical `v1.1` benchmarks remain reproducible forever.

### 3.5 Error-Budget-Driven Export Precision (`SvgPrecisionV2`)
- **Current flaw:** `svg.rs` uses fixed `COLLINEAR_TOL_SQ = 0.02²` and `edge_fitter.rs` uses fixed `0.04²` regardless of `Low` / `Medium` / `High` detail level.
- **Upgrade:** Derive collinearity, curve-demotion, and coordinate quantization tolerances from a single user-meaningful **`DetailLevel` error budget** (`max_geom_err_px`):
  - `High`: `0.015 px` (razor fidelity, larger SVG)
  - `Medium`: `0.035 px` (balanced default — current sweet spot)
  - `Low`: `0.075 px` (compact web/icon SVG, fewer curves & shorter path strings)
- **Benefit:** Noticeably smaller SVG outputs on `Low`/`Medium` without losing crispness on `High`, replacing unrelated magic floats with **one intelligible control parameter**.

### 3.6 Additional High-ROI Optimizations Worth Adding
1. **Single-Pass Image Oklab Cache:** Currently `PaletteFinder`, `preprocessor`, `pixel_segmenter`, `subpixel_segmenter`, and `bezier_splat` each re-run `bgra_u8_to_oklaba_f32` independently on image pixels. Sharing a read-only `OklabImage` buffer (or row-cached slice) eliminates redundant LUT + `cbrt()` work across stages (especially on megapixel images like `14430370.jpg`).
2. **Real-AA Seam `G1` Calibration (Unblock Track 3b):** Current `enable_seam_g1` stays opt-in (`false`) because the smoothstep Oklab proxy slightly diverges from `rsvg-convert` coverage. Replacing the smoothstep proxy with an **exact analytic box-filter/linear-coverage integral** along the pixel footprint would unlock `enable_seam_g1 = true` with zero `logo_aa` regression and smoother curves on portraits and logos.
3. **Adaptive `Line`/`Arc`/`Cubic` Primitive Selection:** Beyond `Line <-> Cubic`, promoting true circular/elliptical corner arcs (when curvature variance is low and residual beats cubic) both cuts SVG byte size significantly and produces CAD-grade geometry for logos and icons.
4. **Automatic Parameter Telemetry (`kurva-lab audit-params`):** Optional dev subcommand that prints effective `PipelineConfigV2`, estimated `σ_n`, image gamut stats, and per-stage active vs. bypassed counts — makes tuning empirical and repeatable instead of guesswork.
5. **Dual-License Separation Hook:** Keep `PipelineConfigV2` and adaptive formulas clean-room and open source (`AGPLv3` / `Commercial`), while allowing optional external `.onnx` models (`AI_MODEL_SPECIFICATIONS.md`) to supply not just discrete decisions (M1–M4) but optionally **per-image continuous parameter deltas** (`Δlambda`, `Δsigma_r`, `Δtau`) in commercial builds later!

---

## 4. Phased Implementation Roadmap

Execute strictly one phase per branch, verifying hard gates after every phase:

### Phase A — Zero-Risk Cleanup (Bucket A)
- Deduplicate all 4 `INV_255_*` copies → `kurva_lab_core::INV_255_F32`.
- Extract `LEGACY_SEAM_STROKE_PX` in `settings.rs` and reuse in `pdf.rs`, `eps.rs`, `ai.rs`.
- Replace `1e6`, `1e10`, `1e100`, `1e300` sentinels with `Option<f64>` / `f64::INFINITY` / `f32::INFINITY`.
- Name remaining numerical guards (`CURVATURE_SOFTEN_EPS`, `GM_AREA_CONSERVATION_TOL`, `AA_INIT_MAX_SHIFT_PX`, `KKT_VIOLATION_TOL`, `DXF_FLATTEN_TOL_*`, `DXF_LAYOUT_UNSET_EXTENT`).
- **Exit Gate:** Bit-identical SVG output SHA-256 on all 6 benchmark fixtures + `14430370.jpg`, `cargo clippy -- -D warnings`, `cargo test --workspace`.

### Phase B — Oklab Gamut Bounds & Shared Cache (§3.2 + §3.6.1)
- Add exact sRGB-in-Oklab gamut bounds (`OKLAB_A_RANGE`, `OKLAB_B_RANGE`) + unit test covering all RGB cube corners.
- Update `oklab_bin_idx` in `palette_finder.rs` to use tight gamut bounds.
- Share preconverted Oklab pixel buffer between preprocessing, edge stats, palette finder, and segmentation (with memory check for megapixel images).
- **Exit Gate:** Topology `100.0`, `v2` score `>= 108.48`, faster or equal total latency on `synth_aa_512` / `synth_aa_1024`.

### Phase C — Noise-Adaptive Edge Weighting & Bilateral Filter (§3.1 + §3.3)
- Implement robust Oklab Laplacian MAD noise estimator `estimate_noise_sigma_oklab`.
- Add adaptive Cauchy edge weighting (`EdgeImageV2`) and adaptive bilateral gating (`PreprocessV2`) behind `v2`.
- Test specifically on: clean PNG logos (`logo_sharp`, `logo_aa`, `transparent_flat`), gradients (`photo_grad`), and noisy JPEG (`14430370.jpg`).
- **Exit Gate:** Topology `100.0`, `v2` score `>= 108.48`, no regression on `14430370.jpg` PSNR/SSIM/ΔE, clean logos skip bilateral automatically.

### Phase D — Typed `PresetsV2` & Error-Budget Export (§3.4 + §3.5)
- Add `crates/kurva-lab-core/src/presets_v2.rs` with 3 `CgTier`s and 9 typed semantic presets (zero dead keys).
- Tie `edge_fitter` & `svg` collinearity tolerances to `DetailLevel` error budget (`max_geom_err_px`).
- Wire `VectorGraphV2` to `PresetsV2`; isolate `presets/*.txt` strictly to `LegacyV1_1`.
- **Exit Gate:** Topology `100.0`, `v2` score `>= 108.48`, deterministic SHA-256 across `T=1`, `T=2`, and default threads, smaller or equal SVG size on `Low`/`Medium`.

### Phase E — Differentiator R&D Tracks (§3.6.2–§3.6.5)
- Analytic box-filter coverage proxy for `seam_junc` (re-test `enable_seam_g1 = true` on `logo_aa`).
- Optional circular arc promotion in `edge_fitter` / `svg`.
- Optional `kurva-lab audit-params` telemetry command.
- Keep each track independently gated (adopt only if hard topology = `100.0` AND measurable win in visual quality, size, or speed).

### Plateau / Tolerance Policy
- **Never relaxed:** topology `100.0` (`0` errors), determinism (`T=1 == T=2 == default`), zero `NaN`/`Inf`/panic, zero `clippy -D warnings` warnings.
- **Secondary metrics:** allow max **3 focused tuning iterations** per track. If an experimental adaptive formula plateaus below the current `v2` score (`108.48`), keep the simpler verified setting behind an opt-in flag and record the measured result rather than forcing complexity.

---

## 5. Verification Checklist (All Phases)

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2
./target/release/kurva-lab profile --engine v2
```

**Determinism check (`T=1` == `T=2` == default):**
```bash
RAYON_NUM_THREADS=1 ./target/release/kurva-lab run <img.jpg> /tmp/out_t1.svg auto --engine v2
RAYON_NUM_THREADS=2 ./target/release/kurva-lab run <img.jpg> /tmp/out_t2.svg auto --engine v2
./target/release/kurva-lab run <img.jpg> /tmp/out_td.svg auto --engine v2
sha256sum /tmp/out_t1.svg /tmp/out_t2.svg /tmp/out_td.svg
```

---

## 6. Definition of Done

- [ ] Zero duplicate `INV_255_*` or raw `0.09375` literals anywhere in `crates/`.
- [ ] Zero arbitrary `1e6` / `1e10` / `1e100` / `1e300` sentinels in active `v2` code.
- [ ] Every surviving constant in `v2` has a descriptive name, unit, and written rationale.
- [ ] Dead preset keys removed from `v2` (`presets/*.txt` isolated strictly to `LegacyV1_1` parity).
- [ ] Tight sRGB-in-Oklab gamut bounds verified by unit test.
- [ ] Noise-adaptive edge weights and bilateral denoising validated across logos, AA graphics, and photos.
- [ ] Typed `PresetsV2` + `DetailLevel` error budget active for `VectorGraphV2`.
- [ ] Hard topology gate `100.0`, `v2` score `>= 108.48`, and strict multi-thread determinism verified.
