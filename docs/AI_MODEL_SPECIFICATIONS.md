# AI/ML Model Specifications for Replacing Legacy Decision Trees

> **Status:** Living Specification (`main` @ `13f87c7`) — **M3/M4** now have clean-room `clean_v2` feature extractors & first-principles rules in `VectorGraphV2`; **M1/M2** remain legacy `classifier.rs` pending external model training in a separate repository.
> **Scope:** Defines exact behavioral contracts, targets, input/feature schemas, runtime constraints, ground-truth labeling strategies, and acceptance gates for replacing legacy decision trees (and upgrading M3/M4 rules) in `kurva-lab` with ONNX-exported ML models.
> **Non-Goal:** This document deliberately does **not** prescribe model architectures, training frameworks, or hyperparameter choices. Any model family that satisfies the functional, numerical, determinism, latency, and quality contracts below is valid.
> **Current `v2` Baseline Anchor:** `benchmarks/v1.1_baseline.tsv` is **frozen** (`100.0`). Current `v2` score: **`108.22`** (6/6 `PASS(IMPROVED)`, topology `100.0`).

---

## 1. Overview of Decision Trees & Current `v2` Status (`main` @ `13f87c7`)

`kurva-lab` originally inherited **4 hardcoded decision trees** ported from legacy C++ (`classifier.cpp`, `segmenters.cpp`, and `contour_smoother`):

| ID | Model Role | Legacy Symbol | Current `VectorGraphV2` Status | Call Frequency |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | Image Type & Quality Classifier | `classify_image_type_with_ext` (`classifier.rs:6`) | **Still legacy** (still contains 6–7 digit trained splits; deferred to external training repo) | `1×` per image |
| **M2** | Palette Mode Selector | `classify_palette_mode` (`classifier.rs:165`) | **Still legacy** (deferred to external training repo) | `1×` per image |
| **M3** | Shadowing / Halo Segment Detector | `is_probably_shadowing_segment` (`shadow.rs:11`) | **Replaced in `v2`** by clean-room [`shadow_v2.rs`](../crates/kurva-lab-segment/src/subpixel_segmenter/shadow_v2.rs) (`ShadowFeaturesV2`, `is_halo_segment_v2`); legacy isolated to `LegacyV1_1` | `1×` per segment (batches of 10s–10,000s) |
| **M4** | Contour Corner Puncturing Detector | `is_probably_punctured_node` (`contour_smoother/mod.rs:46`) | **Replaced in `v2`** by clean-room [`corner_features.rs`](../crates/kurva-lab-geom/src/corner_features.rs) (`CornerFeaturesV2`, `is_sharp_corner_v2`) | `1×` per contour node (batches of 100s–100,000s) |

> **Note:** In addition to M1–M4, external training/calibration can optionally supply continuous hyperparameter overrides for [`ImageContextV2` / `derive_adaptive_params`](../crates/kurva-lab-core/src/presets_v2.rs) to eliminate the remaining ~12 manual scaling coefficients in `presets_v2.rs`.

### Why Replace M1 & M2 Next (and Optionally Upgrade M3/M4)?
1. **Remaining legacy fingerprint:** M1 and M2 (`classifier.rs`, 770 lines) are the **only** remaining legacy trained decision trees with recognizable 6–7 digit float splits in `VectorGraphV2`.
2. **Color-space lock-in:** M1 and M2 still rely on legacy sRGB/BGRA statistics, `ColorHistogram` peaks, and hardcoded thresholds calibrated for legacy quantization.
3. **Generalization:** Trained models built on clean datasets in the separate training repo will adapt far better to modern artwork (anti-aliased flat illustrations, noisy JPEG logos, transparent icons, high-resolution gradients, and soft photo edges).

---

## 2. Shared Cross-Model Contracts

Every model delivered for `kurva-lab` **must** adhere to these system-wide contracts:

### 2.1 Feature Flag & Safe Fallback
- ONNX inference must be gated behind an optional Cargo feature flag (e.g., `--features onnx`) so default builds remain lightweight and directly A/B comparable against the frozen legacy trees.
- If a model file is missing, fails schema validation, fails checksum verification, or produces non-finite outputs (`NaN`/`Inf`), the runtime must fail loudly in strict/CI mode or cleanly fall back to the corresponding legacy decision tree in production mode (never panic on inference errors).
- Never modify or overwrite `benchmarks/v1.1_baseline.tsv` (frozen scoring anchor = `100.0`).

### 2.2 Interchange Format (ONNX) & Metadata
- **Format:** Self-contained `.onnx` artifact (opset stable across standard CPU runtimes). No external weights files or runtime network downloads.
- **Tensor naming:** Explicitly named inputs (e.g., `features`, optional `ext_flags`) and outputs (e.g., `probabilities` or `logits`).
- **Precision:** `float32` (`f32`) primary tensor I/O (or `float64` if explicitly justified; inputs must be clamped/sanitized to finite values before entering the graph).
- **Dynamic batch axis:** Models **M3** and **M4** must support dynamic batch size `N` (`shape: [N, D]`) so thousands of segments or nodes can be evaluated in a single batched inference call. **M1** and **M2** should also accept `[N, D]` (used with `N = 1` at runtime) for uniform offline evaluation.
- **Embedded model metadata** (ONNX `metadata_props` or companion JSON manifest):
  - `model_id`: `kurva_m1_image_type` | `kurva_m2_palette_mode` | `kurva_m3_shadow_segment` | `kurva_m4_corner_puncture`
  - `schema_version`: SemVer (e.g., `1.0.0`)
  - `feature_contract`: `legacy_v1` or `clean_v2` (must match the extractor compiled in Rust)
  - `color_space`: `srgb_legacy` | `oklab_alpha` | `none_geometric`
  - `normalization`: exact per-feature mean/std, min/max, or `none` (preferred: bake preprocessing inside the ONNX graph so Rust passes raw documented units)
  - `class_labels`: exact ordered list matching output column indices
  - `default_threshold`: decision threshold for binary models (M3, M4) or confidence fallback policy (M1, M2)
  - `sha256`: model artifact digest

### 2.3 Determinism Contract
- **Strictly deterministic CPU inference:** Running the same input twice across single-threaded (`T=1`), `T=2`, and default thread counts must produce **bit-identical** class decisions and identical output SVG SHA-256 hashes.
- Use deterministic tie-breaking when two classes share the exact same probability (`argmax` selects the lowest canonical index, documented per model).
- No stochastic layers (dropout, random sampling) active at inference time.

### 2.4 Numerical & Security Hygiene
- All input features must be finite (`!is_nan() && !is_infinite()`). Division-by-zero and empty-collection sentinels must match the exact specification tables below.
- Validate tensor shapes, data types, and artifact file sizes before loading untrusted `.onnx` files (OWASP / safe Rust invariants).

### 2.5 Standard Evaluation Gates (Repository Baseline)
Every candidate model integration is evaluated with the repo harness:
1. **Hard Topology Gate:** `100.0` topology score, `0` topology errors across all benchmark fixtures (`logo_sharp`, `transparent`, `transparent_flat`, `tiny_edge`, `logo_aa`, `photo_grad`). Any single topology regression is an automatic reject.
2. **Visual Quality Gate:** `kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2` must **not regress** below the current `v2` anchor (at `main` @ `13f87c7`: **`108.22`**, 6/6 `PASS(IMPROVED)`), and must show measurable improvement on the target failure modes of that model (or match quality while reducing SVG byte size / eliminating legacy dependencies).
3. **Real-World Holdout Check:** Evaluate visually and quantitatively (PSNR, SSIM, Oklab ΔE, SVG bytes) on real-world photos, flat logos, AA logos, and transparent icons excluded from training.
4. **Determinism Check:** Identical output SVG SHA-256 across `T=1`, `T=2`, and default threads.

---

## 3. Model M1: Image Type & Quality Classifier

Replaces `classify_image_type_with_ext` (`crates/kurva-lab-color/src/classifier.rs:6`).

### 3.1 Purpose & Target Objective
Classify an input raster image into its **vectorization category** and **default detail/quality level**. This decision selects the engine preset code (`0..=8`) and downstream anti-aliasing mode.

**Note on current pipeline coupling (`crates/kurva-lab-engine/src/lib.rs:195,240`):**
- When preparing features for **M2**, `engine` sets `is_aa = category != ImageCategory::Logo` (both `LogoAa` and `Photo` use AA palette weighting).
- When executing the final vectorization pipeline, `engine` sets `is_aa = category == ImageCategory::LogoAa`.
- `preset_code()` maps `(category, quality)` to `0..=8`:

| Canonical Class Index | Legacy Tag | `ImageCategory` | `DetailLevel` | `preset_code()` |
| :---: | :--- | :--- | :--- | :---: |
| `0` | `"logo 0"` | `Logo` | `Low` (`2`) | `0` |
| `1` | `"logo 1"` | `Logo` | `Medium` (`1`) | `1` |
| `2` | `"logo 2"` | `Logo` | `High` (`0`) | `2` |
| `3` | `"logo_aa 0"` | `LogoAa` | `Low` (`2`) | `3` |
| `4` | `"logo_aa 1"` | `LogoAa` | `Medium` (`1`) | `4` |
| `5` | `"logo_aa 2"` | `LogoAa` | `High` (`0`) | `5` |
| `6` | `"photo 0"` | `Photo` | `Low` (`2`) | `6` |
| `7` | `"photo 1"` | `Photo` | `Medium` (`1`) | `7` |
| `8` | `"photo 2"` | `Photo` | `High` (`0`) | `8` |

> **Watch out for inverted quality numbers in legacy tags!** In `"logo 0|1|2"`, `"0"` = `Low`, `"1"` = `Medium`, `"2"` = `High`. Meanwhile in `DetailLevel` enum, `High = 0`, `Medium = 1`, `Low = 2`. Using the canonical `0..=8` index above eliminates this inversion (`index == preset_code`).

### 3.2 Output Contract
- **Primary output:** `probabilities` shape `[N, 9]`, float32, softmax probabilities summing to `1.0` over canonical classes `0..=8`.
- **Optional decomposed output (allowed for multi-task training):**
  - `category_probs` `[N, 3]` (`Logo`, `LogoAa`, `Photo`)
  - `quality_probs` `[N, 3]` (`Low`, `Medium`, `High`)
  - Must be combinable deterministically into `preset_code = cat * 3 + qual`.
- **Tie-breaking:** Lowest canonical index wins.
- **Downstream override:** If the user explicitly passes a `detail_override` (`Low` / `Medium` / `High`), the predicted `category` is kept and `quality` is overridden (`crates/kurva-lab-engine/src/lib.rs:236-238`).
- **Low-confidence safeguard:** If `max(probs) < fallback_threshold`, either defer to the safest category (`Photo` or `LogoAa` `Medium`, never `Logo` on noisy input) or preserve legacy fallback during A/B testing.

### 3.3 Required Capabilities, Edge Cases & Invariances
The model **must** handle:
1. **Hard-edged flat logos (`Logo`):** Zero or near-zero anti-aliasing fringes, few unique colors, sharp 1-pixel step edges. Must **not** be misclassified as `LogoAa` or `Photo` (otherwise unnecessary AA halo splitting adds bloat and blur).
2. **Anti-aliased logos & UI icons (`LogoAa`):** Smooth 1–2 px transition bands between flat regions, vector-rendered PNGs, typography. Must distinguish clean AA edges from photographic noise/gradients.
3. **Photographs, illustrations & smooth gradients (`Photo`):** High unique-color count, continuous shading, soft bokeh/blur, sensor/JPEG compression noise.
4. **JPEG-compressed flat logos:** Must tolerate moderate 4:2:0 / block ringing artifacts around otherwise flat colors without falsely flipping everything to `Photo` (or when artifacts are severe, prefer `LogoAa` rather than producing broken flat contours).
5. **Alpha / transparency:** Works identically on pre-flattened transparent images and opaque images; handles near-empty or single-color images without NaN or panic.
6. **Tiny images (`<= 64×64`, e.g., favicons, `tiny_edge`):** Edge profile returns `[0.0; 5]` when `width < 6 || height < 6`. The model must still pick a sensible class.
7. **Large images (megapixel+):** Scale-normalized features must dominate so resizing a clean logo up from `256px` to `2048px` does not arbitrarily switch it from `Logo` to `Photo` (legacy tree branches on raw `f[9] = n` and `f[13] = unique_count`!).
8. **File extension neutrality:** Do **not** over-rely on file extensions (`.jpg` vs `.jpeg` vs `.png` vs unknown/in-memory buffers). Extension metadata is optional and must only act as a weak prior, never a hard failure when empty (`""`) or `".jpg"`.
9. **Orientation & flip invariance:** Horizontal/vertical flips and 90° rotations of an image must produce the exact same class (up to floating-point rounding).

### 3.4 Input Specification

#### Option A — Legacy-Compatible Feature Vector (`legacy_v1`, `[N, 20]` + optional `ext_is_lossless_or_match`)
Matches `compute_image_features` (`crates/kurva-lab-color/src/classifier.rs:674-714`), run after `load_preset(9)` (`EP_CLASSIFY`), `EdgeImage::update`, `PaletteFinder::execute`, and `run_over_segmentation`:

| Index | Formula / Source | Range / Units | Legacy Tree Used? | Legacy Notes / Quirks |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `sqrt(sum_sig0_sq / n)` where `s0 = sum_4nbrs dist_sq(pc, pn)` | `[0, ∞)` | Yes | sRGB/BGRA float `[0..1]` 4-neighbor sum squared distance RMS |
| `1` | `sqrt(sum_sig1_sq / n)` where `s1 = dist_sq(pc, avg_4nbrs)` | `[0, ∞)` | Yes | Laplacian-like residual RMS in BGRA `[0..1]` |
| `2` | `0.5 * (edge_prof[0] + edge_prof[4])` | `[0, 1]` | Yes | Outer wings of normalized 5-tap strong-edge luminance profile (`0` if `w<6 \|\| h<6`) |
| `3` | `0.5 * (edge_prof[1] + edge_prof[3])` | `[0, 1]` | Yes | Inner shoulders of normalized 5-tap strong-edge profile |
| `4` | `edge_prof[2]` | `[0, 1]` | Yes | Center peak of normalized 5-tap strong-edge profile (`~1.0` = sharp step) |
| `5` | `mean_bnd_err / (mean_int_err + mean_bnd_err)` (`0` if denom `<= 0`) | `[0, 1]` | Yes | Boundary share of pixel-to-segment squared error (8-connected boundary) |
| `6` | `tot_err / n` | `[0, ∞)` | **No** | Mean pixel-to-segment squared residual |
| `7` | `bnd_err / bnd_cnt` (`0` if `bnd_cnt == 0`) | `[0, ∞)` | Yes | Mean squared residual on segment boundary pixels |
| `8` | `int_err / int_cnt` (`0` if `int_cnt == 0`) | `[0, ∞)` | Yes | Mean squared residual on segment interior pixels |
| `9` | `n = width * height` | `[0, ∞)` | Yes | Raw pixel count (cast to `f32` in one legacy split) |
| `10` | `r_count = max(seg_map) + 1` (`0` if no seg map) | `[0, n]` | Yes | Over-segmentation region count |
| `11` | `r_count / n` | `[0, 1]` | Yes | Regions per pixel |
| `12` | `r_count / sqrt(n)` | `[0, sqrt(n)]` | Yes | Regions per linear image scale |
| `13` | `unique_count` (unique packed BGRA u32 colors) | `[0, n]` | Yes | Exact unique RGBA count |
| `14` | `m4 / (m2 * m2) - 3.0` (`-3.0` if `m2 <= 0`) | `[-3, ∞)` | **No** | **Quirk:** signed channel-sum kurtosis |
| `15` | `m2` (weighted 2nd moment of signed channel-sum residual) | `[0, ∞)` | Yes | **Quirk:** peak bytes cast directly to `[0..255]` floats when assigning pixels |
| `16` | `m4` (weighted 4th moment of signed channel-sum residual) | `[0, ∞)` | Yes | Same `[0..255]` float quirk as `f[15]` |
| `17` | `w1 / w0` (`0` if `w0 <= 0`) | `[0, 1]` | **No** | Remaining `ColorHistogram(16)` weight after zeroing peaks (no dilation) |
| `18` | `w2 / w0` (`0` if `w0 <= 0`) | `[0, 1]` | Yes | Remaining weight after zeroing dilated peaks |
| `19` | `w3 / w0` (`0` if `w0 <= 0`) | `[0, 1]` | Yes | Remaining weight after zeroing peak-pair line segments |
| `ext` | Legacy flag: `ext in {".bmp",".png",".jpeg",".tiff"}` | `{0, 1}` | Yes | **Quirk:** legacy excludes `".jpg"` and `".webp"` |

#### Option B — Recommended Clean Feature Contract (`clean_v2`, Preferred for New Training)
If training from scratch (recommended so legacy `ColorHistogram` can eventually be retired from `classifier.rs`):
- Replace BGRA distance stats (`f[0..2], f[6..9]`) with **Oklab** (`[L, a, b, alpha]`) perceptual equivalents so thresholds align with human vision.
- Replace `f[14..17]` quirks with proper **per-pixel Oklab Euclidean residual moments** (`mean`, `std`, `p90`, `p99`, excess kurtosis).
- Replace raw `f[9]` and `f[13]` with **scale-invariant transforms**: `log10(n)`, `log10(unique_count + 1)`, `unique_count / n`, `aspect_ratio_sym = max(w,h)/min(w,h)`.
- Replace `f[17..20]` (`ColorHistogram(16)` BGRA) with **Oklab histogram / peak-coverage ratios** (or palette reconstruction error ratios at `k = 4, 8, 12` from `PaletteFinder`).
- Add explicit **JPEG/noise & transparency indicators**:
  - `has_transparency` (`alpha < 255` pixel fraction)
  - `edge_sharpness_entropy` or histogram of strong-edge step widths (1 px vs 2–3 px vs >3 px)
  - `flat_pixel_ratio` (fraction of pixels with 4-neighbor Oklab ΔE < `0.005`)
  - `gradient_smooth_ratio` (fraction of pixels with small non-zero monotonic gradient)
  - `file_format_flags` (optional one-hot: `lossless`, `lossy_jpeg`, `lossy_webp`, `unknown` — **always** tested with `unknown` during training via feature dropout so format never becomes a shortcut).
- *Optional alternative modality:* If desired, a model may additionally (or instead) accept a downscaled raster/edge patch (e.g., `H×W×C` normalized RGBA/Oklab thumbnail plus multi-scale crops) — provided it meets the latency and determinism budgets below.

### 3.5 Runtime, Latency & Memory Budget
- **Call frequency:** `1×` per image.
- **Target inference latency (CPU, release build):** `<= 2 ms` per image (p95); hard ceiling `<= 10 ms` (so classification remains negligible vs. total vectorization time of `~50–900 ms`).
- **Peak extra RAM:** `<= 64 MB` (model weights + runtime buffer).
- **Artifact size target:** `<= 10 MB` recommended (compact enough to ship/bundle).

### 3.6 Ground-Truth Data & Labeling Specification
Recommended labeling strategy (avoids subjective human bias):
- **Primary method (Self-Supervised Preset Sweep):** For each training image, run `kurva-lab` across all 9 presets (`0..=8`) using fixed-quality / optimal-palette evaluation and score each resulting SVG by a composite objective:
  - Perceptual fidelity (Oklab ΔE, SSIM, PSNR vs. original)
  - File-size efficiency (SVG bytes / path count penalty to avoid always picking `High`)
  - Hard topology pass (`0` topology errors)
  - Assign the ground-truth label to the **Pareto-optimal preset** matching the target quality tier (`Low` = smallest acceptable SVG, `Medium` = balanced, `High` = peak fidelity).
- **Secondary method (Category Supervision):** Use known asset provenance for `category`:
  - Crisp rasterized SVGs without AA → `Logo`
  - Rasterized SVGs/icons/typography with AA (and clean digital illustrations) → `LogoAa`
  - Camera photos, film scans, painted art, synthetic continuous-gradient renders → `Photo`
- **Dataset coverage & splits:**
  - Include: clean logos, AA logos, typography/wordmarks, icons (`16×16` to `512×512`), transparent PNGs, JPEG-recompressed logos (`Q=50..95`), vector illustrations, gradients, anime/line-art, natural photos, noisy low-light photos, screenshots.
  - **Leakage prevention:** Split train/val/test by **source image ID** (never put two JPEG qualities or resizes of the same image across train and test).
  - Balance classes (or apply class-weighted loss) so rare `Logo` (`0..=2`) and `LogoAa 0` / `Photo 0,2` classes are not drowned out by `Photo 1`.

### 3.7 Acceptance Criteria
- Top-1 category accuracy (`Logo` / `LogoAa` / `Photo`): **`>= 95%`** on clean holdout test set; `Logo`↔`Photo` catastrophic confusion rate **`<= 1%`**.
- Adjacent-tier tolerance: exact preset match **`>= 80%`**; within `±1` detail level of same category **`>= 95%`**.
- Zero regressions when invoked on `kurva-lab` benchmark suite (`score >= 108.48`, topology `100.0`).
- Robust when `ext = ""` and when `ext = ".jpg"` (no accuracy drop > `1%` vs `".jpeg"`).
- Deterministic SHA-256 across thread counts.

---

## 4. Model M2: Palette Mode Selector

Replaces `classify_palette_mode` (`crates/kurva-lab-color/src/classifier.rs:165`).

### 4.1 Purpose & Target Objective
Given the candidate k-means palettes for `k = 2..=12` (already computed in **Oklab** by `PaletteFinder::compute_all_palettes`), decide whether the image should use:
- a **fixed compact palette** of exactly `k` colors (`k ∈ {2, 3, ..., 12}`), or
- **unlimited / adaptive palette mode** (`"13"` → `use_fixed_palette = false`, `palette_num_colors = 12`).

| Canonical Class Index | Legacy Tag | `use_fixed_palette` | `palette_num_colors` | Behavior in `PaletteFinder::execute` |
| :---: | :---: | :---: | :---: | :--- |
| `0..=10` | `"2".."12"` | `true` | `index + 2` | Uses `candidate_palettes[k]` and snaps segments to fixed palette |
| `11` | `"13"` | `false` | `12` (`best_num_colors`) | Uses adaptive/unlimited segmentation colors (preserves gradients/photos) |

### 4.2 Output Contract
- **Primary output:** `probabilities` shape `[N, 12]`, float32, softmax summing to `1.0` over canonical classes `0..=11` (`k=2..=12`, then `unlimited`).
- **Tie-breaking:** Lowest canonical index (prefers simpler palette on exact ties).
- **Important consistency guard:** If the image has fewer than `k` unique colors (`unique_count <= 12`), the runtime may cap or clamp fixed `k` to `unique_count.max(1)` or prevent choosing `k > unique_count`.
- **Low-confidence safeguard:** If `max(probs) < fallback_threshold`, fall back to `"13"` (unlimited) for `Photo` images (avoids severe posterization/banding) or `best_num_colors` for `Logo` images.

### 4.3 Required Capabilities, Edge Cases & Invariances
1. **Exact small-palette recovery:** A 2-, 3-, 4-, ..., 12-color flat or AA logo must recover the exact true color count `k` (e.g., do not pick `k=3` for a 4-color logo and drop a small accent color!).
2. **Rare high-contrast accent preservation:** Logos with a small bright accent (`0.2%–2%` of pixels, e.g., a red dot on a black-and-white logo) must not be under-segmented.
3. **Gradient & photo safety:** Photos, smooth shading, and multi-tone illustrations must reliably select `unlimited` (`"13"`) to prevent ugly color banding.
4. **Over-quantization avoidance:** For a clean 3-color AA logo with thousands of blended edge pixels (`unique_count >> 12`), the model must still recognize that the image has only 3 underlying solid colors (`k=3`), not jump to `"13"`.
5. **Under-population guard:** When evaluating candidate `k`, detect degenerate/empty or near-zero-weight clusters (captured by `f[51..62]`).
6. **Scale invariance:** Scaling a logo up by `2×` or `4×` changes raw pixel counts (`f[1]`, `f[51..62]`). The model (or `clean_v2` features) must generalize across image resolutions from `32×32` icons to `4K` artwork.
7. **Coupling awareness with `is_aa`:** M2 is called with `is_aa = (category != Logo)` during `classify()`, and with the pipeline's `is_aa` in `PaletteFinder::execute`. Features must clearly reflect or work under both modes.

### 4.4 Input Specification

#### Option A — Legacy-Compatible Feature Vector (`legacy_v1`, `[N, 62]`)
Matches `PaletteFinder::compute_palette_features` (`crates/kurva-lab-color/src/palette_finder.rs:389-482`):

| Indices | Formula / Source | Range / Units | Legacy Tree Used? | Color Space / Notes |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `unique_count` (unique packed BGRA u32 colors) | `[1, n]` | Yes (`f[0]`) | Exact RGBA count |
| `1` | `n = img.len()` (total pixels) | `[1, ∞)` | No | Raw pixel count |
| `2..6` | Top-4 `k` values sorted by `candidate_costs[k]` ascending (`k ∈ 2..=12`) | `{2..12}` | `f[3]` | `cost = log10(sse + 1) + (k - 2) * cost_per_color` |
| `6..10` | Top-4 `k` values sorted by `candidate_sse[k]` ascending (`k ∈ 2..=12`) | `{2..12}` | No | Usually descending `k` (`12, 11, 10, 9`) unless SSE plateaus |
| `10..14` | Top-4 `candidate_sse[k] = log10(sse + 1.0)` ascending | `[0, ∞)` | `f[10], f[12], f[13]` | **AA:** `compute_aa_simplex_cost`. **Non-AA:** **sRGB** SSE (even though k-means runs in Oklab!) |
| `14..25` | `cost_rank[k]` for `k = 2..=12` (0 = lowest cost) | `[0, 12]` | `f[15], f[16]` | Note: `f[15]` is `cost_rank[k=3]`, `f[16]` is `cost_rank[k=4]` |
| `25..36` | `err_rank[k]` for `k = 2..=12` (0 = lowest error) | `[0, 12]` | No | Rank by `candidate_sse[k]` |
| `36` | `self.peak_colors.len()` | `[0, ∞)` | Yes | **Legacy BGRA `ColorHistogram`** peak count (8 or 16 bins) |
| `37` | `min(self.peak_weights)` (`0.0` if empty) | `[0, ∞)` | Yes | **Legacy BGRA `ColorHistogram`** smallest peak weight |
| `38..49` | `norm_err[k] = (candidate_sse[k] - min_err) / (max_err - min_err)` for `k=2..=12` (`0` if denom `== 0`) | `[0, 1]` | `f[39..=42], f[44]` | Normalized elbow curve (`f[38]` is `k=2`, `f[48]` is `k=12`) |
| `49` | `min_err = min_{k=2..12} candidate_sse[k]` | `[0, ∞)` | No | Scale: `log10(sse + 1.0)` |
| `50` | `max_err = max_{k=2..12} candidate_sse[k]` | `[0, ∞)` | Yes | Scale: `log10(sse + 1.0)` |
| `51..62` | Minimum per-cluster weighted count for each candidate palette `k = 2..=12` | `[0, n]` | `f[51]` | **Already Oklab** (`nearest_center_f32` in Oklab; weighted by `edge_weight` if `is_aa`, else `1.0`) |

> **Important legacy note:** Only **16 of the 62** indices are read by the legacy tree (`f[0], f[3], f[10], f[12], f[13], f[15], f[16], f[36], f[37], f[39], f[40], f[41], f[42], f[44], f[50], f[51]`). Also, `f[36]` and `f[37]` are the **only remaining reasons** `PaletteFinder::find_peaks` still builds a legacy BGRA `ColorHistogram`.

#### Option B — Recommended Clean Feature Contract (`clean_v2`, Retires Legacy `ColorHistogram`)
- Normalize all SSE/error curves per pixel (`mean_oklab_mse[k]` and `log10(mean_oklab_mse[k] + 1e-8)`) so the elbow shape is **resolution-independent**.
- Compute `candidate_sse[k]` consistently in **Oklab** (not sRGB for non-AA and simplex for AA — optionally include simplex error as its own separate 11-element curve!).
- Include **first and second derivatives (elbow curvature)** of the error curve: `Δe[k] = e[k-1] - e[k]`, `Δ²e[k]`.
- Replace raw `min_cluster_count[k]` (`f[51..62]`) with **fraction of total weight** `min_cluster_weight[k] / total_weight` plus `max_cluster_delta_e[k]` (worst cluster perceptual residual).
- Include **Oklab pairwise minimum inter-center distance** `min_{i!=j} ΔE(c_i, c_j)` for each `k = 2..=12` (detects when k-means starts splitting a single true flat color into two redundant clusters!).
- Replace `f[36..37]` (BGRA `ColorHistogram` peaks) with **Oklab peak count & min relative peak weight** (allows full removal of BGRA `ColorHistogram` from `palette_finder.rs`).
- Include `is_aa` flag (`{0, 1}`), `log10(n)`, `log10(unique_count + 1)`, and `unique_count / n` (or `category` hint from M1 if desired).

### 4.5 Runtime, Latency & Memory Budget
- **Call frequency:** `1×` per image.
- **Target inference latency (CPU, release build):** `<= 2 ms` per image (p95); hard ceiling `<= 10 ms`.
- **Peak extra RAM:** `<= 64 MB`.
- **Artifact size target:** `<= 10 MB`.

### 4.6 Ground-Truth Data & Labeling Specification
- **Flat/AA Logos (synthetic + real):** Rasterize SVGs with known ground-truth solid fill count `K* ∈ {2..12}` (with and without AA, varied stroke widths, transparency, JPEG noise). Note: if an SVG contains gradients or `K* > 12` distinct opaque solid fills, label as `"13"` (unlimited).
- **Optimal-k sweep (real assets & photos):** For images without known `K*`, run `kurva-lab` across `k=2..=12` (fixed) and `"13"` (unlimited). Choose the smallest `k` whose perceptual quality (Oklab ΔE / SSIM / PSNR) stays within a tight tolerance of `"13"` (e.g., `ΔPSNR >= -0.3 dB` and `max_region_ΔE < threshold`); otherwise label `"13"`.
- **Crucial edge cases to include:**
  - Logos with tiny `0.1%–2%` accent colors (ensures M2 doesn't drop accents).
  - Gradients with 2–4 stops (should lean `"13"` unless very narrow).
  - Very close two-tone colors (low ΔE) that still must be separated.
  - Same logo rendered at `32px`, `128px`, `512px`, `2048px`.
- **Leakage prevention:** Group splits by underlying vector/photo asset ID.

### 4.7 Acceptance Criteria
- Binary decision (`fixed` vs `unlimited`) accuracy: **`>= 95%`**; false-`fixed` rate on photos/gradients **`<= 2%`** (false-fixed destroys photos via banding).
- Exact `k` match on clean synthetic logos (`K* ∈ 2..=12`): **`>= 90%`**; under-estimation rate (`k < K*`, dropping a color) **`<= 3%`**.
- `kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2`: **`>= 108.48`**, topology **`100.0`**.
- Enables retiring legacy BGRA `ColorHistogram` peaks from `PaletteFinder` when using `clean_v2`.

---

## 5. Model M3: Shadowing / Halo Segment Detector

Replaces `is_probably_shadowing_segment` (`crates/kurva-lab-segment/src/subpixel_segmenter/shadow.rs:11`).

### 5.1 Purpose & Target Objective
During sub-pixel segmentation (`subpixel_segmenter/mod.rs:116,121`, active whenever `seg_flag_0c` is enabled), flag thin/intermediate **anti-aliasing halo or false "shadow" segments** that sit strictly between two true neighboring color regions so `split_and_merge_flagged()` (`shadow.rs:202`) absorbs their pixels into the adjacent non-flagged regions.

- **Positive (`true`, `flags |= 1`):** Segment is an unwanted AA blend / halo / false intermediate seam artifact — dissolve and merge its pixels into neighboring true regions.
- **Negative (`false`):** Segment is a real shape, thin stroke, text glyph, highlight, or legitimate dark shadow — **keep it intact**.

> **High-asymmetry error cost:**
> - **False positive (dissolving a real thin stroke, dot, eye highlight, or accent):** severe visual corruption — missing geometry or swallowed detail!
> - **False negative (keeping a tiny halo):** mild visual/SVG-size overhead — an extra narrow sliver region remains.
> Therefore, prioritize **high precision** (conservative positive threshold) before recall.

### 5.2 Output Contract
- **Primary output:** `probabilities` shape `[N, 1]` (or `[N, 2]` with `[p_keep, p_shadow]`), float32, in `[0, 1]`.
- **Decision:** `prob_shadow >= threshold` (calibrated default tuned for high precision, e.g., documented in metadata; must be configurable/overridable for A/B tests).
- **Dynamic batching:** Must accept variable `N` (`[N, D]`) in a single call for all segments in an image.
- **Edge safety:** If **all** segments in an image were predicted `true`, `drain_flagged_region` (`shadow.rs:233`) finds no non-flagged neighbor and leaves them intact; still, models should be tested against degenerate small-segment-count images (`n_seg <= 3`) and should not flag dominant background/foreground segments.

### 5.3 Required Capabilities, Edge Cases & Invariances
1. **True AA halo detection:** Identify 1–2 px wide slivers whose color lies near the convex linear/Oklab blend line between two larger adjacent neighbors (`C_seg ≈ (1-t)*C_A + t*C_B`, `t ∈ (0.05, 0.95)`).
2. **Preserve legitimate thin strokes & typography:** Thin 1–2 px lines/serifs/dots whose color is **not** an intermediate blend between their neighbors (e.g., black outline on white+red background, or crisp white text on dark bg) must **not** be flagged!
3. **Preserve legitimate gradients & shadows:** Drop shadows or dark shapes that are substantially larger (`interior_count` high) or outside the blend segment between neighbors must **not** be flagged.
4. **Preserve isolated small accents:** A tiny solid color island (e.g., 1–4 px eye glint or dot) surrounded by a single neighbor (`n_unique_neighbors == 1`) is **not** an inter-region halo.
5. **Color-order & luminance-polarity invariance:** Works equally for light-on-dark and dark-on-light halos, and across saturated hues (red-green, blue-yellow) where legacy luminance `0.11*B + 0.59*G + 0.30*R` misleads.
6. **Alpha-edge handling:** Handles semi-transparent AA fringes against transparent (`alpha=0`) backgrounds without conflating alpha blending with opaque color shadows.
7. **Deterministic segment-order invariance:** Evaluating segment `i` must produce the exact same probability regardless of segment ordering or batch grouping.

### 5.4 Input Specification

#### Option A — Legacy-Compatible Feature Vector (`legacy_v1`, `[N, 42]`)
Matches `compute_shadow_features` (`crates/kurva-lab-segment/src/subpixel_segmenter/shadow.rs:75-152`).

> **CRITICAL LEGACY BUG / DEAD-FEATURE AUDIT:**
> Out of the 42 array slots in `shadow.rs`:
> - **Only 16 indices are populated** (`8, 9, 11, 12..=21, 23, 24, 39`).
> - **26 indices are always `0.0`!**
> - Yet `is_probably_shadowing_segment` actively branches on **5 unpopulated always-zero indices**: `f[0], f[1], f[5], f[22], f[41]`.
> - Meanwhile **8 populated indices are ignored** by the legacy tree: `f[8], f[9], f[12], f[13], f[15], f[16], f[17], f[24]`.
>
> **Do not waste model capacity on always-zero slots.** For a new ML model, use Option B (`clean_v2`) or compact Option A to its 16 active indices.

| Index | Formula / Source | Populated? | Read by Legacy Tree? | Notes |
| :---: | :--- | :---: | :---: | :--- |
| `0, 1, 5, 22, 41` | Always `0.0` | **NO** | Yes (dead branches!) | Legacy C++ features dropped in port |
| `8` | `s.num_pixels` | Yes | No | Total pixels in segment |
| `9` | `s.interior_count` | Yes | No | Interior (non-boundary) pixels in segment |
| `11` | `nbs.len() - 1` | Yes | Yes | Neighbor count minus 1 (`-1.0` if isolated) |
| `12` | Count of neighbors with `interior_count == 0` | Yes | No | Thin/empty neighbor count |
| `13` | Count of neighbors with `num_pixels >= 5` | Yes | No | |
| `14` | Count of neighbors with `num_pixels >= 10` | Yes | Yes | |
| `15` | Count of neighbors with `num_pixels >= 15` | Yes | No | |
| `16` | Count of neighbors with `interior_count >= 5` | Yes | No | |
| `17` | Count of neighbors with `interior_count >= 10` | Yes | No | |
| `18` | Count of neighbors with `interior_count >= 15` | Yes | Yes | |
| `19` | Count of neighbors with `nl > lum` | Yes | Yes | Brighter neighbor count (legacy sRGB lum) |
| `20` | Count of neighbors with `nl <= lum` | Yes | Yes | Darker/equal neighbor count |
| `21` | `0.11*B + 0.59*G + 0.30*R` | Yes | Yes | Legacy sRGB luminance `[0..1]` |
| `23` | `interior_count / boundary_pixels.len()` (`0` if empty) | Yes | Yes | Compactness / thickness proxy |
| `24` | `(bbox_max_x - bbox_min_x) / (bbox_max_y - bbox_min_y)` (`0` if `h == 0`) | Yes | No | **Quirk:** not orientation-symmetric (`w/h` vs `h/w`) |
| `39` | `min_nb dist_sq_4d(s.mean_color_f, nb.mean_color_f)` (`1e100` if no valid nb!) | Yes | Yes | **Sentinel warning:** clamp/replace `1e100` before ML inference! |
| All others | Always `0.0` | **NO** | No | `2..4, 6..7, 10, 25..38, 40` |

#### Option B — Recommended Clean Feature Contract (`clean_v2`, Strongly Preferred)
Replace legacy incomplete features with true **halo geometry + perceptual color-collinearity** descriptors (all computed in **Oklab** `[L, a, b, alpha]` and orientation-invariant geometry):
1. **Segment geometry & scale:**
   - `log1p(num_pixels)`, `log1p(interior_count)`, `boundary_count / num_pixels`
   - `interior_to_boundary_ratio = interior_count / max(1, boundary_count)`
   - `area_fraction = num_pixels / total_image_pixels`
   - `sym_aspect_ratio = max(bw, bh) / max(1, min(bw, bh))` (orientation-invariant!)
   - `bbox_fill_ratio = num_pixels / ((bw + 1) * (bh + 1))`
   - `elongation = perimeter^2 / max(1, 4*pi*area)` (or thinness proxy)
2. **Neighbor topology:**
   - `valid_neighbor_count` (count of distinct valid neighbor segments)
   - `emp_neighbor_count`, `large_neighbor_counts` (`>= 5, 10, 15, 30` pixels & interior counts)
   - `max_neighbor_pixels_ratio = max_nb_pixels / max(1, num_pixels)`
   - `shared_boundary_top1_frac`, `shared_boundary_top2_frac` (fraction of this segment's perimeter touching its largest and second-largest contact neighbors — true halos touch *two* dominant neighbors along opposite sides!)
3. **Perceptual Oklab color & AA-blend collinearity (the single strongest missing signal in legacy!):**
   - `seg_L`, `seg_chroma = hypot(a, b)`, `seg_alpha`
   - `min_nb_oklab_dist` (clamped to `[0, 2.0]`, never `1e100`!) and `mean_nb_oklab_dist`
   - `brighter_nb_count`, `darker_nb_count` (using Oklab `L`)
   - **Pairwise blend collinearity across top contact neighbor pairs `(A, B)`:**
     - `best_blend_residual`: minimum perpendicular Oklab distance from `C_seg` to the line segment `[C_A, C_B]` (for a pure AA halo, this is `≈ 0`!)
     - `best_blend_t`: projection parameter `t ∈ [0, 1]` at the best pair (`0.5` = dead-center blend; `0` or `1` = close to a neighbor)
     - `best_pair_span = ΔE(C_A, C_B)` (distinguishes a real contrast seam from flat noise)
     - `best_pair_contact_frac = (contact_A + contact_B) / total_contact`
   - Same collinearity metric computed in **linear RGB** (since most rasterizers blend AA in linear RGB or sRGB, not Oklab!).
   - `within_segment_color_var`: Oklab variance/MAD of pixels inside the segment (noisy transition vs. solid stroke).
4. **Sanitization:** Replace any empty-neighbor distance sentinel (`1e100`) with a finite constant (e.g., `2.0`) plus an explicit `has_neighbors` flag `{0, 1}`.

### 5.5 Runtime, Latency & Memory Budget
- **Call frequency:** `1×` per sub-pixel segment, called inside `flag_shadow_segments()`. For typical images: `50`–`5,000` segments.
- **Batching requirement:** Gather all segment features into a single contiguous `[N, D]` tensor and execute **1 ONNX call per image** (not `N` calls!).
- **Target inference latency (CPU, release build):** `<= 1.0 ms` per 1,000 segments (p95); hard ceiling `<= 5.0 ms` per 1,000 segments.
- **Peak extra RAM:** `<= 32 MB`.
- **Artifact size target:** `<= 5 MB`.

### 5.6 Ground-Truth Data & Labeling Specification
- **Primary method (Exact Synthetic Vector-Raster Ground Truth):**
  - Generate diverse vector scenes with known clean geometry (logos, icons, thin strokes, nested rings, overlapping shapes, typography, crisp highlights, real soft shadows).
  - Rasterize at `1×` with anti-aliasing (mixing sRGB, linear RGB, and premultiplied-alpha rasterizers) and at `1×` without AA (or extract exact dominating region ID per pixel via supersampling `8×–16×`).
  - Run `kurva-lab`'s pixel + subpixel segmentation up to `flag_shadow_segments()` on the AA raster.
  - Label each segment automatically:
    - **`1` (halo/shadow)** if removing/merging it improves (or strictly preserves within ε) the SVG/region reconstruction against the exact supersampled vector ground truth, **AND** the segment does not correspond to a distinct true source vector shape.
    - **`0` (keep)** if the segment maps to a real source vector shape, stroke, dot, highlight, or legitimate shadow region whose removal deletes true geometry or degrades ΔE/SSIM.
- **Edge cases required:** 1 px and 1.5 px thin strokes, small dots/glints, serif tips, curved diagonal edges between high-contrast colors, 3-way junctions, transparent PNG edges, and JPEG-compressed AA logos.
- **Leakage prevention:** Split by source scene/asset ID.

### 5.7 Acceptance Criteria
- **Precision on `halo=1`:** **`>= 95%`** (avoid deleting real thin features).
- **Recall on `halo=1`:** **`>= 80%`** (match or beat legacy tree without sacrificing precision).
- **Thin-stroke preservation rate (real 1–2 px strokes wrongly dissolved):** **`<= 1%`**.
- `kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2`: **`>= 108.48`**, with special focus on `logo_aa` (currently `30.23 dB`, `2430 B`) and `transparent_flat`, topology **`100.0`**.
- Batched inference overhead adds `<= 5 ms` on `synth_aa_1024`.

---

## 6. Model M4: Contour Corner Puncturing Detector

Replaces `is_probably_punctured_node` (`crates/kurva-lab-geom/src/contour_smoother/mod.rs:46`), called identically from:
- `crates/kurva-lab-geom/src/edge_smoother/corners.rs:93` (`v2` `VectorGraph` path)
- `crates/kurva-lab-geom/src/contour_smoother/aa_init.rs:189` (`v1.1` legacy `VectorImage` path)

*(Note: `do_puncture_corners` is `[0, 1, 0]` in all presets except `EP_PHOTO_MED` and `EP_PHOTO_LOW`, where it is `[0, 0, 0]`.)*

### 6.1 Purpose & Target Objective
Inspect a local sliding window of contour vertices around node `k` and decide whether node `k` is a **true sharp geometric corner** that must be **punctured** (marked `node_type = 3`, `corner_flags[k] |= 0x01`, and split into separate curve edges by `split_graph_at_corners`) rather than smoothed over with a `G1`-continuous Bezier curve.

- **Positive (`true`, puncture):** Node `k` is a genuine sharp corner, vertex, serif tip, or intentional angular kink — break tangent continuity here so curves meet sharply.
- **Negative (`false`, smooth):** Node `k` lies on a smooth curve, gentle arc, straight segment, or pixel-staircase quantization artifact — preserve smoothness across node `k`.

### 6.2 Output Contract
- **Primary output:** `probabilities` shape `[N, 1]` (or `[N, 2]`), float32, in `[0, 1]`.
- **Decision:** `prob_corner >= threshold` (calibrated in metadata).
- **Dynamic batching:** Must accept variable `N` (`[N, D]`) in a single call for all eligible contour nodes in the entire graph/image (e.g., collect all 7-node / W-node windows across all edges before calling ONNX once).
- **Separate peak flag preserved:** In both call sites (`corners.rs:90-92`, `aa_init.rs:186-188`), `edge.corner_flags[k] |= 0x08` (`is_peak`) is set independently from the ML decision — keep that logic intact.
- **Optional post-processing compatibility:** Note that `is_peak` prevents double-puncturing adjacent nodes only if trained/calibrated properly; verify that adjacent-node double punctures do not spike and cause degenerate micro-edges (`split_graph_at_corners`).

### 6.3 Required Capabilities, Edge Cases & Invariances
1. **Strict Euclidean symmetry:**
   - **Translation invariance:** Shifting the contour anywhere in `(x, y)` must give identical output.
   - **Rotation invariance:** Rotating the contour by any angle `θ ∈ [0, 360°)` must give identical output.
   - **Reflection / traversal-direction invariance:** Reversing the window (`wp[0..7]` → `wp[6..0]`) must give **exact** identical output!
2. **Scale invariance (critical for zoomed/high-res vs tiny icons):** Whether a rounded corner or sharp right-angle corner has edge lengths `0.5 px` or `5.0 px`, the decision should depend on curvature/angle geometry relative to local edge scale (not break on raw edge lengths).
3. **True corner vs. smooth curve discrimination:**
   - Sharp corners (`30°`, `45°`, `60°`, `90°`, `120°`, `135°` turns between two smooth/straight flanks) → **puncture (`true`)**.
   - Gentle/tight smooth curves (circles, ellipses, rounded rectangles, S-curves where turning energy is spread across neighboring nodes) → **do not puncture (`false`)**.
4. **Pixel staircase & AA jitter rejection:** Staircase ripples or sub-pixel fitting wobble of a straight/diagonal edge must **not** trigger false punctures.
5. **Close-by double corners:** On small glyphs/rectangles (e.g., 4-pixel-wide stroke caps or sharp serifs), two true corners separated by only `2–4` nodes must **both** be detected cleanly without suppressing each other.
6. **Acute tips / spikes:** Very sharp V-tips (`< 30°`, turning energy `a[2] > 3.7`) must reliably puncture.
7. **Zero-length edge safety:** Coincident consecutive nodes (`l[idx] == 0.0`) must yield finite `0.0` unit vectors / safe sentinels — never `NaN`.
8. **Topology safety:** Must never generate invalid/zero-length graph edges or break closed loops when passed to `split_graph_at_corners`.

### 6.4 Input Specification
M4 is **100% geometric** (zero color-space dependency — works identically regardless of Oklab/sRGB!).

#### Option A — Legacy-Compatible Feature Vector (`legacy_v1`, `[N, 21]`)
Matches `extract_corner_features` (`crates/kurva-lab-geom/src/edge_smoother/corners.rs:8-61`) and its duplicate `extract_features_21` (`crates/kurva-lab-geom/src/contour_smoother/aa_init.rs:123-171`).

Given a 7-node polyline window `wp[0..7]`:
- Edge vectors: `e[i] = wp[i+1] - wp[i]` for `i = 0..6`
- Lengths: `l[i] = ||e[i]||_2`
- Unit tangents: `u[i] = e[i] / l[i]` if `l[i] > 0`, else `(0, 0)`
- Turning energies: `a[i] = 2.0 - 2.0 * dot(u[i], u[i+1])` for `i = 0..5` (note: equals `2 - 2 cos(θ_i) ∈ [0, 4]`, where `0` = straight, `2` = `90°`, `4` = `180°` reversal)
- Flank canonical ordering:
  - If `a[1] <= a[3]`: `(s_out, s_in, o_in, o_out) = (a[0], a[1], a[3], a[4])`
  - Else: `(s_out, s_in, o_in, o_out) = (a[4], a[3], a[1], a[0])`
- Sorted flank array: `flk = sort([a[0], a[1], a[3], a[4]])`
- Sorted triple: `tri = sort([s_out, s_in, o_out])`

| Index | Formula / Definition | Range | Legacy Tree Used? | Notes |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `a[0] + a[1] + a[3] + a[4]` | `[0, 16]` | Yes | Total flank turning energy |
| `1` | `a[1] + a[3]` | `[0, 8]` | No | Immediate neighbor turning energy |
| `2` | `s_out + s_in + o_out` | `[0, 12]` | Yes | Excludes opposite inner flank `o_in` |
| `3` | `s_out + s_in` | `[0, 8]` | No | Quieter-side total turning energy |
| `4` | `s_out` | `[0, 4]` | No | Quieter outer flank |
| `5` | `s_in` | `[0, 4]` | No | Quieter inner flank |
| `6` | `a[2]` | `[0, 4]` | Yes | Center node turning energy |
| `7` | `o_in` | `[0, 4]` | No | Louder inner flank |
| `8` | `o_out` | `[0, 4]` | Yes | Louder outer flank |
| `9..15` | `l[0..6]` | `[0, ∞)` | No | Raw segment lengths (px) — unused by legacy tree |
| `15` | `1.0` if `a[2] == max(a[0..5])`, else `0.0` | `{0, 1}` | Yes | Center is local peak turning energy |
| `16` | `flk[0]` | `[0, 4]` | Yes | Smallest of the 4 flank turning energies |
| `17` | `flk[1]` | `[0, 4]` | No | Second-smallest flank turning energy |
| `18` | `std(flk)` | `[0, 2]` | No | Population std of `[a[0], a[1], a[3], a[4]]` |
| `19` | `tri[1]` | `[0, 4]` | No | Median of `[s_out, s_in, o_out]` |
| `20` | `std(tri)` | `[0, 2]` | No | Population std of `[s_out, s_in, o_out]` |

> **Legacy note:** Only **6 of the 21** features are used by the legacy tree (`f[0], f[2], f[6], f[8], f[15], f[16]`). The codebase also duplicates `extract_corner_features` in two files (`corners.rs` and `aa_init.rs`); unifying them behind a single shared helper is recommended when implementing the ONNX integration.

#### Option B — Recommended Enhanced Geometric Input (`clean_v2`)
To improve generalization over curved/rounded corners and closely spaced serifs while keeping **exact** Euclidean & reversal invariance:
- Keep the 21 legacy features, **but normalize raw lengths** `l[i] / mean(l)` and add `log1p(mean(l))` (so scale is explicit and bounded).
- Add **signed curvature / inflection consistency**: `same_sign_flanks`, `turn_sign_changes`, `abs(signed_turn_sum_left)`, `abs(signed_turn_sum_right)` — distinguishes an inflection/S-curve from a convex corner!
- Add **multi-scale chord angles** at offsets `±2` and `±3` (angle between `wp[3]-wp[1]` and `wp[5]-wp[3]`, and between `wp[3]-wp[0]` and `wp[6]-wp[3]`) — strongly separates crisp L-corners from small circles!
- Add **point-to-chord distance ratio**: distance of `wp[3]` from chord `(wp[0], wp[6])` divided by chord length.
- *Optional extended context:* Window size may be widened (e.g., 9 or 11 nodes, padded/wrapped properly for open vs closed edges) provided the input remains strictly rotation/translation/reversal-invariant and respects the latency budget. Note that open edges with `m <= 6` and closed loops with `m <= 6` are currently skipped (`corners.rs:66`).

### 6.5 Runtime, Latency & Memory Budget
- **Call frequency:** `1×` per eligible contour node per smoothing run. Large images can have `2,000`–`50,000+` contour nodes.
- **Batching requirement:** Must evaluate all nodes in a single batched `[N, D]` ONNX call (chunked only if `N` exceeds a safe buffer cap like `65,536` to bound peak memory).
- **Target inference latency (CPU, release build):** `<= 0.5 ms` per 10,000 nodes (p95); hard ceiling `<= 2.0 ms` per 10,000 nodes (must not regress `smooth` stage latency beyond noise).
- **Peak extra RAM:** `<= 16 MB`.
- **Artifact size target:** `<= 2 MB` (very small tabular/local geometry task).

### 6.6 Ground-Truth Data & Labeling Specification
- **Primary method (Exact Synthetic Vector Contours):**
  - Generate parametric ground-truth vector primitives: polygons (angles `15°..165°`), stars, fonts/glyphs (serif + sans-serif), rounded rectangles (radii `1px..50px`), circles/ellipses (`r = 3px..200px`), Bézier splines with known `C0` corners vs `G1` smooth knots, and S-curves.
  - Rasterize (binary + AA + slight JPEG noise), then run `kurva-lab` through segmentation, boundary tracing, and Phase 0 smoothing — stopping **right before** `puncture_corners_graph`!
  - Label each traced node `k` by projecting it onto the true source SVG path:
    - **`1` (corner)** if node `k` is the **closest contour node** to a true `C0` sharp corner of the source path (within `<= 1.5 px` distance, with turning energy consistent with the true angle).
    - **`0` (smooth)** if node `k` lies along a true `G1`-smooth segment or line interior.
- **Important nuance:** Always generate training windows from **`kurva-lab`'s actual traced + Phase-0-smoothed contours**, NOT ideal synthetic polylines alone — otherwise the model suffers distribution shift against real sub-pixel tracer spacing and smoothing wobble!
- **Leakage prevention:** Split train/val/test by source glyph/shape template (not by individual contour nodes from the same shape).

### 6.7 Acceptance Criteria
- **Corner F1-score** on held-out traced contours (real Phase-0 distribution): **`>= 0.96`**.
- **False-positive rate on circles / ellipses / rounded corners:** **`<= 1%`** (no jagged polygonized circles!).
- **Sharp-corner recall (`angle <= 120°`, flank spacing `>= 3 px`):** **`>= 0.95`**.
- **Symmetry unit test:** Max probability difference under arbitrary translation, 90°/45° rotation, and window reversal **`<= 1e-5`**.
- **NaN/degenerate unit test:** Coincident nodes (`l[i] == 0`) return finite valid probabilities without panic.
- `kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2`: **`>= 108.48`**, topology **`100.0`**, with zero regression on `logo_sharp` (`33.34 dB`), `tiny_edge` (`99.00 dB`), and `logo_aa` (`30.23 dB`).

---

## 7. Recommended Rollout Order & Migration Plan

Implement and validate **one model at a time** (never swap all 4 simultaneously, so any score shift is cleanly attributable):

1. **Phase 1 — Infrastructure & Shared ONNX Harness**
   - Add optional `--features onnx` crate/module dependency with schema validation, metadata verification, deterministic CPU execution config, and automatic fallback to legacy trees.
   - Add offline dataset export CLI helper (optional subcommand) to dump exact feature vectors + ground-truth SVG/metrics during training.
2. **Phase 2 — M4 (`is_probably_punctured_node`) — Safest First Target**
   - Purely geometric (zero Oklab/sRGB coupling), small `[N, D]` batch input, fast synthetic ground-truth generation, immediate measurable impact on `logo_sharp` / `logo_aa` / typography sharpness.
   - Also deduplicate `extract_corner_features` (`corners.rs`) and `extract_features_21` (`aa_init.rs`) into a shared helper.
3. **Phase 3 — M3 (`is_probably_shadowing_segment`)**
   - Biggest bug-fix upside (replaces 5 dead unpopulated branches in `shadow.rs`) and directly improves AA halo cleanup via Oklab/linear-RGB blend collinearity.
4. **Phase 4 — M1 (`classify_image_type_with_ext`)**
   - Replaces legacy sRGB/BGRA image classifier and fixes `.jpg`/`.webp` extension gap and raw-resolution splits.
5. **Phase 5 — M2 (`classify_palette_mode`) + Legacy `ColorHistogram` Retirement**
   - Replaces the final tree and removes the last dependency on legacy BGRA `ColorHistogram` peaks (`f[36..37]` in `palette_finder.rs` and `color_features` in `classifier.rs`).

### Exit Conditions for Retiring a Legacy Tree
A legacy decision tree may only be deleted (or moved behind `legacy` test-only cfg) once its replacement ONNX model:
- passes all acceptance criteria in its section on a held-out test set,
- passes the hard topology gate (`100.0`, `0` errors),
- meets or beats the frozen-baseline `v2` score (`108.48`+) across all 6 fixtures,
- passes deterministic SHA-256 verification (`T=1` == `T=2` == default), and
- stays within its CPU latency, RAM, and artifact-size budgets.
