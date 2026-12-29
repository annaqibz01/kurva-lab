# Open-Source Default & Fallback Decision Tree Replacement Plan (`clean_v2`)

> **Status:** Partially Implemented (`main` @ `13f87c7`) — **M3** (`shadow_v2.rs`) and **M4** (`corner_features.rs`) implemented and active in `VectorGraphV2`; **M1** & **M2** (`classifier.rs`) intentionally deferred to separate external training repository.
> **Companion Spec:** [`docs/AI_MODEL_SPECIFICATIONS.md`](AI_MODEL_SPECIFICATIONS.md)
> **Licensing Context:** `kurva` uses a **dual license (`AGPLv3` / `Commercial`)**. This plan defines clean-room, open-source default & fallback classifiers/rules that share the exact same `clean_v2` feature extractors as future proprietary `.onnx` models.
> **Baseline Anchor:** `benchmarks/v1.1_baseline.tsv` is **frozen** (`100.0`) and must never be overwritten. Current `v2` anchor score: **`108.22`** (6/6 `PASS(IMPROVED)`, topology `100.0`).

### Implementation Status (`main` @ `13f87c7`)

| Model | Role | `VectorGraphV2` Active Implementation | Status |
| :--- | :--- | :--- | :---: |
| **M1** | Image Type & Quality Classifier | Legacy `classify_image_type_with_ext` (`classifier.rs`) | **Deferred** (will be replaced by trained model from separate repo) |
| **M2** | Palette Mode Selector | Legacy `classify_palette_mode` (`classifier.rs`) | **Deferred** (will be replaced by trained model from separate repo) |
| **M3** | Shadowing / Halo Segment Detector | [`shadow_v2.rs`](../crates/kurva-lab-segment/src/subpixel_segmenter/shadow_v2.rs) (`ShadowFeaturesV2`, `is_halo_segment_v2`) | **Done** (`4de6e60`; legacy `shadow.rs` isolated to `LegacyV1_1`) |
| **M4** | Contour Corner Puncturing Detector | [`corner_features.rs`](../crates/kurva-lab-geom/src/corner_features.rs) (`CornerFeaturesV2`, `is_sharp_corner_v2`) | **Done** (`4de6e60`; active in `edge_smoother/corners.rs`) |

---

## 1. Objectives & Strategic Boundaries

### 1.1 Why Build New Open-Source Fallback Trees?
1. **True differentiation from legacy:** Remove all 4 ported legacy decision trees (`0x36c95d2c0`, `0x36c95da40`, `0x36c985a90`, and `is_probably_shadowing_segment`) so the open-source release already reflects clean, original engineering rather than frozen C++ branch ports.
2. **Eliminate legacy defects:**
   - **M3 (`shadow.rs`):** Eliminates 5 dead always-zero branches (`f[0], f[1], f[5], f[22], f[41]`), 8 ignored populated features, non-symmetric aspect ratio `f[24]`, and the `1e100` sentinel in `f[39]`.
   - **M1 (`classifier.rs`):** Eliminates the `[0..255]` peak-byte float quirk, signed-sum kurtosis quirk, raw pixel-count splits (`f[9]`), inverted tag quality numbers (`"0|1|2"`), and the `.jpg`/`.webp` extension gap.
   - **M2 (`classifier.rs` + `palette_finder.rs`):** Eliminates mixed sRGB/simplex SSE scales and removes the last dependency on legacy BGRA `ColorHistogram` peaks (`f[36..37]`).
   - **M4 (`corners.rs` + `aa_init.rs`):** Deduplicates two identical 21-feature extractors and adds scale-normalized, curvature-consistent corner detection.
3. **Complete Oklab migration:** Once M1–M3 operate on `clean_v2`, legacy BGRA `ColorHistogram` can be retired from the active `v2` pipeline.
4. **Clean dual-license separation (`AGPLv3` / `Commercial`):**

| Artifact Layer | License Scope | Repository Location | Role |
| :--- | :--- | :--- | :--- |
| `clean_v2` Feature Extractors | Dual (`AGPLv3` / `Commercial`) | Open-source repo | Single source of truth for **both** fallback & ONNX |
| Open-source Rules / Shallow Trees | Dual (`AGPLv3` / `Commercial`) | Open-source repo | Default runtime & zero-dependency fallback |
| ONNX Loader & Schema Validator (`--features onnx`) | Dual (`AGPLv3` / `Commercial`) | Open-source repo | Loads optional external model artifacts safely |
| Proprietary Datasets, Sweep Pipelines & `.onnx` Weights | **Proprietary / Closed** | Separate private repo / build distribution | Commercial quality differentiator (never committed here) |

### 1.2 Clean-Room IP Provenance Rules
- Every new threshold, heuristic equation, and shallow decision tree in this plan must be derived from:
  1. first-principles geometry/color math (**M3**, **M4**), or
  2. an original, reproducible synthetic + permissively licensed dataset generator (**M1**, **M2**).
- Never copy, fit-to-mimic, or distill thresholds from the legacy decision trees (`classify_image_type_with_ext`, `classify_palette_mode`, `is_probably_shadowing_segment`, `is_probably_punctured_node`).
- Document the origin script, random seed, and feature schema version for every committed shallow tree.

### 1.3 Non-Goals
- Do **not** change `EngineMode::LegacyV1_1` parity behavior while migrating `v2` (keep legacy trees isolated behind `LegacyV1_1` or an opt-in Cargo feature `legacy-trees` for A/B benchmarking until final retirement).
- Do **not** prescribe or commit proprietary `.onnx` weights in this repository.
- Do **not** touch `benchmarks/v1.1_baseline.tsv`.

---

## 2. Target Architecture

### 2.1 Single Extractor, Dual Decision Backend

```mermaid
flowchart LR
    subgraph Input["Pipeline State (Oklab / Geometry)"]
        I1["Image + Edge + OverSeg (M1)"]
        I2["Oklab k=2..12 Palettes (M2)"]
        I3["SubPixel Segments + Neighbors (M3)"]
        I4["7/9-Node Contour Window (M4)"]
    end

    subgraph Extract["Shared clean_v2 Extractors (Zero Skew)"]
        E1["ImageFeaturesV2"]
        E2["PaletteFeaturesV2"]
        E3["ShadowFeaturesV2"]
        E4["CornerFeaturesV2"]
    end

    subgraph Backend["Decision Backend Selection"]
        OSS["Open-Source Default / Fallback<br/>(Rules for M3/M4, Shallow Trees for M1/M2)"]
        ONNX["Optional External ONNX<br/>(--features onnx, Proprietary Weights)"]
    end

    subgraph Safety["Runtime Safety Gate"]
        CHK["Finite check + Threshold/Clamp + Fallback on Error"]
    end

    I1 --> E1
    I2 --> E2
    I3 --> E3
    I4 --> E4

    E1 & E2 & E3 & E4 --> ONNX
    E1 & E2 & E3 & E4 --> OSS
    ONNX -->|"valid & finite"| CHK
    ONNX -.->|"missing / invalid / NaN"| OSS
    OSS --> CHK
```

### 2.2 Crate & Module Layout (Respecting Existing DAG)

Existing DAG: `kurva-lab-core` → `kurva-lab-color` / `kurva-lab-segment` / `kurva-lab-geom` → `kurva-lab-export` / `kurva-lab-engine` → `kurva-lab-parity` → `kurva-lab-cli`.

Proposed additions (minimal, cohesive modules per ISO/IEC 25010):

- `crates/kurva-lab-color/src/`:
  - `features_v2.rs` — `ImageFeaturesV2`, `PaletteFeaturesV2`, Oklab peak coverage helper (replaces `ColorHistogram` dependency for `v2`).
  - `fallback_v2.rs` — `classify_image_type_v2(&ImageFeaturesV2) -> ImageTypePred`, `classify_palette_mode_v2(&PaletteFeaturesV2) -> PaletteModePred`.
  - Keep legacy `classifier.rs` functions gated for `LegacyV1_1` / `A/B` comparison (`legacy-trees`).
- `crates/kurva-lab-segment/src/subpixel_segmenter/`:
  - `shadow_v2.rs` — `ShadowFeaturesV2`, `is_halo_segment_v2(&ShadowFeaturesV2) -> bool` (blend collinearity rule).
  - Keep legacy `is_probably_shadowing_segment` only for `LegacyV1_1` / A/B testing.
- `crates/kurva-lab-geom/src/`:
  - `corner_features.rs` — **single shared** `CornerFeaturesV2` extractor and `is_sharp_corner_v2(&CornerFeaturesV2) -> bool` used by **both** `edge_smoother/corners.rs` and `contour_smoother/aa_init.rs` (eliminates current duplication).
- `crates/kurva-lab-cli/src/commands/`:
  - `dump_features.rs` (optional dev/research command) — exports exact Rust-computed `clean_v2` feature vectors as JSONL/CSV for offline shallow-tree fitting and threshold sweeps (guarantees **zero train/serve skew**).

### 2.3 Feature-Flag & Mode Matrix

| Configuration | `LegacyV1_1` (`--engine v1`) | `VectorGraphV2` (`--engine v2`) |
| :--- | :--- | :--- |
| Default build (open source) | Uses frozen legacy trees (parity intact) | Uses **new `clean_v2` open-source rules & shallow trees** |
| `--features onnx` (no weights provided) | Uses frozen legacy trees | Falls back cleanly to **`clean_v2` open-source rules & shallow trees** |
| `--features onnx` (weights provided) | Uses frozen legacy trees | Uses ONNX model; falls back per-model to `clean_v2` on error/`NaN` |
| `--features legacy-trees` (internal A/B only) | Uses frozen legacy trees | Forces legacy trees on `v2` for side-by-side regression audits |

---

## 3. Shared `clean_v2` Feature Schemas (Frozen at `v2.0.0`)

All feature fields are `f32` when serialized to tensors (`f64` or `f32` internally as needed), strictly **finite** (`!is_nan() && !is_infinite()`), and use **explicit zero/bounded sentinels** (never `1e100` or `-inf`). All color operations reuse `kurva_lab_core::oklab` (`bgra_u8_to_oklaba_f32`, `bgra_f32_to_oklaba_f32`, `oklaba_dist_sq_f32`, `srgb_to_linear_f32`).

### 3.1 `CornerFeaturesV2` (M4 — Purely Geometric, 14 Features)

Given a 7-node contour window `wp[0..7]` (`wp[3]` is the candidate node):
- Edge vectors `e[i] = wp[i+1] - wp[i]`, lengths `l[i] = ||e[i]||_2` (`i ∈ 0..6`).
- Unit tangents `u[i] = e[i] / l[i]` if `l[i] > 1e-9`, else `(0, 0)`.
- **Signed** turning angles `theta[i] = atan2(cross(u[i], u[i+1]), dot(u[i], u[i+1])) ∈ [-π, π]` (`i ∈ 0..5`).
- Turning energies `a[i] = 2.0 - 2.0 * dot(u[i], u[i+1]) ∈ [0, 4]` (`i ∈ 0..5`).
- Canonical flank orientation (guarantees exact traversal-reversal symmetry):
  - If `a[1] <= a[3]`: `(s_out, s_in, o_in, o_out) = (a[0], a[1], a[3], a[4])`, signed `(ts_out, ts_in, tc, to_in, to_out) = (theta[0], theta[1], theta[2], theta[3], theta[4])`.
  - Else: reverse `(a[4], a[3], a[1], a[0])` and negate/reverse signed angles consistently.

| Idx | Name | Formula | Range | Invariance |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `a_center` | `a[2]` | `[0, 4]` | T, R, Rev |
| `1` | `a_flank_sum` | `a[0] + a[1] + a[3] + a[4]` | `[0, 16]` | T, R, Rev |
| `2` | `a_inner_sum` | `a[1] + a[3]` | `[0, 8]` | T, R, Rev |
| `3` | `a_outer_max` | `max(a[0], a[4])` | `[0, 4]` | T, R, Rev |
| `4` | `a_flank_max` | `max(a[0], a[1], a[3], a[4])` | `[0, 4]` | T, R, Rev |
| `5` | `a_flank_min` | `min(a[0], a[1], a[3], a[4])` | `[0, 4]` | T, R, Rev |
| `6` | `a_peak_margin` | `a[2] - max(a[0], a[1], a[3], a[4])` | `[-4, 4]` | T, R, Rev |
| `7` | `is_peak` | `1.0` if `a[2] >= max(a)` else `0.0` | `{0, 1}` | T, R, Rev |
| `8` | `chord2_energy` | `2 - 2*dot(norm(wp[3]-wp[1]), norm(wp[5]-wp[3]))` | `[0, 4]` | T, R, Rev |
| `9` | `chord3_energy` | `2 - 2*dot(norm(wp[3]-wp[0]), norm(wp[6]-wp[3]))` | `[0, 4]` | T, R, Rev |
| `10` | `apex_chord_ratio` | `dist(wp[3], line(wp[0], wp[6])) / max(1e-6, ||wp[6]-wp[0]||)` | `[0, 10]` (clamped) | T, R, S, Rev |
| `11` | `same_sign_inner` | `1.0` if `sign(theta[1]) == sign(theta[2]) && sign(theta[3]) == sign(theta[2])` else `0.0` | `{0, 1}` | T, R, S, Rev |
| `12` | `len_ratio_center` | `min(l[2], l[3]) / max(1e-6, max(l[2], l[3]))` | `[0, 1]` | T, R, S, Rev |
| `13` | `log_mean_len` | `ln(1 + mean(l[0..6]))` | `[0, ∞)` | T, R, Rev |

*(Legend: T = Translation, R = Rotation, S = Uniform Scale, Rev = Window Reversal.)*
*(Note: If any edge in the chord vectors has length `<= 1e-9`, its unit vector is `(0, 0)` and its chord energy defaults to `0.0` — never `NaN`.)*

### 3.2 `ShadowFeaturesV2` (M3 — Oklab + Linear-RGB Blend Collinearity, 18 Features)

Computed per segment `s` from its pixel set, boundary count, bounding box, and **weighted neighbor contact table** `(neighbor_id, shared_border_count)` gathered in a single 4-/8-connected pass.

| Idx | Name | Formula / Definition | Range |
| :---: | :--- | :--- | :---: |
| `0` | `log_num_pixels` | `ln(1 + s.num_pixels)` | `[0, ∞)` |
| `1` | `log_interior` | `ln(1 + s.interior_count)` | `[0, ∞)` |
| `2` | `area_frac` | `s.num_pixels / max(1, w * h)` | `[0, 1]` |
| `3` | `interior_bnd_ratio` | `s.interior_count / max(1, s.boundary_pixels.len())` | `[0, ∞)` |
| `4` | `sym_aspect` | `max(bw + 1, bh + 1) / max(1, min(bw + 1, bh + 1))` | `[1, ∞)` |
| `5` | `bbox_fill` | `s.num_pixels / max(1, (bw + 1) * (bh + 1))` | `(0, 1]` |
| `6` | `has_neighbors` | `1.0` if `valid_nb_count >= 1` else `0.0` | `{0, 1}` |
| `7` | `nb_count` | Count of distinct valid adjacent segments | `[0, ∞)` |
| `8` | `large_nb_count` | Count of neighbors with `interior_count >= 10` | `[0, ∞)` |
| `9` | `max_nb_area_ratio` | `max_nb_pixels / max(1, s.num_pixels)` (`0` if no nb) | `[0, ∞)` |
| `10` | `top2_contact_frac` | `(contact_1 + contact_2) / max(1, total_contact)` (`0` if `< 2` nbs) | `[0, 1]` |
| `11` | `top2_min_contact_frac` | `min(contact_1, contact_2) / max(1, total_contact)` (`0` if `< 2` nbs) | `[0, 0.5]` |
| `12` | `seg_alpha` | `s.mean_color_f[3]` | `[0, 1]` |
| `13` | `min_nb_de` | `min_nb ΔE_oklab(s, nb)` clamped to `[0, 2.0]` (`2.0` if no nb) | `[0, 2.0]` |
| `14` | `best_oklab_resid` | Min perpendicular Oklab distance from `C_s` to segment `[C_A, C_B]` over top-3 contact pairs `(A, B)` (`2.0` if `< 2` nbs) | `[0, 2.0]` |
| `15` | `best_oklab_t` | Projection parameter `t ∈ [0, 1]` on `[C_A, C_B]` at `best_oklab_resid` (`0` if `< 2` nbs) | `[0, 1]` |
| `16` | `best_oklab_span` | `ΔE_oklab(C_A, C_B)` for the winning pair (`0` if `< 2` nbs) | `[0, 2.0]` |
| `17` | `best_linrgb_resid` | Same perpendicular distance computed in **linear RGB + alpha** for top-3 contact pairs (`2.0` if `< 2` nbs) | `[0, 2.0]` |

*(Why both `best_oklab_resid` and `best_linrgb_resid`? Because real rasterizers blend anti-aliased edges in either linear RGB or sRGB/premultiplied alpha, while human visibility tracks Oklab ΔE. Checking `min(best_oklab_resid, best_linrgb_resid)` cleanly catches halos from both renderer types.)*

### 3.3 `ImageFeaturesV2` (M1 — Scale-Invariant Oklab + Edge Sharpness, 16 Features)

Computed once after `load_preset(9)` (`EP_CLASSIFY`), `EdgeImage::update`, Oklab `PaletteFinder`, and `run_over_segmentation`.

| Idx | Name | Formula / Definition | Range |
| :---: | :--- | :--- | :---: |
| `0` | `edge_rms_oklab` | RMS of 4-neighbor Oklab ΔE² sum across pixels | `[0, ∞)` |
| `1` | `lap_rms_oklab` | RMS of Oklab ΔE from 4-neighbor average | `[0, ∞)` |
| `2` | `edge_prof_wing` | `0.5 * (prof[0] + prof[4])` (5-tap Oklab `L` strong-edge profile; `0` if `w<6 \|\| h<6`) | `[0, 1]` |
| `3` | `edge_prof_shoulder` | `0.5 * (prof[1] + prof[3])` | `[0, 1]` |
| `4` | `edge_prof_center` | `prof[2]` (`~1.0` = sharp 1 px step, lower = AA/soft edge) | `[0, 1]` |
| `5` | `flat_pixel_ratio` | Fraction of pixels with `max_4nbr_ΔE < 0.005` | `[0, 1]` |
| `6` | `grad_smooth_ratio` | Fraction of pixels with `0.005 <= max_4nbr_ΔE < 0.06` | `[0, 1]` |
| `7` | `bnd_err_share` | `mean_bnd_de2 / (mean_bnd_de2 + mean_int_de2)` (`0` if denom `== 0`) | `[0, 1]` |
| `8` | `mean_bnd_de2` | Mean Oklab ΔE² residual vs assigned segment on 8-connected boundary | `[0, ∞)` |
| `9` | `mean_int_de2` | Mean Oklab ΔE² residual vs assigned segment on interior | `[0, ∞)` |
| `10` | `region_density` | `r_count / sqrt(n)` | `[0, ∞)` |
| `11` | `log_unique_colors` | `log10(unique_count + 1)` | `[0, ∞)` |
| `12` | `unique_ratio` | `unique_count / max(1, n)` | `[0, 1]` |
| `13` | `oklab_peak_residual` | Remaining weight fraction after masking top-12 Oklab histogram peaks | `[0, 1]` |
| `14` | `oklab_p95_residual` | 95th percentile Oklab ΔE of pixels to nearest palette center (`k=12`) | `[0, 2.0]` |
| `15` | `has_transparency` | Fraction of pixels with `alpha < 255` | `[0, 1]` |

*(Optional weak prior outside core 16 features for ONNX M1 only: `format_is_lossless`, `format_is_lossy`. The open-source fallback tree **ignores file extensions completely** so `.jpg`, `.jpeg`, `.png`, `.webp`, and in-memory buffers behave identically.)*

### 3.4 `PaletteFeaturesV2` (M2 — Resolution-Independent Oklab Elbow, 18 Summary + Per-k Curve)

Computed from `candidate_palettes[2..=12]` (already clustered in Oklab) with **consistent Oklab MSE per pixel** (`mse_k = oklab_sse_k / max(1, total_weight)`):

| Idx | Name | Formula / Definition | Range |
| :---: | :--- | :--- | :---: |
| `0` | `is_aa` | `1.0` if AA weighting active else `0.0` | `{0, 1}` |
| `1` | `log_unique_colors` | `log10(unique_count + 1)` | `[0, ∞)` |
| `2` | `unique_ratio` | `unique_count / max(1, n)` | `[0, 1]` |
| `3` | `oklab_peak_count` | Count of peaks in 16³ Oklab histogram (`rel_weight >= 0.002`) | `[0, 4096]` |
| `4` | `oklab_min_peak_frac` | Smallest peak's weight fraction (`0` if empty) | `[0, 1]` |
| `5` | `mse_k2` | `oklab_mse[2]` (per-pixel Oklab ΔE²) | `[0, ∞)` |
| `6` | `mse_k12` | `oklab_mse[12]` | `[0, ∞)` |
| `7` | `log_mse_ratio_2_12` | `log10((mse[2] + 1e-8) / (mse[12] + 1e-8))` | `[0, ∞)` |
| `8` | `p99_de_k12` | 99th percentile Oklab ΔE at `k=12` | `[0, 2.0]` |
| `9` | `best_elbow_k` | `k ∈ 3..=11` maximizing normalized 2nd derivative of `log10(mse + 1e-8)` | `{3..11}` |
| `10` | `best_elbow_strength` | Value of that normalized 2nd derivative | `[0, ∞)` |
| `11` | `k_at_de_thresh_02` | Smallest `k ∈ 2..=12` with `sqrt(mse[k]) <= 0.02` (`13` if none) | `{2..13}` |
| `12` | `k_at_de_thresh_04` | Smallest `k ∈ 2..=12` with `sqrt(mse[k]) <= 0.04` (`13` if none) | `{2..13}` |
| `13` | `min_cluster_frac_at_elbow` | Min weighted cluster share at `k = best_elbow_k` | `[0, 1]` |
| `14` | `min_pair_de_at_elbow` | Min pairwise inter-center Oklab ΔE at `k = best_elbow_k` | `[0, 2.0]` |
| `15` | `max_dup_free_k` | Largest `k ∈ 2..=12` where `min_pair_de[k] >= 0.035` AND `min_cluster_frac[k] >= 0.0015` | `{2..12}` |
| `16` | `mse_drop_at_dup_free` | `log10((mse[max_dup_free_k] + 1e-8) / (mse[12] + 1e-8))` | `[0, ∞)` |
| `17` | `exact_cover_k` | `unique_count` if `unique_count <= 12` else `0` (exact lossless palette shortcut!) | `{0, 2..12}` |

*(For the future ONNX M2 model, the full per-`k` arrays `mse[2..=12]`, `min_cluster_frac[2..=12]`, `min_pair_de[2..=12]`, and `p99_de[2..=12]` can be appended directly from the same `PaletteFeaturesV2` computation without extra passes.)*

---

## 4. Design of Each Open-Source Default / Fallback Classifier

### 4.1 M4 — Corner Puncturing Fallback (`is_sharp_corner_v2`)
**Approach:** **Pure deterministic geometric rule** (~20 lines of Rust, zero training data required, zero magic C++ constants, mathematically proven T/R/Rev-invariant).

**Candidate Baseline Rule (initial starting thresholds — calibrate in Phase 1):**
```rust
pub fn is_sharp_corner_v2(f: &CornerFeaturesV2) -> bool {
    // 1. Acute/sharp reversal or extreme kink (>= ~110 deg turn: a = 2 - 2 cos(110°) ≈ 2.68)
    //    always punctures even if neighboring nodes are slightly curved.
    if f.a_center >= 2.60 {
        return f.is_peak >= 0.5 || f.a_peak_margin >= -0.35;
    }

    // 2. Reject flat edges and gentle arcs (< ~38 deg turn: a ≈ 0.42)
    if f.a_center < 0.42 {
        return false;
    }

    // 3. Moderate-to-sharp corner candidate: must be a strict local curvature peak
    if f.is_peak < 0.5 || f.a_peak_margin < 0.12 {
        return false;
    }

    // 4. Reject smooth circular arcs & uniform curves:
    //    On a circle, turning energy is shared across flanks (a_flank_min is large)
    //    and a_center / a_flank_max stays near 1.0.
    let flank_quiet = f.a_flank_sum < 0.55 && f.a_flank_min < 0.08;
    let sharp_vs_flanks = f.a_center >= 1.8 * f.a_flank_max.max(0.05);

    // 5. Multi-scale chord confirmation: true corners keep strong turning energy
    //    at ±2/±3 chord scale and produce a clear triangular apex ratio.
    let chord_confirmed = f.chord2_energy >= 0.35 && f.chord3_energy >= 0.25 && f.apex_chord_ratio >= 0.12;

    // 6. Strong right-angle corner shortcut (e.g. small glyph serifs where flanks are short)
    let strong_right_angle = f.a_center >= 1.25 && f.a_flank_max < 0.45 && f.chord2_energy >= 0.70;

    strong_right_angle || (flank_quiet && sharp_vs_flanks && chord_confirmed)
}
```
**Why it works:**
- Exact `T/R/Rev` invariance guaranteed structurally because every term in `CornerFeaturesV2` is symmetric.
- Small circles (`r = 5..20 px`) have evenly distributed `a[0..5]` → rejected by `a_peak_margin` and `sharp_vs_flanks`.
- Tight serifs and 4-pixel-wide rectangles → caught by `strong_right_angle` or `a_center >= 2.60`.
- Degenerate zero-length segments → finite `0.0` tangents, never `NaN`.

**Calibration grid (Phase 1):** Sweep `a_center_min ∈ [0.30, 0.55]`, `a_peak_margin ∈ [0.05, 0.25]`, `flank_sum_max ∈ [0.35, 0.80]`, `chord2_min ∈ [0.25, 0.55]` on synthetic traced contours + `kurva-lab` benchmark fixtures.

---

### 4.2 M3 — Shadow / Halo Segment Fallback (`is_halo_segment_v2`)
**Approach:** **Pure deterministic color-collinearity + topology rule** (~25 lines of Rust, high-precision priority so thin strokes and accents are never deleted).

**Candidate Baseline Rule (initial starting thresholds — calibrate in Phase 2):**
```rust
pub fn is_halo_segment_v2(f: &ShadowFeaturesV2) -> bool {
    // 1. Must be a thin/small segment with at least 2 distinct adjacent regions
    if f.has_neighbors < 0.5 || f.nb_count < 2.0 {
        return false;
    }
    if f.area_frac > 0.04 || f.interior_bnd_ratio > 0.35 {
        return false;
    }

    // 2. Must primarily sit between two dominant neighbors (not an isolated dot/tip)
    if f.large_nb_count < 2.0 || f.top2_contact_frac < 0.70 || f.top2_min_contact_frac < 0.20 {
        return false;
    }

    // 3. The two dominant neighbors must have meaningful visual contrast (not flat noise)
    if f.best_oklab_span < 0.08 {
        return false;
    }

    // 4. Strict convex blend collinearity:
    //    Exclude near-endpoints (t too close to 0 or 1 means it's just a noisy shade of A or B)
    if f.best_oklab_t < 0.08 || f.best_oklab_t > 0.92 {
        return false;
    }

    // Accept if color sits very close to EITHER the Oklab OR linear-RGB blend line
    let min_resid = f.best_oklab_resid.min(f.best_linrgb_resid);
    let rel_resid = min_resid / f.best_oklab_span.max(1e-6);

    min_resid <= 0.030 && rel_resid <= 0.16
}
```
**Why it is strictly safer & cleaner than legacy `shadow.rs`:**
- Zero dead branches (`f[0], f[1], f[5], f[22], f[41]` gone).
- Zero `1e100` sentinel risk.
- A thin 1 px **black outline** between white and red has high `min_resid` (not collinear between white and red!) → **preserved**.
- A tiny **eye glint** inside one neighbor has `nb_count == 1` → **preserved**.
- A legitimate **large dark shadow** has `interior_bnd_ratio > 0.35` → **preserved**.
- An actual **AA halo** between dark blue and white sits right on `[C_blue, C_white]` with `t ∈ [0.1, 0.9]`, `rel_resid <= 0.16`, and touches both dominant regions → **flagged and dissolved**.

**Important safety check:** Ensure alpha-blended edges (`seg_alpha < 0.98`) against transparent backgrounds are tested explicitly; if `seg_alpha` drops significantly below both dominant neighbors, either compare premultiplied RGBA or skip flagging semi-transparent fills when `best_oklab_span` is driven solely by alpha.

---

### 4.3 M1 — Image Type & Quality Fallback (`classify_image_type_v2`)
**Approach:** **Clean-room shallow decision tree (`max_depth = 5`, `min_samples_leaf >= 10`)** trained on an original synthetic + permissively licensed dataset using **`ImageFeaturesV2`**, exported directly as clean, commented Rust `if/else` statements.

**Canonical Output:** Directly returns `(ImageCategory, DetailLevel)` matching `preset_code ∈ 0..=8` (eliminates legacy inverted `"0|1|2"` string tags!).

**Structural Safeguards (enforced before/after tree):**
1. Tiny-image guard (`n <= 64`, i.e., `<= 8×8`): if `unique_count <= 8`, default to `(Logo, High)`; else `(LogoAa, Medium)`.
2. Pure solid-color image (`unique_count == 1`): return `(Logo, Low)` deterministically.
3. No file-extension dependency: `.jpg`, `.jpeg`, `.png`, `.webp`, and `""` always yield identical decisions for identical pixel buffers.
4. High-level semantic sanity checks (verified by unit tests):
   - Sharp 2–12 color raster (`edge_prof_center >= 0.90`, `flat_pixel_ratio >= 0.85`, `grad_smooth_ratio <= 0.02`, `oklab_peak_residual <= 0.01`) → **`Logo`**.
   - High-color smooth gradient/photo (`log_unique_colors >= 3.2`, `flat_pixel_ratio <= 0.45`, `oklab_p95_residual >= 0.04`) → **`Photo`**.
   - Crisp flat interiors with soft 1–2 px transition fringes (`flat_pixel_ratio >= 0.55`, `edge_prof_center < 0.90`, `oklab_peak_residual <= 0.12`) → **`LogoAa`**.

**Initial hand-crafted bootstrap rule (used in Phase 3 before shallow-tree training finishes, then replaced by the fitted `max_depth=5` tree):**
- Enables immediate end-to-end testing of `ImageFeaturesV2` in Rust before running the offline tree fit.

---

### 4.4 M2 — Palette Mode Fallback (`classify_palette_mode_v2`)
**Approach:** **Clean-room hard guards + shallow decision tree (`max_depth = 5`, `min_samples_leaf >= 10`)** over **`PaletteFeaturesV2`**, returning `(use_fixed_palette: bool, palette_num_colors: usize)`.

**Hard Structural Guards (run before the shallow tree):**
1. **Exact lossless shortcut:** If `exact_cover_k ∈ 2..=12` (the image literally has `<= 12` distinct RGBA colors) and `unique_count >= 2`: return `(true, unique_count)` (fixed exact palette — zero color loss!).
2. **Photo safety guard:** If `is_aa` is true AND `k_at_de_thresh_04 == 13` (even 12 colors still leave mean Oklab ΔE `> 0.04`) AND `log_unique_colors >= 3.5`: return `(false, 12)` (`"13"` unlimited — prevents banding on photos).
3. **Never exceed unique colors:** Any fixed prediction `k` is clamped to `k.min(unique_count.max(2))`.
4. **Degenerate cluster rejection:** Never select a fixed `k` where `min_pair_de[k] < 0.015` (duplicate clusters) unless `exact_cover_k == k`; step down to `max_dup_free_k` or fall back to unlimited `(false, 12)`.

**Shallow Tree Decision:** Distinguishes:
- **Flat / AA multi-color logo (`k = 2..=12`):** strong elbow (`best_elbow_strength` high), sharp drop from `k-1` to `k`, flat plateau after `k`, small `p99_de_k12`, clean `oklab_peak_count`.
- **Gradient / illustration / photo (`unlimited`):** gradual concave error curve with no sharp elbow, high `p99_de_k12`, high `mse_drop_at_dup_free`, high `oklab_peak_count`.

**Retirement bonus:** When `PaletteFeaturesV2` replaces legacy `compute_palette_features`, `PaletteFinder::find_peaks` no longer needs `ColorHistogram` (BGRA)!

---

## 5. Clean-Room Training & Calibration Workflow (Open Source)

To guarantee **zero train/serve skew** and **100% clean IP**:

1. **Synthetic Dataset Generator (small Python/Rust script under `tools/` or separate dev script):**
   - **M4 data:** Parametric SVG primitives (polygons `15°..165°`, stars, rounded rects `r=1..50px`, circles/ellipses `r=3..200px`, S-curves, serif/sans-serif outlines) rasterized with & without AA + mild JPEG noise, then traced & Phase-0-smoothed through `kurva-lab`.
   - **M3 data:** Overlapping shapes, 1–2 px thin strokes, dots/glints, curved diagonal high-contrast seams, real drop shadows, alpha-blended edges (rendered with both sRGB and linear-RGB AA).
   - **M1 & M2 data:** Clean SVG logos (`K=2..12`), AA logos/icons, tiny icons (`16×16..64×64`), transparent PNGs, JPEG-recompressed logos (`Q=55..95`), smooth multi-stop gradients, procedural textures/Perlin noise, plus curated CC0/public-domain natural photos (with provenance manifest recorded in repo).
   - **Strict group splits:** Split train/val/test by source asset/scene ID (never leak resized/recompressed copies across splits).
2. **Feature Extraction via Rust (`kurva-lab dump-features`):**
   - All features exported directly from `kurva-lab`'s actual `clean_v2` Rust extractors (zero re-implementation bugs in Python).
3. **Fitting Shallow Trees (M1 & M2):**
   - Constrain strictly to `max_depth ∈ {4, 5, 6}`, `min_samples_leaf >= 10`, minimal cost-complexity pruning (`ccp_alpha`), deterministic seed, and class-weighted loss (high penalty on `Logo ↔ Photo` confusion for M1, high penalty on `false-fixed` for photos in M2).
   - Export fitted tree as readable, formatted Rust `if/else` functions with inline comments stating feature names, dataset version, seed, and validation metrics.
   - Do **not** commit large binary datasets or raw scraped images to the repo; commit only the generator script, metadata manifest, and resulting clean Rust tree.

---

## 6. Phased Execution Roadmap & Tolerance Policy

Execute **one phase at a time** on a dedicated feature branch (e.g., `feat/clean-v2-m4`, `feat/clean-v2-m3`, etc.), merging `--no-ff` to `main` only after its exit gates pass.

### Phase 0 — Schema Freeze & A/B Comparison Harness
- **Tasks:**
  - Add optional `legacy-trees` Cargo feature flag so `v2` can switch cleanly between `clean_v2` fallback trees and legacy trees for apples-to-apples benchmarking.
  - Keep `EngineMode::LegacyV1_1` untouched on legacy trees.
  - (Optional) Add `kurva-lab dump-features` CLI subcommand for M1–M4.
- **Exit Gate:** `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `kurva-lab score --engine v2` still exactly `108.48`.

### Phase 1 — M4: `CornerFeaturesV2` + Geometric Rule (Lowest Risk, First Win)
- **Tasks:**
  - Add `crates/kurva-lab-geom/src/corner_features.rs` with `CornerFeaturesV2` + `is_sharp_corner_v2`.
  - Wire both `edge_smoother/corners.rs` and `contour_smoother/aa_init.rs` (for `v2`) to this single shared module.
  - Add unit tests: translation invariance, 45°/90° rotation invariance, reversal invariance (`wp[0..7]` vs `wp[6..0]`), zero-length edges, circles rejected, 90°/45° corners accepted.
  - Calibrate thresholds against synthetic traced contours + `kurva-lab` benchmark fixtures.
- **Exit Gate:**
  - Hard topology gate: `100.0` (`0` errors).
  - Visual score: `>= 108.48` (tolerance below for plateau: at most `-0.05` on a single fixture only if aggregate score improves and `logo_sharp` does not drop).
  - Symmetry unit test diff `<= 1e-6`.
  - `smooth` stage latency regression `<= 2%`.

### Phase 2 — M3: `ShadowFeaturesV2` + Blend Collinearity Rule (Biggest Bug Fix)
- **Tasks:**
  - Add `crates/kurva-lab-segment/src/subpixel_segmenter/shadow_v2.rs` with weighted neighbor contact gathering, Oklab & linear-RGB collinearity, and `is_halo_segment_v2`.
  - Wire `flag_shadow_segments` on `v2` to `shadow_v2.rs`.
  - Add unit tests: pure AA halo flagged, 1 px black outline between red+white preserved, isolated dot preserved, large dark shadow preserved, no-neighbor segment returns finite safe output (no `1e100`), semi-transparent edge handled safely.
  - Calibrate `min_resid` / `rel_resid` / `interior_bnd_ratio` thresholds (bias toward high precision!).
- **Exit Gate:**
  - Hard topology gate: `100.0` (`0` errors).
  - Visual score: `>= 108.48` (special watch on `logo_aa` and `transparent_flat`).
  - Thin-stroke preservation test: `100%` of synthetic thin-stroke cases preserved.
  - `subpixel` stage latency overhead `<= 5 ms` on `synth_aa_1024`.

### Phase 3 — M1: `ImageFeaturesV2` + Clean-Room Shallow Tree
- **Tasks:**
  - Add `ImageFeaturesV2` to `crates/kurva-lab-color/src/features_v2.rs` and `classify_image_type_v2` to `fallback_v2.rs`.
  - Build clean-room synthetic dataset + CC0 photo set; dump features via `kurva-lab dump-features`; fit & prune `max_depth=5` tree; export readable Rust `if/else`.
  - Wire `VectorEngine::classify` (for `v2`) to `classify_image_type_v2`.
  - Add unit tests: `ext = ""` == `".jpg"` == `".jpeg"` == `".png"`, tiny `4×4` & solid-color images, horizontal/vertical flip invariance, clean logo vs AA logo vs gradient/photo.
- **Exit Gate:**
  - Hard topology gate: `100.0` (`0` errors).
  - Category accuracy on held-out synthetic/CC0 test set: `>= 93%` (open-source shallow tree tier; commercial ONNX target is `>= 95%`), `Logo ↔ Photo` confusion `<= 2%`.
  - `kurva-lab score --engine v2`: `>= 108.48`.
  - Real-world smoke check on `14430370.jpg` classifies as `Photo` (no banding regression).

### Phase 4 — M2: `PaletteFeaturesV2` + Clean-Room Shallow Tree
- **Tasks:**
  - Add `PaletteFeaturesV2` (with consistent Oklab MSE per pixel + 16³ Oklab histogram peaks) to `features_v2.rs`.
  - Add hard structural guards + fitted `max_depth=5` tree `classify_palette_mode_v2` to `fallback_v2.rs`.
  - Wire `VectorEngine::classify` and `PaletteFinder::execute` (for `v2`) to `classify_palette_mode_v2`.
  - Add unit tests: exact 2–12 color logos recover exact `k`, small `0.5%` accent logo preserves accent, photo/gradient chooses `"13"` (unlimited), `k <= unique_count` invariant, scale invariance (`64px` vs `512px`).
- **Exit Gate:**
  - Hard topology gate: `100.0` (`0` errors).
  - `false-fixed` rate on held-out photos/gradients: `<= 3%` (commercial ONNX target `<= 2%`).
  - Exact `k` match on clean logos: `>= 85%` (commercial ONNX target `>= 90%`).
  - `kurva-lab score --engine v2`: `>= 108.48`.
  - `14430370.jpg` remains unlimited (`"13"`) with PSNR/SSIM/ΔE matching or beating anchor (`35.33 dB` med / `36.32 dB` high).

### Phase 5 — Final Cleanup, BGRA Histogram Retirement & Audit
- **Tasks:**
  - Confirm `ColorHistogram` (BGRA) is no longer referenced anywhere in the `v2` execution path (keep only under `LegacyV1_1` parity or `legacy-trees` if still needed).
  - Run full verification suite (`cargo clippy`, `cargo test`, `score`, `profile`, determinism SHA-256 across `T=1`, `T=2`, default threads).
  - Verify dual-license hygiene: no proprietary weights, no unattributed assets, clean provenance notes in doc comments.

### Loop / Plateau Tolerance Policy
- **Hard gates (never relaxed):** topology `100.0` (`0` errors), strict determinism (`T=1 == T=2 == default`), zero `NaN`/`Inf`/panic, zero `clippy -D warnings` issues.
- **Soft metric plateau rule:** For any phase, allow at most **3 focused tuning iterations**. If a secondary target plateaus (e.g., `exact-k` at `83%` instead of `85%`, or a single fixture swings `-0.05 dB` while overall `v2` score stays `>= 108.48` and real-world visuals improve), stop looping, document the exact gap as an explicit opportunity for the commercial `.onnx` model, and move forward cleanly.

---

## 7. Verification Matrix & Standard Commands

Every phase must pass these commands before merging to `main`:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./target/release/kurva-lab score --baseline benchmarks/v1.1_baseline.tsv --engine v2
./target/release/kurva-lab profile --engine v2
```

**Determinism check (run on `14430370.jpg` or high-res AA fixture):**
```bash
RAYON_NUM_THREADS=1 ./target/release/kurva-lab run <img.jpg> /tmp/out_t1.svg auto --engine v2
RAYON_NUM_THREADS=2 ./target/release/kurva-lab run <img.jpg> /tmp/out_t2.svg auto --engine v2
./target/release/kurva-lab run <img.jpg> /tmp/out_td.svg auto --engine v2
sha256sum /tmp/out_t1.svg /tmp/out_t2.svg /tmp/out_td.svg
```
All 3 SHA-256 digests must be **identical**.

---

## 8. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
| :--- | :---: | :---: | :--- |
| **M3 dissolves real thin strokes / highlights** | Medium | High | Enforce strict `top2_contact_frac >= 0.70`, `interior_bnd_ratio <= 0.35`, and collinearity relative residual `<= 0.16`; add dedicated thin-stroke regression tests. |
| **M2 chooses fixed `k` on a photo (severe banding)** | Medium | High | Hard photo safety guard (`k_at_de_thresh_04 == 13 && log_unique_colors >= 3.5 → unlimited`); weight `false-fixed` heavily during tree fitting. |
| **M4 polygonizes small circles / rounded corners** | Medium | Medium | Combine local peak margin, flank quietness, `sharp_vs_flanks` ratio, and multi-scale chord confirmation; test on `r=3..200px` circles. |
| **Train/serve feature skew** | High if ad-hoc | High | Always dump training features directly from Rust via `kurva-lab dump-features`, never re-implement `clean_v2` in Python. |
| **Latency overhead in M3 collinearity / M1 Oklab stats** | Low–Med | Medium | Restrict M3 collinearity checks to top-3 contact neighbors; preconvert pixels to Oklab once and reuse across `PaletteFinder` and `ImageFeaturesV2`. |
| **Over-fitting shallow trees to 6 benchmark fixtures** | High if careless | High | Train exclusively on separate synthetic/CC0 datasets; treat the 6 repo benchmark fixtures strictly as **unseen holdout evaluation**. |
| **Dual-license contamination** | Low | High | Keep zero proprietary weights/datasets in repo; record synthetic/CC0 provenance; never distill from legacy trees. |

---

## 9. Definition of Done

- [ ] All 4 `clean_v2` feature extractors implemented, documented, and frozen at schema version `2.0.0`.
- [ ] All 4 open-source default/fallback classifiers implemented cleanly in Rust (zero legacy branch ports in `v2`).
- [ ] `Edge/Corner` feature duplication between `corners.rs` and `aa_init.rs` eliminated for `v2`.
- [ ] Legacy BGRA `ColorHistogram` removed from the active `v2` execution path.
- [ ] Hard topology gate `100.0`, `v2` score `>= 108.48` vs frozen `benchmarks/v1.1_baseline.tsv`.
- [ ] Determinism verified (`T=1 == T=2 == default` SHA-256).
- [ ] Open-source `clean_v2` contract matches [`docs/AI_MODEL_SPECIFICATIONS.md`](AI_MODEL_SPECIFICATIONS.md) so external `.onnx` models plug in seamlessly behind `--features onnx`.
