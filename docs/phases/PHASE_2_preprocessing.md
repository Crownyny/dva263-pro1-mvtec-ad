# Phase 2 — Preprocessing (P0: correctness & leakage)

- **Status:** 🟢 P0 done · P1–P4 pending
- **Branch:** `feat/preprocessing` (stacked on `docs/phase2-plan`)
- **Plan:** `docs/plans/PHASE_2_preprocessing_plan.md`

## 1. What was done (P0)

- `src/splits.py` — deterministic, disjoint normal-only train/val split (`train_val_indices`).
- `src/thresholds.py` — leakage-free threshold from **normal-only validation** (`percentile_threshold`) plus `f1_at_threshold`, `balanced_accuracy_at_threshold`, `oracle_f1` (to quantify threshold optimism).
- `src/dataset.py` (backward-compatible additions):
  - `indices` to restrict a split (for train/val partitioning),
  - `augmentation_policy` (`global` default, `per_type` opt-in: objects keep orientation — no 90/270 rotations, no vertical flip),
  - `letterbox_fill` (padding choice for the sweep),
  - `validate_integrity()` (image readability + test-mask coverage; explicit, not run on every load).
- `scripts/run_preprocessing_sweep.py` — config × category × seed sweep; dev/heldout/all; validation-thresholded metrics; JSON per run with **config hash + git commit**.
- `scripts/analyze_preprocessing.py` — aggregates runs into mean/std per config (JSON + CSV), ranks by a chosen metric.
- `configs/default.json` — added `val_ratio`, `threshold_percentile`, `augmentation_policy` (behavior-preserving defaults).
- `tests/test_splits.py`, `tests/test_thresholds.py`.

## 2. Verification

| Check | Result |
|---|---|
| `py_compile scripts/ src/ tests/` | OK |
| `pytest tests/` | **13 passed** |
| Regression (defaults preserved): classic `carpet` | **AUROC 0.7829, F1 0.8842, 26.9 MB** — exact match |
| Regression (defaults preserved): deep `carpet` | **AUROC 0.9992, F1 0.9944, 1286.2 MB** — exact match |
| Sweep smoke (`carpet`, classic, 1 seed, per_type) | runs; **AUROC 0.7568**, F1 operational 0.7417 vs oracle 0.8725 (shows threshold optimism) |
| `analyze_preprocessing` | summary JSON/CSV written |

> The sweep AUROC (0.7568) is lower than the full-train regression (0.7829) because 20% of normals are held out for validation — expected and honest.

## 3. Considerations / decisions

- **Backward compatibility:** new dataset parameters default to the previous behaviour (`indices=None`, `augmentation_policy="global"`, `letterbox_fill=0`); hence the exact regression.
- **Defaults not changed yet:** `augment_profile` stays `industrial` and policy stays `global`; the sweep explores `standard`/`none` and `per_type` explicitly. Choosing a new default is a **P4** decision (synthesis), not P0 — this avoids confounding and preserves the regression gate.
- **No test tuning:** thresholds come from normal-only validation; test labels are used only for final metrics. `oracle_f1` is reported only to quantify optimism.
- **Dev/held-out categories frozen** in the plan: dev = `carpet, leather, bottle, metal_nut`; held-out = the other 11.

## 3b. P1-A — dev screen (preliminary, classic)

Setup: `carpet` + `bottle`, seed 42, classic 112-D + StandardScaler + kNN, 7 configs (224 unless noted). *Screen only — not conclusive.*

| Config | AUROC (mean) | AUPRO (mean) | carpet AUROC | bottle AUROC |
|---|---|---|---|---|
| **standard + global** | **0.9159** ±0.081 | **0.8590** | 0.8351 | 0.9968 |
| none + global | 0.8792 ±0.118 | 0.8390 | 0.7608 | 0.9976 |
| industrial + clahe | 0.8838 ±0.081 | 0.8349 | 0.8034 | 0.9643 |
| industrial + global (baseline) | 0.8693 ±0.113 | 0.8347 | 0.7568 | 0.9817 |
| industrial + per_type | 0.8725 ±0.116 | 0.8320 | 0.7568 | 0.9881 |
| industrial + clahe + unsharp | 0.8050 ±0.010 | 0.8064 | 0.7949 | 0.8151 |
| industrial + res 384 | 0.8776 ±0.083 | 0.7901 | 0.7949 | 0.9603 |

Findings (preliminary):
- **`standard` profile dominates** `industrial` on both AUROC and AUPRO (clean benchmark) → strong signal to make `standard` the default (P4 decision).
- **Aggressive restoration (`clahe+unsharp`) breaks `bottle`** (AUROC 0.815, operational F1 0.25) → not viable.
- **CLAHE alone** helps `carpet` but hurts `bottle` (mixed, ~neutral AUPRO).
- **Resolution 384 under `industrial`** gives no AUROC gain and worse AUPRO → deprioritised (also confounded: resolution only tested under `industrial`).
- **`per_type`** leaves texture unchanged and slightly improves the object category → weakly positive.
- **Threshold optimism is real:** e.g. `standard`/`carpet` operational F1 0.69 vs oracle F1 0.89 → validation-percentile thresholds are conservative; AUROC/AUPRO remain primary.

Caveats: 1 seed, 2 categories, classic only, large std across 2 cats. P1-B confirms with 4 dev categories × 3 seeds.

## 3c. Experiments tried & discarded (P1-A)

Every tryout is logged (rule: `docs/PROJECT_STANDARDS.md` → Documentation of all processes). Negative/discarded results are kept and will feed the report's Evaluation/Discussion.

| Experiment | Scope | AUROC / AUPRO (mean) | Decision | Why |
|---|---|---|---|---|
| `standard` profile | carpet,bottle · seed42 | 0.9159 / 0.8590 | **keep → confirming** | best clean detection + localization |
| `none` profile | same | 0.8792 / 0.8390 | keep as clean baseline | simple, competitive |
| `industrial` profile | same | 0.8693 / 0.8347 | keep as robustness baseline | lower clean quality |
| `per_type` policy (under `industrial`) | same | 0.8725 / 0.8320 | keep → test under `standard` | weakly positive on objects |
| `clahe` (under `industrial`) | same | 0.8838 / 0.8349 | needs test under `standard` + corrupted test | mixed: helps carpet, hurts bottle |
| `clahe` + `unsharp` | same | 0.8050 / 0.8064 | **discard for clean benchmark; re-check under corrupted test (P3)** | breaks bottle (operational F1 0.25); may help degraded/matte surfaces |
| resolution 384 (under `industrial`) | same | 0.8776 / 0.7901 | **discard for clean classic benchmark; revisit with adapted patch size / deep (P3)** | no AUROC gain, worse AUPRO, costly; confounded with profile and patch size |
| calibration: test-optimal F1 | any | oracle F1 ≫ operational F1 | **discard as headline** | leaks test labels; report only to quantify optimism |

## 3d. External validity — clean vs corrupted, and real-world conditions

A config that is worse on the **clean** benchmark is not necessarily useless: several of our tests model **real acquisition conditions in industrial plants**. Before a permanent discard, finalists must be evaluated on a **corrupted test set** (RQ2). Decision labels distinguish "discard for the clean benchmark" from "discard altogether".

| Test / configuration | Real acquisition condition | Why "bad on clean" can still be real |
|---|---|---|
| `industrial` (blur, noise, perspective, glare, vignetting, color cast, shadows, JPEG) | Conveyor vibration, focus drift, tilted mount, uneven lighting, reflections, dirt, compression | Widens the normal manifold → lower clean AUROC but higher robustness (e.g. perspective 0.57→0.98 in `docs/PLAN.md`) |
| `standard` / `none` | Well-controlled cell (fixed camera, stable light) | If deployment is clean, heavy augmentation "hurts" a case that does not occur |
| `clahe` | Low contrast / poor illumination | Helps matte textures, hurts reflective/transparent objects (bottle) |
| `clahe` + `unsharp` | Shiny / transparent parts | Sharpening amplifies highlights/noise and can erase defect cues (real for glass/polished metal) |
| strong `denoise` | Sensor noise | May erase fine / sub-millimetre defects |
| resolution 384 | Small defects needing detail | "Bad" result is a confound of the classic 28-px patch, not a universal truth; revisit with adapted patch size / deep features |
| perspective / tilt | Mis-mounted camera | Real and frequent failure mode → justifies geometric robustness |
| JPEG | Camera compression | Usually benign (≈1.0 in `docs/PLAN.md`) → safe to drop as a factor |
| shadows / glare | Lighting occlusion / reflection | Real false-positive sources at borders / specular surfaces |

**Policy:** decisions are made on **clean + corrupted** evidence; "discard for clean benchmark" ≠ "discard for deployment". A config that is bad on clean but good under degradation is a **real trade-off**, logged as such.

## 3e. P1-B — dev confirmation (4 dev cats × 3 seeds, classic)

Setup: `carpet, leather, bottle, metal_nut` × seeds 42/43/44, classic 112-D + StandardScaler + kNN, 224 px. Per-category mean ± std over 3 seeds; aggregate (n=12) from `summary.json`.

| Category | standard+global AUROC / AUPRO | standard+per_type AUROC / AUPRO | industrial+global AUROC / AUPRO |
|---|---|---|---|
| carpet | 0.8300±0.004 / 0.7902 | 0.8300±0.004 / 0.7902 | 0.7896±0.025 / 0.7554 |
| leather | 0.9638±0.005 / 0.9291 | 0.9638±0.005 / 0.9291 | 0.9370±0.003 / 0.9082 |
| bottle | 0.9971±0.000 / 0.9269 | 0.9955±0.002 / 0.9289 | 0.9865±0.004 / 0.9134 |
| **metal_nut** | 0.6585±0.033 / 0.5430 | **0.8143±0.022 / 0.5957** | **0.3985±0.056 / 0.3628** |
| **aggregate** | 0.8623±0.134 / 0.7973 | **0.9009±0.081 / 0.8110** | 0.7779±0.233 / 0.7349 |

Findings:
- **`standard` + `per_type` wins** aggregate AUROC and AUPRO with the **lowest variance**. The gain is essentially all on **`metal_nut`** (object): AUROC 0.659→0.814, AUPRO 0.543→0.596. Textures are unchanged (per-type = global for textures); `bottle` loses ~0.0016 AUROC but gains AUPRO.
- **`industrial` is catastrophic on `metal_nut`** (AUROC 0.399, operational F1 0.007) and worse on every category → it is a **robustness** profile, **not** a clean-benchmark default.
- **`metal_nut` is the hardest category** for classic features; its **operational F1 (0.549) is far below oracle F1 (0.902)** → the validation-percentile threshold is too conservative; **calibrate the percentile** (e.g. 95/97/99) on dev.

Decisions (provisional, pending held-out + corrupted test):
- `standard+per_type` → **candidate default** for the clean benchmark.
- `industrial+global` → **discard for clean benchmark**; keep as robustness baseline (RQ2).
- **new factor:** validation threshold percentile (95/97/99) → P1-C.

## 3f. P3 — clean vs corrupted (preliminary: classic, seed 42, 3 cats)

Corruptions applied to the test set (non-geometric, masks valid): `gaussian_blur`, `gaussian_noise`, `brightness` at severity 0.3/0.6. Metrics: AUROC / AUPRO. `standard+per_type` vs `industrial+global`.

| Category | Config | clean | blur@0.6 | noise@0.6 | brightness@0.6 |
|---|---|---|---|---|---|
| bottle | standard+per_type | 0.993 / 0.929 | 0.703 / 0.458 | 0.910 / 0.625 | 0.983 / 0.925 |
| bottle | industrial+global | 0.982 / 0.917 | **0.989 / 0.900** | 0.891 / 0.511 | 0.972 / 0.907 |
| carpet | standard+per_type | 0.835 / 0.791 | 0.727 / 0.403 | 0.852 / 0.805 | 0.845 / 0.761 |
| carpet | industrial+global | 0.757 / 0.753 | 0.715 / 0.362 | 0.722 / 0.746 | 0.793 / 0.706 |
| metal_nut | standard+per_type | 0.784 / 0.594 | 0.568 / 0.243 | 0.404 / 0.031 | 0.698 / 0.533 |
| metal_nut | industrial+global | 0.470 / 0.369 | **0.770 / 0.426** | 0.405 / 0.334 | 0.346 / 0.306 |

Findings (preliminary):
- **Robustness benefit of `industrial` is category-specific, not universal:** it recovers strongly under blur for objects (`bottle` 0.703→0.989; `metal_nut` 0.568→0.770 AUROC) but does **not** help textures (`carpet`). So "industrial is bad on clean but robust" is **partially real** and must be reported per category.
- **Sensor noise (`gaussian_noise`) is the most damaging for localization**: AUPRO collapses (bottle 0.51–0.63; `metal_nut` **0.03** at 0.6) → classic features are noise-sensitive; real risk with cheap sensors.
- **Brightness changes are mild** (most robust).
- **Severe blur** hurts localization everywhere (carpet AUPRO 0.79→0.40; bottle 0.93→0.46).
- The clean winner (`standard+per_type`) is **not uniformly robust**; the clean-vs-corrupted trade-off is real and must be shown explicitly.

Caveats: 1 seed, 3 categories, 3 corruptions, classic only; severity mapping heuristic. Not conclusive.

## 3g. P1-C — threshold-percentile calibration (dev, classic, 4 cats × 3 seeds)

Thresholds chosen on **normal-only validation** at percentiles {90, 95, 97, 99}; metrics on test. Aggregate over 12 runs (`standard+per_type`).

| Percentile | F1 operational (mean±std) | Balanced accuracy | metal_nut F1 | carpet F1 | bottle F1 |
|---|---|---|---|---|---|
| 90 | **0.850** ±0.084 | 0.718 | **0.732** | 0.834 | 0.959 |
| **95** | **0.850** ±0.103 | 0.772 | 0.706 | 0.825 | **0.979** |
| 97 | 0.838 ±0.125 | 0.794 | 0.652 | 0.812 | 0.981 |
| 99 | 0.796 ±0.180 | **0.798** | 0.549 | 0.738 | 0.973 |

Findings:
- **F1 peaks at 90/95**; the 99th percentile is too conservative (lower recall, much higher variance), especially on `metal_nut` (F1 0.549 vs 0.732).
- **Balanced accuracy increases with the percentile** (fewer false positives) while recall drops → F1 and balanced accuracy disagree; the choice encodes the **cost of FP vs FN**.
- **Decision (provisional): default `threshold_percentile = 95`** — same mean F1 as 90, higher balanced accuracy (0.772 vs 0.718), better `bottle` (0.979). `90` is the *recall-first* alternative; `99` is rejected (too conservative). Confirm on held-out (P2) and with deep features.

## 4. Future work (P1–P4, how)

- **P1 — dev OFAT sweep:** factor levels (resolution 224/384/512, geometry, padding fill, profile none/standard/industrial, policy global/per_type, restoration none/CLAHE/unsharp/combos) × dev categories × ≥3 seeds. *How:* `run_preprocessing_sweep` per factor. *Gate:* mean±std + detector-stability.
- **P2 — held-out confirmation:** shortlist ≤3 configs, freeze, run on 11 held-out categories. *Gate:* one-shot confirmation (no re-tuning).
- **P3 — interactions & robustness:** `resolution × geometry`, `profile × policy`; clean vs corrupted test. *Gate:* stability under corruption.
- **P4 — synthesis:** full-15 descriptive table for the chosen config; decide new defaults; phase doc + report section.
- **Analysis:** add paired Wilcoxon + Holm + bootstrap CI (scipy available) and plots (factor curves, Pareto).
- **Geometry levels:** add full-resize / letterbox-all to `MVTecDataset` (currently center-crop + letterbox).
- **Normalization registry:** backbone-specific normalization for future DINOv2/CLIP.
- ~~Deep regression confirmation~~ — **confirmed**: deep `carpet` = **0.9992** (F1 0.9944, 1286.2 MB).

## Links

- `docs/plans/PHASE_2_preprocessing_plan.md`
- `docs/PROJECT_STATUS.md` (Phase 2)
- `docs/PROBLEM_FRAMING.md` (RQ2 robustness)
