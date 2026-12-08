# Phase 2 — Preprocessing (P0: correctness & leakage)

- **Status:** 🟢 P0, P1-A/B/C done · 🟢 P1-C reviewed (§3h) · 🟢 P2/P3 tooling ready (§3j) · 🟢 **P2 held-out done, G2 confirmed** (§3l) · 🟢 **deep confirmation done** (§3m) · 🟢 **clean-vs-corrupted with geometric corruptions done** (§3n, 1 seed) · 🟢 **default frozen: `standard + per_type`** (wired into the canonical runners; post-freeze regression recorded below)
- **Issue:** #1 `[Phase 2][P1] Preprocessing — finalize validation and select the configuration`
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
| Regression (pre-freeze `industrial+global`): classic `carpet` | **AUROC 0.7829, F1 0.8842, 26.9 MB** |
| Regression (pre-freeze `industrial+global`): deep `carpet` | **AUROC 0.9992, F1 0.9944, 1286.2 MB** |
| **Post-freeze default (`standard+per_type`)**: classic `carpet` | **AUROC 0.8210, F1 0.8842, 26.9 MB** |
| **Post-freeze default (`standard+per_type`)**: deep `carpet` | **AUROC 0.9988, F1 0.9889, 1286.2 MB** |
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

## 3h. Review of the threshold calibration (P1-C)

Reproducible with `python -m scripts.review_thresholds --results-dir results/preprocessing/p1c_thresholds --output-dir results/preprocessing/p1c_thresholds/review` (outputs: `threshold_review.json/.csv/.png`). Same 12 runs as §3g (`b233ac23563a`, standard+per_type, 4 dev categories × seeds 42/43/44). The F1 and balanced-accuracy means in §3g are reproduced exactly.

| Percentile | F1 | Precision | Recall | Balanced acc. | **FPR on test normals (observed)** | FPR targeted (nominal) |
|---|---|---|---|---|---|---|
| 90 | 0.850 | 0.877 | 0.849 | 0.718 | **0.412** | 0.10 |
| 95 | 0.850 | 0.912 | 0.823 | 0.772 | **0.278** | 0.05 |
| 97 | 0.838 | 0.931 | 0.794 | 0.794 | **0.207** | 0.03 |
| 99 | 0.796 | 0.950 | 0.730 | 0.798 | **0.134** | 0.01 |

Per category, observed FPR at the 95th percentile: bottle 0.067, metal_nut 0.106, carpet 0.262, **leather 0.677**. Oracle F1 (test-tuned, optimistic) = 0.932.

Findings:
- **The 95th-percentile choice is confirmed for dev, as a tie-break, not a clear win.** F1 at 90 and 95 is identical (paired per-category difference −0.0003, 2 wins / 2 losses); 95 has higher balanced accuracy in all 4 categories (+0.054 on average) and fewer false alarms. 99 loses F1 in 3/4 categories (−0.054) and has the largest spread. 97 is within noise of 95 on F1 (−0.012) and trades recall for precision.
- **New finding: the validation percentile does not control the false-alarm rate on test.** A percentile *p* of the normal validation scores should flag about (100 − *p*) % of normal images; on test it flags 4–13× more (28 % instead of 5 % at *p* = 95), with large category differences (leather 68 %, bottle 7 %). Test normals score systematically higher than the held-out *training* normals, i.e. the normal validation split (drawn from `train/good`) does not represent `test/good` well. Possible causes, not yet tested: a shift between the train and test normal images, or validation images that are near-duplicates of images in the memory bank. Consequence: the percentile behaves as a tuning knob, not as a calibrated FPR, and operational F1 must be reported together with the observed FPR.
- **Small validation sets.** With 20 % of the normals, validation has 42 (bottle) to 56 (carpet) images; the 99th percentile of 42 values is essentially the maximum, which explains its instability.
- The selection used test labels **of the dev categories only**, which the dev/held-out protocol allows; the held-out run (§5) records all four percentiles (`--threshold-percentiles 90 95 97 99`) to confirm the choice once, without re-tuning.

## 3i. Paired statistics on the dev confirmation (P1-B)

Reproducible with `python -m scripts.analyze_preprocessing --results-dir results/preprocessing/p1b_dev_confirm --output results/preprocessing/p1b_dev_confirm/stats/summary --select --compare <baseline> <candidate>` (outputs in `results/preprocessing/p1b_dev_confirm/stats/`). Unit = category (mean over 3 seeds), n = 4.

| Comparison (candidate − baseline) | Δ AUROC [95% bootstrap CI] | Δ AUPRO [CI] | W/L/T (AUROC) | Wilcoxon p (Holm) |
|---|---|---|---|---|
| standard+per_type − industrial+global | **+0.123** [+0.017, +0.319] | **+0.076** [+0.018, +0.180] | 4/0/0 | 0.125 (0.625) |
| standard+per_type − standard+global | +0.039 [−0.001, +0.117] | +0.014 [0.000, +0.040] | 1/1/2 | 1.000 (1.000) |

- **Pre-registered rule (plan §8) applied programmatically:** eligible = {standard+per_type, standard+global} (AUROC within one std, 0.081, of the best); highest macro AUPRO → **standard+per_type (`b233ac23563a`)**. Same decision as §3e.
- **No dev test can be significant by construction:** with 4 categories the smallest two-sided Wilcoxon p is 0.125. Dev evidence is directional (4/4 wins and a CI excluding 0 against `industrial`); significance can only come from the 11 held-out categories.
- **The `per_type` advantage rests on one category.** Against `standard+global` the gain is entirely `metal_nut` (+0.156 AUROC, +0.053 AUPRO); textures are identical by design and `bottle` changes by −0.002 AUROC. The held-out set has 8 object categories, so the `standard+global` control is kept in the held-out run to test whether `per_type` generalises.

## 3j. Tooling added for P2/P3 (code changes)

| Change | Where | Why |
|---|---|---|
| `apply_corruption_pair` + `GEOMETRIC_CORRUPTIONS`: geometric test corruptions (perspective, rotation, translate, zoom_crop) now transform the mask with the same parameters; image output identical to `apply_corruption` | `src/corruption.py` | the issue asks for geometric clean-vs-corrupted *with mask pairs*; before, geometric corruptions had to run with `--no-pixel` |
| **Bug fix:** the sweep's geometric guard listed `small_rotation`, but the registry name is `rotation`, so `--test-corruptions rotation` passed the guard and pixel metrics were computed against **unrotated** masks. No stored result used `rotation` (P3 used blur/noise/brightness), so nothing has to be re-run | `scripts/run_preprocessing_sweep.py` | silent mask misalignment |
| Test corruptions are applied **before** the restoration chain (acquisition → restoration), not after it. Identical results for configs without restoration (all stored runs) | sweep `_corrupt_sample` | realistic order when CLAHE/unsharp are evaluated under corruption |
| **Bug fix:** `--threshold-percentile` and `--augmentation-policy` now default to the config (`threshold_percentile`, `augmentation_policy`). Before, the sweep hard-coded 99 and `global`, so setting `threshold_percentile: 95` in `configs/default.json` (issue #22) had no effect on sweeps run without the flag | sweep | the config is the source of truth; runs record the value used (`study.threshold_percentile`) |
| `fpr_test_normals` stored (main threshold, each percentile, each corruption) | sweep | makes the calibration gap of §3h visible in every future run |
| `--resume`, `elapsed_s`, commit recorded as `<hash>-dirty` when the working tree has uncommitted changes | sweep | long held-out runs; cost indicator; honest provenance |
| `--select` (plan §8 rule), `--compare A B` (per-category paired Δ, bootstrap CI, W/L, Wilcoxon + Holm, texture/object split), `--margin` (G2 decision), clean-vs-corrupted macro table (`summary_corrupted.csv`) | `scripts/analyze_preprocessing.py`, `src/stats.py` | plan §6 statistics were listed as future work |
| Threshold review | `scripts/review_thresholds.py` | §3h |
| Frozen finalist config | `configs/preprocessing_finalist.json` (same hash as the CLI flags: standard + per_type + 95) | freeze before held-out, without touching the default yet |
| One-command pending runs | `scripts/phase2_pending.sh` | §5 |
| Tests: `tests/test_corruption_pair.py`, `tests/test_stats.py` (+ synthetic-dataset fixture in `tests/conftest.py`) | `tests/` | 72 tests pass |

Smoke-tested end to end (sweep with geometric corruptions → analysis → G2 decision → threshold review) on a synthetic dataset with the MVTec layout. Those synthetic numbers are meaningless and are not stored in `results/`.

## 3k. Experiments tried & discarded (P1-B, P1-C, P3 — consolidated)

| Experiment | Scope | Key numbers | Decision | Why |
|---|---|---|---|---|
| standard + per_type | dev 4 × 3 seeds; held-out 11 × 3 seeds | dev AUROC 0.901/AUPRO 0.811; **held-out 0.839/0.737** | **finalist — G2 confirmed (§3l)** | best macro AUPRO on dev; superior to baseline and control on held-out |
| standard + global | dev 4 × 3 seeds | AUROC 0.862, AUPRO 0.797 | keep as **held-out control** | eligible under the rule; isolates the per_type effect |
| industrial + global | dev 4 × 3 seeds | AUROC 0.778, AUPRO 0.735; metal_nut 0.399 | discard for the clean benchmark; **robustness baseline** | worse in every dev category; helps under blur for objects (§3f) |
| threshold percentile 99 | dev 4 × 3 seeds | F1 0.796, recall 0.730 | **discarded** | too conservative, highest variance, unstable with ~45 validation images |
| threshold percentile 97 | same | F1 0.838 | not chosen | within noise of 95 on F1, lower recall |
| threshold percentile 90 | same | F1 0.850, BA 0.718, test FPR 0.41 | kept as **recall-first** alternative | ties 95 on F1; many more false alarms |
| threshold percentile 95 | dev + held-out | dev F1 0.850, BA 0.772, FPR 0.28; held-out F1 0.708, FPR 0.128 | **default** | pre-registered tie-break; held-out confirms the FPR gap is smaller; report observed FPR (§3h, §3l) |
| P3 clean vs corrupted (blur/noise/brightness) | 3 cats, seed 42 | see §3f | preliminary | to be repeated with 4 dev cats × 3 seeds and geometric corruptions (§5) |
| deep confirmation | dev 4 × 3 seeds | finalist 0.998/0.949 vs baseline 0.992/0.935 | finalist (direction, not significant) | saturation + n=4; consistent with §3l |

## 3l. P2 — held-out confirmation (11 categories × 3 seeds) and G2

Setup: the **11 held-out categories** (never used for selection) × seeds 42/43/44, classic 112-D + StandardScaler + kNN, 224 px, threshold 95 (percentiles 90/95/97/99 recorded). 99 runs. Macro = mean over categories.

| Config | AUROC | AUPRO | Pixel AUROC | F1 op. | Bal. acc. | FPR@95 (obs.) |
|---|---|---|---|---|---|---|
| industrial+global (baseline) | 0.773 ±0.130 | 0.645 | 0.859 | 0.565 | 0.684 | — |
| standard+global (control) | 0.813 ±0.122 | 0.707 | 0.889 | 0.672 | 0.727 | — |
| **standard+per_type (finalist)** | **0.839 ±0.104** | **0.737** | **0.902** | **0.708** | **0.744** | 0.128 |

Per-category AUROC / AUPRO (mean over 3 seeds):

| Category | industrial+global | standard+global | standard+per_type |
|---|---|---|---|
| cable | 0.772/0.630 | 0.782/0.647 | 0.814/0.680 |
| capsule | 0.626/0.822 | 0.710/0.869 | 0.787/0.879 |
| grid | 0.738/0.524 | 0.743/0.615 | 0.743/0.615 |
| hazelnut | 0.964/0.853 | 0.969/0.847 | 0.977/0.854 |
| pill | 0.734/0.608 | 0.770/0.674 | 0.768/0.714 |
| screw | 0.624/0.727 | 0.616/0.721 | 0.659/0.781 |
| tile | 0.877/0.662 | 0.941/0.749 | 0.941/0.749 |
| toothbrush | 0.740/0.257 | 0.796/0.418 | 0.822/0.520 |
| transistor | 0.590/0.474 | 0.691/0.570 | 0.790/0.640 |
| wood | 0.985/0.760 | 0.982/0.805 | 0.982/0.805 |
| zipper | 0.854/0.780 | 0.939/0.860 | 0.950/0.873 |

Groups: **texture** 0.867/0.649 → 0.889/0.723 → 0.889/0.723; **object** 0.738/0.644 → 0.784/0.701 → **0.821/0.743** (industrial → standard+global → finalist). `per_type` changes textures not at all (by design) and improves **8/8 object categories** (only `pill` −0.002).

Paired comparisons (unit = category, mean over 3 seeds; positive = finalist better):

| Comparison | Metric | Δ | 95% CI | W/L | p (Holm) |
|---|---|---|---|---|---|
| finalist − baseline | AUROC | +0.0664 | [+0.0328, +0.1044] | 10/1 | 0.002 (0.008) |
| | AUPRO | +0.0919 | [+0.0561, +0.1339] | 11/0 | 0.001 (0.005) |
| | Pixel AUROC | +0.0423 | [+0.0240, +0.0658] | 10/1 | 0.002 (0.008) |
| | F1 operational | +0.1425 | [+0.0952, +0.1882] | 10/1 | 0.002 (0.008) |
| | Balanced acc. | +0.0603 | [+0.0194, +0.0993] | 10/1 | 0.024 (0.024) |
| finalist − control | AUROC | +0.0270 | [+0.0089, +0.0475] | 7/1 | 0.016 (0.047) |
| | AUPRO | +0.0305 | [+0.0127, +0.0507] | 8/0 | 0.008 (0.039) |
| | Pixel AUROC | +0.0126 | [+0.0053, +0.0209] | 8/0 | 0.008 (0.039) |
| | F1 operational | +0.0356 | [+0.0081, +0.0728] | 7/1 | 0.039 (0.078, ns) |
| | Balanced acc. | +0.0170 | [+0.0038, +0.0324] | 7/1 | 0.055 (0.078, ns) |

**G2 decision (pre-registered, margin 0.01): PASSED.** The lower 95% bootstrap CI of (finalist − baseline) is **+0.0328 AUROC** and **+0.0561 AUPRO**, both above −0.01. The finalist is not merely non-inferior: it is **superior to the industrial baseline** on every metric, and **significantly better than the standard+global control** on the threshold-free detection/localization metrics (AUROC/AUPRO/pixel AUROC). `per_type` generalises across the 8 held-out object categories, so its dev advantage on `metal_nut` was not a single-category artefact.

Threshold calibration on held-out (finalist): p90 F1 0.750 / FPR 0.170; **p95 F1 0.708 / FPR 0.128**; p97 0.674 / 0.090; p99 0.617 / 0.059 (nominal 0.10/0.05/0.03/0.01). The pre-registered p95 remains the default: p90 has higher F1 but more false alarms, p99 fewer false alarms but lower recall. The calibration gap persists (0.128 vs 0.05) but is smaller than on dev (0.278); **report observed FPR** and do not re-tune on held-out.

**Conclusion:** finalist confirmed. Freeze the default only after the deep and geometric clean-vs-corrupted runs; first wire `augmentation_policy` from the config into the canonical runners (`src/evaluate.py`, `scripts/run_pipeline.py` and the other `run_*`), because they currently do not pass it and only the sweep honours it.

## 3m. Deep confirmation (dev 4 cats × 3 seeds)

Setup: WRN-50 (`layer2+3`), kNN, 224 px, threshold 95; baseline `industrial+global` vs finalist `standard+per_type`; 24 runs.

| Category | baseline AUROC/AUPRO | finalist AUROC/AUPRO |
|---|---|---|
| bottle | 1.0000/0.9462 | 1.0000/0.9469 |
| carpet | 0.9981/0.9484 | 0.9983/0.9485 |
| leather | 1.0000/0.9650 | 1.0000/0.9639 |
| metal_nut | 0.9713/0.8820 | **0.9927/0.9376** |
| **macro** | **0.9924/0.9354** | **0.9977/0.9492** |

Paired comparison (n=4 categories): AUROC +0.0054 [0.0000, 0.0160] (2/0, p=0.500, Holm 1.000); AUPRO +0.0138 [−0.0006, 0.0417] (3/1, p=0.625, Holm 1.000); pixel AUROC +0.0100 [0.0001, 0.0292] (3/1, p=0.250); F1 operational +0.0111 [0.0022, 0.0199] (4/0, p=0.125); balanced accuracy +0.0213 [−0.0006, 0.0591] (3/1, p=0.375).

Findings:
- Deep **saturates** AUROC (0.992–0.998) and AUPRO (0.935–0.949). The finalist is directionally better, driven by `metal_nut` (AUROC 0.971→0.993; AUPRO 0.882→0.938), consistent with the classic held-out direction (§3l).
- With **n=4 dev categories and near-ceiling performance**, the differences are **not statistically significant**. Do not claim significance; the classic held-out result is the stronger evidence for `per_type`.
- Deep threshold on dev: p95 F1 0.978, FPR 0.123; p99 F1 0.987, FPR 0.044. The pre-registered p95 is kept; deep might prefer a higher percentile, but this is not re-tuned.

## 3n. Clean vs corrupted (dev 4 cats, seed 42, classic) — geometric included

Setup: 4 dev categories, seed 42, classic 112-D + StandardScaler + kNN, threshold 95; baseline `industrial+global` vs finalist `standard+per_type`; **1 seed (reduced scope)**. Conditions: clean + {brightness, gaussian_blur, gaussian_noise, perspective, rotation, translate} × {0.3, 0.6}, with geometric corruptions transforming the masks (`apply_corruption_pair`). Macro over categories.

| Condition | baseline AUROC/AUPRO | finalist AUROC/AUPRO |
|---|---|---|
| clean | 0.786/0.737 | **0.893/0.809** |
| brightness@0.3 | 0.759/0.723 | 0.874/0.798 |
| brightness@0.6 | 0.750/0.693 | 0.865/0.778 |
| gaussian_blur@0.3 | 0.818/0.696 | 0.840/0.683 |
| gaussian_blur@0.6 | **0.866/0.659** | 0.686/0.400 |
| gaussian_noise@0.3 | 0.727/0.600 | 0.784/0.669 |
| gaussian_noise@0.6 | 0.722/0.604 | 0.752/0.498 |
| perspective@0.3 | 0.610/0.558 | 0.733/0.623 |
| perspective@0.6 | 0.585/0.508 | 0.600/0.432 |
| rotation@0.3 | 0.740/0.681 | 0.843/0.762 |
| rotation@0.6 | 0.729/0.665 | 0.846/0.734 |
| translate@0.3 | 0.716/0.654 | 0.817/0.727 |
| translate@0.6 | 0.683/0.642 | 0.653/0.626 |

Findings:
- The finalist is better in **11/13 conditions**. The baseline wins under **heavy blur** (`gaussian_blur@0.6`: 0.866 vs 0.686 AUROC) and slightly under `translate@0.6` (0.683 vs 0.653). This matches §3f: the `industrial` profile buys blur robustness for objects, but at the cost of clean performance.
- **Perspective is the hardest** for both (≈0.60 AUROC at 0.6); rotation is benign.
- **FPR@95 under corruption is high** (clean 0.275 baseline / 0.315 finalist; `gaussian_blur@0.6` 0.663/1.000; `gaussian_noise@0.6` 0.256/1.000; `perspective@0.6` 0.784/0.989). The clean-validation threshold is too low under degradation: a deployment would recalibrate per operating condition. Report observed FPR; do not hide it.
- **Reduced scope** (1 seed, 4 dev cats) → directional, not significant (clean comparison: ΔAUROC +0.1071 [+0.0181, +0.2416], 4/0, p=0.125). A 3-seed run is future work.

## 4. Future work (P1–P4, how)

- **P1 — dev OFAT sweep:** factor levels (resolution 224/384/512, geometry, padding fill, profile none/standard/industrial, policy global/per_type, restoration none/CLAHE/unsharp/combos) × dev categories × ≥3 seeds. *How:* `run_preprocessing_sweep` per factor. *Gate:* mean±std + detector-stability.
- **P2 — held-out confirmation:** shortlist ≤3 configs, freeze, run on 11 held-out categories. *Gate:* one-shot confirmation (no re-tuning).
- **P3 — interactions & robustness:** `resolution × geometry`, `profile × policy`; clean vs corrupted test. *Gate:* stability under corruption.
- **P4 — synthesis:** full-15 descriptive table for the chosen config; decide new defaults; phase doc + report section.
- ~~**Analysis:** add paired Wilcoxon + Holm + bootstrap CI~~ — **done** (§3j). Plots of factor curves / Pareto still open.
- **Geometry levels:** add full-resize / letterbox-all to `MVTecDataset` (currently center-crop + letterbox).
- **Normalization registry:** backbone-specific normalization for future DINOv2/CLIP.
- ~~Deep regression confirmation~~ — **confirmed**: deep `carpet` = **0.9992** (F1 0.9944, 1286.2 MB).

## 5. Pending runs (need the real dataset) and how to close issue #1

Everything below runs with `bash scripts/phase2_pending.sh` (or one step at a time: `heldout`, `deep`, `corrupted`, `analyze`). Configs: **baseline** industrial+global, **control** standard+global, **finalist** standard+per_type (`configs/preprocessing_finalist.json`).

| Issue #1 checklist item | Step | Output |
|---|---|---|
| Review the threshold-percentile calibration | done (§3h) | `results/preprocessing/p1c_thresholds/review/` |
| Held-out confirmation for the shortlisted configs | ✅ **done** (§3l): 11 held-out cats × 3 seeds × {baseline, control, finalist} | `results/preprocessing/p2_heldout/` |
| Confirm the finalist with deep features | ✅ **done** (§3m): 4 dev cats × 3 seeds × {baseline, finalist}, WRN-50 + kNN | `results/preprocessing/p2_deep_dev/` |
| Clean vs corrupted, non-geometric + geometric with mask pairs | ✅ **done** (§3n, reduced to 1 seed): 4 dev cats × {baseline, finalist}; blur, noise, brightness, perspective, rotation, translate at 0.3/0.6 | `results/preprocessing/p3_corrupted_geometric/` |
| Statistics and decision | `analyze` | `summary*.json/csv`, `summary_compare_*.json`, `threshold_review_finalist/` |
| Freeze the default and justify it | manual, after G2 (below) | `configs/default.json` + this doc |

If the background P2 run mentioned in issue #1 already finished on your machine, its AUROC/AUPRO can be reused (they do not depend on the threshold); only the threshold-dependent columns need the run above (it also stores `fpr_test_normals`).

**Gate G2 — pre-registered decision (proposed here; agree on it before running `heldout`).** The finalist is **confirmed** if, on the 11 held-out categories (unit = category, mean over 3 seeds), the lower bound of the 95 % bootstrap CI of (finalist − baseline) is above **−0.01** for both image AUROC and AUPRO (non-inferiority with the same 1-point tolerance as the problem formulation). Superiority is reported separately (Wilcoxon + Holm). `analyze_preprocessing --margin 0.01` prints the decision. If G2 fails, report it as a failed confirmation; do not re-tune on held-out.

**Outcome: PASSED** (see §3l) — lower 95% bootstrap CI of (finalist − baseline) = **+0.0328 AUROC** and **+0.0561 AUPRO**, both above −0.01. The finalist is also significantly better than the `standard+global` control on AUROC/AUPRO/pixel AUROC.

**Freeze procedure.** If G2 passes: copy `augment_profile: "standard"` and `augmentation_policy: "per_type"` from `configs/preprocessing_finalist.json` into `configs/default.json`, re-run the regression gate (`carpet` classic and deep) and record the new reference numbers here, because changing the default profile changes them on purpose. Report the clean-vs-corrupted trade-off next to the decision: `industrial` stays the robustness baseline for RQ2. **Freeze applied.** `configs/default.json` now uses `augment_profile: standard` and `augmentation_policy: per_type`; `augmentation_policy` is wired into `src/evaluate.py` and all runners. Post-freeze regression on `carpet` (`python -m scripts.run_experiments --categories carpet --no-pixel`): classic **0.8210**, deep **0.9988**, PCA128 0.9916, PCA64 0.9767; 72 tests pass. The pre-freeze (industrial) reference numbers are kept in §2 for history.

**To fill after the runs:** a §3l held-out table (per category and macro, three configs), a §3m deep confirmation table, a §3n clean-vs-corrupted table with the geometric corruptions, the G2 outcome, and new rows in §3k.

## Links

- `docs/plans/PHASE_2_preprocessing_plan.md`
- `docs/phases/PHASE_1_data_exploration.md` (EDA, issue #2)
- `docs/PROJECT_STATUS.md` (Phase 2)
- `docs/PROBLEM_FRAMING.md` (RQ2 robustness)
