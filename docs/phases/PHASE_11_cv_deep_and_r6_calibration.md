# Phase 11 — Deep cross-validation (R1) and calibrated two-stage router (R6)

> Branch: `exp/r1-deep-cv` · Date: 2026-12-10 · Trigger: rubric review found R1 was over-claimed (CV covered only the classical branch) and R6's reported numbers had no artefact on disk.

## 1. What was done

### 1.1 R1 — cross-validation on both representations

| File | Change |
|---|---|
| `src/adapters.py` | Added `DeepExtractor.extract_many` (batched, GPU). `n_jobs` is accepted for API parity and ignored: a joblib pool would replicate the backbone per worker. `stack=True` returns `(num_samples * num_patches, dim)` to match `ClassicalExtractor` and `Pipeline.fit`. |
| `scripts/run_cv.py` | Feature caching now applies to every representation (was `and args.feature == "classic"`). Added `--detector-device {auto,cpu}`: the 1-NN bank is queried on the GPU when available. `detector_device` is part of the study dict, hence of the `config_hash`. |
| `tests/test_deep_batching.py` | 4 tests: batched vs single-sample features, `stack=True` vs `vstack`, batch-size invariance, empty input. |

Commands:

```bash
python -m scripts.run_cv --feature classic --seeds 42 43 --folds 5 --categories carpet leather bottle metal_nut
python -m scripts.run_cv --feature deep    --seeds 42 43 --folds 5 --categories carpet leather bottle metal_nut
```

Results (40 folds = 4 categories x 2 seeds x 5 folds, per representation):

| Category | Classic AUROC | Deep AUROC |
|---|---|---|
| bottle | 0.9968 ± 0.0013 | 0.9998 ± 0.0003 |
| carpet | 0.8240 ± 0.0019 | 0.9983 ± 0.0009 |
| leather | 0.9654 ± 0.0018 | 1.0000 ± 0.0000 |
| metal_nut | 0.7904 ± 0.0200 | 0.9913 ± 0.0020 |
| **macro** | **0.894** | **0.997** |

Artefacts: `results/evaluation/cv/496cabb8d007/` (classic) and `results/evaluation/cv/d0eebc65b529/` (deep).

**Regression proof.** The classic study was re-run after the refactor and is bit-identical to the previously published one (`2440b62f0073`): ΔAUROC = 0.000000 on all four categories. Caching and the device change therefore do not alter results.

### 1.2 R6 — two-stage router with per-category calibration

| File | Change |
|---|---|
| `scripts/run_two_stage.py` | Each detector is fitted on a bank subset; the held-out normal split (`src/splits.py:train_val_indices`, `--calib-ratio 0.2`) gives per-category `mu`/`sigma`; routed test scores are z-scored. Payload now records `config_hash`, `commit`, `study` and both `overall_auroc_raw` and `overall_auroc_calibrated`. |

Command (5 categories, deep features):

```bash
python -m scripts.run_two_stage --feature deep --categories carpet leather bottle metal_nut grid --no-pixel
```

Results (`results/two_stage/two_stage.json`, `config_hash 8aa264375d46`):

| Metric | Value |
|---|---|
| Router accuracy (517 test images) | **1.000** |
| Pooled AUROC, raw scores | 0.930 |
| Pooled AUROC, calibrated | **0.971** |
| Per-category AUROC | carpet 0.999, leather 1.000, bottle 1.000, metal_nut 0.987, grid 0.899 |
| Calibration means | bottle 32.2, metal_nut 38.3, leather 57.4, carpet 58.2, grid 71.6 |

The calibration means span 32 to 72 on the same score scale, which is the concrete evidence that pooling raw scores across banks compares incommensurable quantities.

## 2. Considerations / decisions

- **Why the deep 1-NN ran on CPU before.** `KNNBank.__init__` takes `device or features.device`, and the cached path built a CPU tensor, so an exact 1-NN over ~157k 1536-D patches ran on the CPU. The earlier run was interrupted after 18 folds; the CPU estimate is ~4 h for 40 folds, the GPU run took ~35 min including extraction.
- **Why the backend enters the `config_hash`.** Mixing CPU and GPU fold rows inside one study would be a silent, unreproducible inconsistency (float32 matmul accumulation order differs slightly). Recording `detector_device` forces a fresh directory, so every study is internally consistent.
- **Why the classic CV was re-run even though it was fast to skip.** Two reasons: it makes both representations use the same code path, and it doubles as a regression test for the caching change. Bit-identical output is stronger evidence than a code argument.
- **Why `extract_many` for deep does not use joblib.** Eight workers would each hold a copy of WideResNet-50-2 and destroy a 6 GB card. Batched sequential inference already saturates the device.
- **Why calibration uses a held-out split and not the bank itself.** In-sample scores of bank patches are near zero by construction, so `mu`/`sigma` estimated on them would be biased and the z-scores meaningless. The holdout is normal-only, so there is no leakage; test labels are never touched.
- **What the calibrated number does and does not prove.** A z-score is strictly monotone within a category, so per-category AUROC is unchanged by construction. The improvement from 0.930 to 0.971 is therefore *only* about inter-category comparability, not about better detection. Presenting it as an accuracy gain would be wrong.
- **Why the router accuracy of 1.000 is an upper bound.** The five categories are visually distinct. A five-way nearest-centroid problem with 1536-D mean-pooled WideResNet features is easy; the number says nothing about routing among, say, `carpet`/`grid`/`leather`, which share a texture look.
- **Protocol honesty.** The two-stage pipeline removes the standard MVTec assumption that the category is known at test time. It is reported as a scoped extension, and the report states that it changes that assumption.
- **Word budget.** The report was at 4,484 words by the strictest count (prose + floats + references) against a 4,450 limit. Trimming the abstract, introduction, background and conclusion brought it to ~4,426 while adding both the deep-CV and R6 findings.

## 3. Experiments tried & discarded

| Experiment / option | Why tried | Result | Decision |
|---|---|---|---|
| Deep CV on CPU 1-NN | Default path | 18 folds in ~2 h, then stalled; ~4 h projected | **Discarded** — replaced by GPU bank (`--detector-device`) |
| `extract_many(stack=True)` returning `(N, P, C)` | First implementation | Would break `Pipeline.fit`/reducers expecting `(N*P, C)` | **Discarded** — bug caught by `test_deep_batching.py`, reshaped |
| joblib-parallel deep extraction | Parity with classic extractor | 8 model replicas would OOM a 6 GB card | **Rejected** — sequential batching instead |
| Uncalibrated pooled AUROC (0.930) | Original R6 metric | Compares scores from different banks | **Discarded as a metric** — kept only as the raw reference |
| Classic-feature router (0.708, AUROC 0.56) | Original R6 probe | Weak router compounds with weak detector | **Superseded** — deep router + calibration |
| Re-running classic CV without the device change | Avoid re-computation | Bit-identical result anyway | **Kept as regression evidence** |

## 4. Future work left pending

- **Cross-validated hybrid fusion (not done).** `run_cv.py` supports only single-representation features; rank/feature fusion is validated by the 15-category and held-out studies instead. *How:* add a `--feature hybrid` path that extracts both patch families per fold and fuses image scores; effort ~1 day; needs aligned patch grids (classic 14x14 vs deep 28x28).
- **Router over confusable categories (not done).** A `carpet`/`grid`/`leather`/`wood` routing experiment, plus a confusion matrix, would give an honest routing estimate. *How:* reuse `run_two_stage.py` with those four categories; effort ~30 min; keep as extension.
- **Explicit cascade (not done).** A classic pre-filter followed by a deep stage-2 is the only R6 sub-item still open. *How:* threshold the classic branch at high recall, escalate to deep; effort ~1 day; discarded for now because the two-stage protocol change is already disclosed and marginal.
- **Three seeds for robustness (not done).** Robustness and the 15-category benchmark remain single-seed. *How:* rerun with `--seeds 42 43 44`; GPU cost ~3x; discarded for time, and disclosed as a limitation in the report.
