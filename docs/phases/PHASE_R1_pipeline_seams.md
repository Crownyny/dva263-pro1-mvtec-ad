# Phase R1 — Pipeline Seams & D/E Add-ons

- **Status:** 🟢 Implemented and validated (regression-exact); D/E run but are weak extensions
- **Branch:** `feat/pipeline-runner-and-addons`
- **Design:** `docs/ARCHITECTURE.md`
- **Related:** `docs/PROBLEM_FRAMING.md` (RQ1–RQ4), `docs/PROJECT_STATUS.md` (phases)

## 1. What was done

Implemented the **ports/adapters** architecture so A/B/C run through a composable pipeline and D/E are plug-in add-ons, without touching the legacy `evaluate_category` path.

- `src/ports.py` — Protocols: `FeatureExtractor`, `Reducer`, `PatchDetector`, `CategoryRouter`, `EvaluationProtocol`.
- `src/adapters.py` — adapters to existing code: `ClassicalExtractor`, `DeepExtractor`, `PCAReducer`, `StandardizeReducer`, `IdentityReducer`, `CoresetKNN`; plus parallel extraction (`extract_many`, joblib).
- `src/registry.py` — lazy, fail-loud factories: `EXTRACTORS`, `REDUCERS` (`none`/`standardize`/`pca`), `DETECTORS` (`knn`/`coreset`/`mahalanobis`); `ROUTERS`/`PROTOCOLS` reserved for D/E.
- `src/pipeline.py` — `Pipeline` (extractor→reducer→detector) with `fit`/`score`/`score_many`, and `build_pipeline(config)`.
- `src/routers.py` — `NearestCentroidRouter` (framing E / professor recommendation R6; uses category labels only).
- `scripts/run_pipeline.py` — additive single-category runner over the seams (feature/reducer/detector, `--n-jobs`).
- `scripts/run_cross_category.py` — framing D (leave-one-category-out).
- `scripts/run_two_stage.py` — framing E (router → per-category detector).
- `tests/verify_ports.py` — standalone checks that adapters reproduce the original functions.

## 2. Considerations / decisions

- **Additive, not invasive.** `src/evaluate.py` and the existing runners were left untouched to avoid regressions; the new pipeline is an additional path. Rewiring `evaluate_category` is a separate, regression-gated step.
- **Behaviour parity.** `StandardizeReducer` mirrors the `StandardScaler` used for classic features in `evaluate_category`; `PCAReducer` wraps `fit_pca_reducer` exactly. `tests/verify_ports.py` proves adapter == original function.
- **Performance.** Classic extraction is CPU-bound, so it is parallelised with joblib (`--n-jobs`); deep stays on GPU. Each concurrent job uses its own output dir.
- **D/E are extensions.** D pools normal images across categories (mixing letterbox/crop preprocessing across textures and objects — a known caveat). E changes the MVTec protocol (category assumed known) and is justified as R6.

### Validation (evidence)

| Check | Command | Result |
|---|---|---|
| Adapter parity | `tests/verify_ports.py` | ALL PASSED |
| Classic regression | `python -m scripts.run_pipeline --category carpet --feature classic --reducer standardize --detector knn --no-pixel` | **AUROC 0.7829, F1 0.8842, 26.9 MB** — exact match to `evaluate_category` |
| Deep regression | `python -m scripts.run_pipeline --category carpet --feature deep --detector knn --no-pixel` | **AUROC 0.9992, F1 0.9944, 1286.2 MB** — exact match |
| D (cross-category) | `python -m scripts.run_cross_category --held-out bottle --feature classic --max-train-per-cat 40 --no-pixel` | runs; **AUROC 0.2556** (below chance → poor generalization) |
| E (two-stage) | `python -m scripts.run_two_stage --categories carpet bottle metal_nut --feature classic --max-train-per-cat 20 --no-pixel` | runs; **router_acc 0.708, AUROC 0.5576** |

> **Superseded (2026-12-10):** row E was a classic-feature, uncalibrated probe. With deep features and per-category score calibration the router is exact (1.000) on five categories and pooled AUROC rises from 0.930 to 0.971. See `docs/phases/PHASE_11_cv_deep_and_r6_calibration.md` and `results/two_stage/two_stage.json`.

## 3. Future work left pending (and how / why)

- **D — improve cross-category generalization.** *Why weak:* classic descriptors pooled across 14 categories, with mixed letterbox/crop and no domain alignment, do not transfer to a held-out object. *How:* (a) restrict pooling to same-type categories (texture-only or object-only) and one preprocessing; (b) use a generalist backbone (`DinoV2Extractor`/`ClipExtractor`) registered in `EXTRACTORS`; (c) optional feature alignment (e.g. CORAL) as a reducer-like step; (d) investigate the <0.5 AUROC (per-category score normalisation). *Effort:* +2–5 days; keep as an extension, not a headline result.
- **E — improve the two-stage pipeline.** *Why weak:* router errors (0.71) compound with a weak classic detector; overall AUROC 0.56. *How:* (a) supervised/logistic router on pooled features; (b) report a confusion matrix and router-conditioned AUROC; (c) pair with the deep detector for stage 2. *Effort:* +2–3 days; keep as an extension (protocol change).
- **Rewire `evaluate_category` onto `build_pipeline`.** *How:* split its three hard-coded branches into `build_pipeline` calls, keep exact model names/metrics, gate on the `carpet`/`bottle` regression. *Why deferred:* currently zero regression risk; do it only when it adds value.
- **Promote the runner to the full 15-category evaluation.** This belongs to the Evaluation phase (professor recommendations R1–R3), not this refactor.

## Links

- `docs/ARCHITECTURE.md` — design + implementation status.
- `docs/PROBLEM_FRAMING.md` — RQ2 (robustness) and RQ4 (hybrid) rely on the same pipeline.
- `docs/PROJECT_STATUS.md` — phase tracker.
