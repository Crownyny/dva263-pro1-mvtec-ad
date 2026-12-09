# Project Status & Phase Tracker — MVTec AD One-Class Anomaly Detection

> **Living document** for DVA263 PRO1. Update the status table as phases advance.
> Working narrative/plan: `docs/PLAN.md` · Dataset: `MVTecAD/` (untracked) · Code: `src/` · Runners: `scripts/` (run with `python -m scripts.<name>`) · Results: `results/`.
> Approach in one line: one-class anomaly detection — train on normal images only, score patch-level distance to a memory bank of normal patches (PatchCore-style), with a classical-feature branch and a deep-feature branch.

## Status legend

| Badge | Meaning |
|---|---|
| ✅ Complete | Done and verified |
| 🟢 Implemented | Code exists and runs; needs a full/clean final run |
| 🟡 Partial | Started, or covers only part of the required scope |
| 🔴 Not started | No implementation yet |

## Master tracker (mapped to the course assessment criteria)

| Phase | Lifecycle stage | Status | Rubric pts | Core code | Evidence on disk |
|---|---|---|---|---|---|
| 0 | Problem framing | 🟢 Implemented | Problem formulation (15) | — | `docs/PROBLEM_FRAMING.md`, `docs/PRO1 Problem Formulation …docx` |
| 1 | Data acquisition & exploration | 🟢 Done | Data exploration (10) | `src/dataset.py`, `scripts/run_eda.py` | `results/eda/` (tables, `eda_summary.md`, figures), `docs/phases/PHASE_1_data_exploration.md` |
| 2 | Preprocessing / cleaning / noise handling | 🟢 Implemented · 🟢 held-out G2 + deep + corrupted confirmed · 🟢 default frozen (`standard+per_type`) | Data pre-processing (10) | `src/dataset.py`, `src/corruption.py`, `src/enhancement.py`, `scripts/run_preprocessing_sweep.py` | `results/preprocessing/`, `results/prep_*`, `results/robustness_*` |
| 3 | Feature construction / extraction | 🟢 Implemented | Feature Construction (10) | `src/classic_features.py`, `src/deep_features.py` | `results/standard`, `results/multiscale`, `results/all` |
| 4 | Feature selection / dimensionality reduction | 🟡 Partial | Feature Construction (10) | `src/memory_bank.py`, `--pca-dims` | PCA 128/64 numbers in summaries |
| 5 | ML modeling / application | 🟢 Implemented | Developing ML models (15) | `src/detectors.py`, `src/memory_bank.py`, `run_phase3.py` | `results/phase3/*_methods.json` |
| 6 | Validation of learning | 🟡 Partial | Evaluation & Interpretation (15) | `src/metrics.py`, `src/experiment.py`, `src/evaluate.py` | `results/metrics_*.json` |
| 7 | Visualization & result analysis | 🟢 Implemented | Evaluation / Discussion | `MVTecAD_*Notebook*.ipynb` | `results/**/*.png` (regenerable) |
| 8 | Discussion, limitations, ethics, future work | 🟡 Partial | Discussion & Conclusions (15) | — | `docs/PLAN.md` §findings |
| 9 | Report writing | 🟡 IEEE draft (LaTeX + PDF + DOCX); results pending | Research & refs (10) + Presentation (10) | `report/DVA263_PRO1_Group_3.tex`, `report/build_report.py` | `report/*.pdf`, `report/*.docx` |
| 10 | Packaging & reproducibility | 🟢 Implemented | Report presentation (10) | `requirements*.txt`, `setup_env.sh`, `configs/`, `scripts/`, `tests/` | `README.md`, `pytest` |

---

## Phase 0 — Problem framing 🟢

- **Implemented:** finalized in `docs/PROBLEM_FRAMING.md` — specific technical challenge (confounded comparisons; robustness & cost under-characterized), formal learning setting, inputs/outputs, assumptions, constraints, RQ1–RQ4 with hypotheses, and measurable objectives O1–O7. Framing chosen: **accuracy–robustness–cost joint trade-off** (alternative B), absorbing the draft's feature comparison (RQ1) and compression (RQ3).
- **Rubric self-check:** all five "Excellent" requirements mapped (§14 of the framing doc).
- **Gap:** lift the framing into the report Introduction (Phase 9).
- **Next:** no further framing work needed; move to Phase 1 (data exploration).
- **Phase doc:** `docs/phases/PHASE_0_problem_framing.md`.

## Phase 1 — Data acquisition & exploration 🟡

- **Implemented:** 15 categories present (5 texture / 10 object); loader `src/dataset.py:MVTecDataset`.
- **Implemented (issue #2):** `scripts/run_eda.py` — counts, defect types, defect sizes (mask area, connected regions, global size bins for the Phase 7 error analysis), native resolution, texture-vs-object image statistics, PCA/t-SNE patch-feature projections (PCA fitted on normal train patches; classic or deep; supports R4). Writes `results/eda/` (tables, `eda_summary.md`, figures). Tested on a synthetic dataset (`tests/test_eda.py`).
- **Run done (15 categories):** 3,629 normal train; 467 normal + 1,258 anomalous test (**72.9%** anomalous); median mask area 0.29–7.93%; textures non-stationarity 0.041 vs objects 0.398; classic patch 1-NN AUROC 0.848–0.993 on the dev categories. Evidence: `results/eda/` (`eda_summary.md`, tables, figures).
- **Phase doc:** `docs/phases/PHASE_1_data_exploration.md`.

## Phase 2 — Preprocessing / cleaning / noise handling 🟢

- **Implemented:**
  - `src/dataset.py:MVTecDataset` — configurable `resize_size`/`crop_size`, `Letterbox` for objects, deterministic **train-only** augmentation (rotation, flips, translation, brightness/contrast, Gaussian noise), `preprocess_steps` chain.
  - `src/corruption.py` — 14 acquisition corruptions + `apply_corruption`, `random_acquisition_augment`, mask-preserving geometry (`*_pair`).
  - `src/enhancement.py` — `denoise`, `clahe`, `unsharp`, `gamma`, `autocontrast`, `apply_preprocess_steps`.
  - CLI: `--resize-size`, `--crop-size`, `--no-augment`, `--augment-profile {standard,industrial,none}`, `--augment-strength`, `--preprocess-steps`.
- **Leakage control:** scaler/PCA fitted on train only; augmentation applied to train only.
- **P0 (leakage-free validation) done:** `src/splits.py`, `src/thresholds.py`, `src/dataset.py` (`indices`, `per_type` augmentation policy, `validate_integrity`), `scripts/run_preprocessing_sweep.py` + `scripts/analyze_preprocessing.py`, tests. Threshold now from **normal-only validation**; `oracle_f1` reported only to quantify optimism.
- **Evidence:** `results/prep_*` (restoration ablations), `results/robustness_*`.
- **P1-A/B/C done** (dev screen, dev confirmation, threshold percentile 95); **P1-C reviewed**: the validation percentile does not control the test false-alarm rate (observed FPR 0.28 vs 0.05 nominal at p95). Paired statistics on P1-B, geometric test corruptions with aligned masks, two sweep bug fixes and a frozen finalist config (`configs/preprocessing_finalist.json`) — see phase doc §3h–§3k.
- **P2 held-out done, G2 confirmed** (§3l): finalist `standard+per_type` macro AUROC **0.839** / AUPRO **0.737** vs baseline **0.773/0.645**; ΔAUROC **+0.0664** [+0.0328, +0.1044], ΔAUPRO **+0.0919** [+0.0561, +0.1339]; also significantly better than the `standard+global` control on AUROC/AUPRO/pixel AUROC. Held-out FPR@95 = **0.128** observed vs 0.05 nominal.
- **Deep confirmation done** (§3m): finalist **0.998 AUROC / 0.949 AUPRO** vs baseline **0.992 / 0.935**; directionally better (`metal_nut` 0.971→0.993 AUROC), **not significant** (n=4 dev cats, saturation).
- **Clean-vs-corrupted done** (§3n, 1 seed, geometric included): finalist better in 11/13 conditions; baseline better under heavy blur; FPR high under corruption (report observed FPR). Reduced scope (1 seed) → directional; 3-seed is future work.
- **Default frozen (`standard+per_type`):** `configs/default.json` updated; `augmentation_policy` wired into `src/evaluate.py` + all runners; post-freeze regression on `carpet`: classic **0.8210**, deep **0.9988**, PCA128 0.9916, PCA64 0.9767; **72 tests pass**.
- **Remaining (not blocking Phase 2):** 3-seed clean-vs-corrupted; run the EDA on the real dataset (#2).
- **Plan/doc:** `docs/plans/PHASE_2_preprocessing_plan.md`, `docs/phases/PHASE_2_preprocessing.md`.

## Phase 3 — Feature construction / extraction 🟢

- **Implemented:**
  - Classical: `src/classic_features.py:extract_classic_patch_descriptors` → 112-D (multi-radius LBP, GLCM/Haralick, HOG, Gabor, HSV moments).
  - Deep: `src/deep_features.py:DeepFeatureExtractor` → WideResNet-50-2 `layer2+layer3`, 3×3 neighbourhood pooling, configurable `--scales` (1536-D single-scale, 3072-D at 1.0+1.5).
- **Evidence:** `results/standard`, `results/all`, `results/multiscale`, `results/full15`.
- **Full 15-category comparison done:** deep **0.967** vs classical **0.860** image AUROC; the gap holds on textures (0.979 vs 0.906) and objects (0.960 vs 0.837), disconfirming H1.
- **Gap (rubric risk):** the rubric penalises "features generated by an existing model without justification"; the layer/multi-scale/pooling ablation is running (`scripts/run_feature_ablation.py`).
- **Next:** add the ablation table and the R4/R5 analyses (running) to the report.

## Phase 4 — Feature selection / dimensionality reduction 🟡

- **Implemented:** PCA reducer `src/memory_bank.py:fit_pca_reducer`, exposed via `--pca-dims` (128/64). Trained on train only.
- **Gap:** **explicit feature selection** is absent (no importance ranking / top-k retraining).
- **Next:** professor recommendation **R5** (DT/XGBoost importance → retrain on top-k).

## Phase 5 — ML modeling / application 🟢

- **Implemented:** `src/detectors.py` + `src/memory_bank.py`.
  - `KNNBank` (PatchCore-style memory bank), `greedy_k_center` (coreset), `MahalanobisDetector`, `StaticTemplateDetector`, `GlobalAnomalyDetector` (OCSVM / IsolationForest), `global_features`.
  - `scripts/run_phase3.py` compares 10 detectors on shared features/split (kNN, coreset, Mahalanobis, OCSVM, IForest, static, rank-fusion, feature-fusion). CLI: `--methods`, `--coreset-size`, `--coreset-candidates`, `--fusion-*`, `--resume`.
  - **Composable pipeline** for framings A/B/C: `src/ports.py`, `src/adapters.py`, `src/registry.py`, `src/pipeline.py`; add-ons D/E via `src/routers.py` + `scripts/run_cross_category.py` / `scripts/run_two_stage.py` (see `docs/ARCHITECTURE.md`, `docs/phases/PHASE_R1_pipeline_seams.md`).
- **Evidence:** `results/phase3/{bottle,carpet,metal_nut}_methods.json`.
- **Gap:** no explicit **cascade**; the two-stage router exists only as a weak initial add-on (professor recommendation **R6**).
- **Next:** add cascade; improve the router add-on (supervised router / deep stage-2).

## Phase 6 — Validation of learning 🟡

- **Implemented:** `src/metrics.py` → `image_auroc`, `image_average_precision`, `f1_at_best_threshold`, `per_defect_type_auroc`, `pixel_auroc`, `aupro`, `upsample_score_map`. `src/experiment.py` → `kfold_indices`, `summarize`, `paired_wilcoxon`, `set_seed`, `configure_determinism`.
- **Evidence:** `results/metrics_summary.json` etc.
- **Full 15-category benchmark done:** classical 0.860, deep 0.967, PCA-128 0.959, PCA-64 0.950 image AUROC; AUPRO 0.764/0.915/0.901/0.893; per-category in `results/full15/summary_full15.json` and report Table II/Appendix C.
- **Held-out G2 + deep + robustness done:** see `docs/phases/PHASE_2_preprocessing.md` §3l–§3n.
- **Remaining:** k-fold CV (`scripts/run_cv.py`, running), isolated-distortion training (`scripts/run_isolated_distortion.py`, running), per-defect-type/size error analysis; balanced accuracy already reported from the preprocessing sweep.

## Phase 7 — Visualization & result analysis 🟢

- **Implemented:** `notebooks/MVTecAD_Anomaly_Detection_Notebook.ipynb` (full walkthrough) + `notebooks/MVTecAD_Anomaly_Detection_Presentation.ipynb` (outputs stripped; run from `notebooks/`); ROC/PR, heatmaps, robustness/scenario/preprocessing comparisons. Archived exploratory notebooks in `notebooks/archive/` (untracked).
- **Gap:** notebooks reference `results/` paths (already fixed after consolidation); keep them in sync as new experiments land.

## Phase 8 — Discussion, limitations, ethics, future work 🟡

- **Implemented:** findings/conclusions drafted in `docs/PLAN.md` (coreset memory savings, Mahalanobis domain dependence, fusion behaviour, robustness breakpoints).
- **Gap:** move into the report with **limitations**, **ethical aspects** (industrial deployment, false negatives) and **future work**.

## Phase 9 — Report 🟡

- **IEEE draft built:** `report/DVA263_PRO1_Group_3.tex` (IEEEtran, conference), compiled to PDF with `tectonic` (7 pages, ~3,600 words) and converted to DOCX with pandoc. 17 verified references (Crossref DOIs); figures/tables/equations included. Build: `python report/build_report.py`.
- **Gap:** fill the 15-category benchmark table and the feature/error analysis (CV, ablations, R4/R5); final copy-edit; replace `Group 3` with the real group ID; decide repository visibility for submission.
- Required sections covered: Abstract, Introduction, Background & related work, Implementation/Methodology, Evaluation, Discussion & Future work, Conclusion, References.

## Phase 10 — Packaging & reproducibility 🟢

- **Implemented:** `README.md` (structure, setup, dataset, how-to-run, reproduce-my-numbers, docs links); `requirements.txt` + `requirements-dev.txt`; `setup_env.sh`; `configs/default.json`; runners in `scripts/` (`python -m scripts.<name>`); notebooks in `notebooks/`; `pytest` suite (`tests/test_ports.py`, 5 passed); `.gitignore`.
- **Gap (minor):** `requirements.txt` uses `>=` rather than exact pins.
- **Next:** optionally freeze exact versions (`uv pip freeze`) before hand-in.

---

## Professor recommendations (R1–R6) — status

> These six items are the **professor's recommendations**, tracked here and in `docs/PROJECT_STANDARDS.md`. They are part of the required scope, not optional extras. Each is tagged **(professor recommendation R#)** where it appears in other documents.

| ID | Recommendation | Status | Where it lands |
|---|---|---|---|
| R1 | Cross-validation on hybrid + AD models | 🟡 Utilities exist, `--folds` not wired | Phase 6 · `feat/evaluation` |
| R2 | Balance classes + balanced accuracy | 🔴 Not implemented | Phase 6 · `feat/evaluation` |
| R3 | Isolated distortion-type experiments | 🟡 Test-side per-corruption done; train-side isolated pending | Phase 6 · `feat/evaluation` |
| R4 | Unsupervised PCA/ICA clustering | 🟡 PCA/t-SNE patch projections in the EDA (`scripts/run_eda.py`); ICA/clustering pending | Phase 4/7 · `feat/clustering` |
| R5 | Automated feature selection (DT/XGBoost) | 🔴 Not implemented | Phase 4 · `feat/feature-selection` |
| R6 | Two-stage pipeline (router → detector) | 🟡 Initial add-on `scripts/run_two_stage.py` (weak: router 0.708 / AUROC 0.56 on 3 cats) | Phase 5 · `feat/two-stage` |

---

## How to verify current state / reproduce

```bash
source .venv/bin/activate

# Runners live in scripts/ and are executed as modules from the repo root:
# Main pipeline (2 categories, fast)
python -m scripts.run_experiments --categories carpet bottle

# Detector comparison
python -m scripts.run_phase3 --category bottle

# Robustness / scenarios
python -m scripts.run_robustness --category bottle
python -m scripts.run_scenarios --category carpet

# Composable pipeline (seams) and D/E add-ons
python -m scripts.run_pipeline --category carpet --feature deep --detector knn --no-pixel
python -m scripts.run_cross_category --held-out bottle --feature classic --reducer standardize --no-pixel
python -m scripts.run_two_stage --categories carpet bottle metal_nut --feature classic --no-pixel
```

Environment verified: `python -m py_compile scripts/*.py src/*.py tests/*.py` OK; `pytest tests/` OK (72 passed, CPU); **CUDA available** on the main workstation (torch 2.15.0+cu132).

## Git state

- `main` — clean integration branch. Merged: cleanup (`gitignore-and-archive`, `results`), `docs/*`, `refactor/pipeline-ports`, `feat/pipeline-runner-and-addons`, `chore/hygiene`.
- Current structure: runners in `scripts/`, notebooks in `notebooks/`, docs in `docs/` (+ `docs/phases/`), tests in `tests/`.
- Next work: `feat/evaluation` (professor recommendations R1–R3 + 15 categories), then `feat/clustering` (R4), `feat/feature-selection` (R5), D/E improvements, and finally the `report`.

## How to update this tracker

1. Change the badge in the **Master tracker** and the phase section.
2. If a gap is closed, move it from "Gap" to "Implemented" and add the evidence path under `results/`.
3. Keep "Evidence on disk" pointing at concrete files so the report can cite them directly.
4. When a phase closes, write/refresh `docs/phases/PHASE_<NN>_<slug>.md` and link it from that phase's section.
5. Merges into `main` require explicit approval after a change summary (see `docs/PROJECT_STANDARDS.md` §3).
