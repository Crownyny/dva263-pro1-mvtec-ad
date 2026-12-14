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
| 0 | Problem framing | ✅ Done | Problem formulation (15) | — | `docs/PROBLEM_FRAMING.md` |
| 1 | Data acquisition & exploration | 🟢 Done | Data exploration (10) | `src/dataset.py`, `scripts/run_eda.py` | `results/eda/` (tables, `eda_summary.md`, figures), `docs/phases/PHASE_1_data_exploration.md` |
| 2 | Preprocessing / cleaning / noise handling | 🟢 Implemented · 🟢 held-out G2 + deep + corrupted confirmed · 🟢 default frozen (`standard+per_type`) | Data pre-processing (10) | `src/dataset.py`, `src/corruption.py`, `src/enhancement.py`, `scripts/run_preprocessing_sweep.py` | `results/preprocessing/`, `results/prep_*`, `results/robustness_*` |
| 3 | Feature construction / extraction | ✅ Done · 15-cat benchmark + layer/scale/pooling ablation | Feature Construction (10) | `src/classic_features.py`, `src/deep_features.py`, `scripts/run_feature_ablation.py` | `results/full15/summary_full15.json`, `results/feature_ablation/` |
| 4 | Feature selection / dimensionality reduction | ✅ Done · PCA sweep + R4 clustering + R5 importance/top-k | Feature Construction (10) | `src/memory_bank.py`, `scripts/run_feature_analysis.py` | `results/feature_analysis/`, PCA 128/64 in `results/full15` |
| 5 | ML modeling / application | 🟢 Implemented | Developing ML models (15) | `src/detectors.py`, `src/memory_bank.py`, `run_phase3.py` | `results/phase3/*_methods.json` |
| 6 | Validation of learning | ✅ Done · held-out G2, robustness, R1 CV (40 folds), R3 isolated distortion | Evaluation & Interpretation (15) | `src/metrics.py`, `src/experiment.py`, `scripts/run_cv.py`, `scripts/run_isolated_distortion.py` | `results/evaluation/cv/`, `results/evaluation/isolated/`, `results/preprocessing/p2_heldout/` |
| 7 | Visualization & result analysis | ✅ Done · per-defect-type and defect-size error analysis | Evaluation / Discussion | `scripts/analyze_defect_size.py`, `scripts/analyze_defect_types.py`, notebooks | `results/full15/{size,defect_type}_analysis.json`, `results/eda/figures/` |
| 8 | Discussion, limitations, ethics, future work | ✅ Done | Discussion & Conclusions (15) | — | report §V; `docs/phases/PHASE_3_evaluation.md` |
| 9 | Report writing | ✅ Done · IEEEtran, 8 pages, 4,442 words, 16 refs | Research & refs (10) + Presentation (10) | `report/DVA263_PRO1_Group_3.tex`, `report/build_report.py` | `report/DVA263_PRO1_Group_3.{tex,pdf,docx}` |
| 10 | Packaging & reproducibility | ✅ Done · public repo + results map | Report presentation (10) | `requirements*.txt`, `setup_env.sh`, `configs/`, `scripts/`, `tests/` | `README.md` (*Where the reported numbers live*), `docs/phases/PHASE_13_release_and_reproducibility.md`, `pytest` |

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
- **Clean-vs-corrupted done at three seeds, both families** (`results/preprocessing/robustness_families.json`): 48 runs = 4 dev categories × 3 seeds × 2 profiles × 2 representations, 13 conditions each. Classical finalist beats its baseline in 11/13; deep beats classical in 11/13 for finalists and 13/13 for baselines (paired Wilcoxon over category×seed, Holm, p ≤ 0.007). Key finding: the augmentation profile, not the representation, governs in-plane rotation — the deep industrial baseline reaches 0.966 where the deep clean-selected finalist drops to 0.680. FPR stays high under corruption (report observes it).
- **Default frozen (`standard+per_type`):** `configs/default.json` updated; `augmentation_policy` wired into `src/evaluate.py` + all runners; post-freeze regression on `carpet`: classic **0.8210**, deep **0.9988**, PCA128 0.9916, PCA64 0.9767; **72 tests pass**.
- **Remaining (not blocking Phase 2):** 3-seed clean-vs-corrupted; run the EDA on the real dataset (#2).
- **Plan/doc:** `docs/plans/PHASE_2_preprocessing_plan.md`, `docs/phases/PHASE_2_preprocessing.md`.

## Phase 3 — Feature construction / extraction ✅

- **Implemented:**
  - Classical: `src/classic_features.py:extract_classic_patch_descriptors` → 112-D (multi-radius LBP, GLCM/Haralick, HOG, Gabor, HSV moments).
  - Deep: `src/deep_features.py:DeepFeatureExtractor` → WideResNet-50-2 `layer2+layer3`, 3×3 neighbourhood pooling, configurable `--scales` (1536-D single-scale, 3072-D at 1.0+1.5).
- **Evidence:** `results/standard`, `results/all`, `results/multiscale`, `results/full15`.
- **Full 15-category comparison done:** deep **0.967** vs classical **0.860** image AUROC; the gap holds on textures (0.979 vs 0.906) and objects (0.960 vs 0.837), disconfirming H1.
- **Ablation done:** 5 variants x 2 categories (`results/feature_ablation/feature_ablation.json`): layer2+3 best AUROC; layer2 alone better for maps at 1/3 memory; layer3 alone loses localisation; multi-scale costs 2x memory for <=0.005 AUPRO; no pooling improves maps but costs image AUROC. Reported in report Table VII.
- **Phase doc:** `docs/phases/PHASE_3_evaluation.md` §1.6.

## Phase 4 — Feature selection / dimensionality reduction ✅

- **Implemented:** PCA reducer `src/memory_bank.py:fit_pca_reducer`, exposed via `--pca-dims` (128/64), trained on train only; random-forest importance + top-k retraining in `scripts/run_feature_analysis.py`. **Latency** measured per image in `scripts/benchmark_latency.py` (hardware recorded in the JSON): classical 874 ms / 27 MB, deep 138 ms / 1286 MB, PCA-128 47 ms / 107 MB, coreset 23 ms / 12 MB on an AMD Ryzen 7 7735HS + RTX 4050 Laptop.
- **Evidence:** `results/feature_analysis/feature_selection.json` (top-5 of 224 pooled features reach AUROC 0.949-1.000) and `cluster_projection.json` / clustering ARI ≈ 0. Supervised selection uses test labels and is reported as feature relevance only, never to fit the detector.

## Phase 5 — ML modeling / application 🟢

- **Implemented:** `src/detectors.py` + `src/memory_bank.py`.
  - `KNNBank` (PatchCore-style memory bank), `greedy_k_center` (coreset), `MahalanobisDetector`, `StaticTemplateDetector`, `GlobalAnomalyDetector` (OCSVM / IsolationForest), `global_features`.
  - `scripts/run_phase3.py` compares 10 detectors on shared features/split (kNN, coreset, Mahalanobis, OCSVM, IForest, static, rank-fusion, feature-fusion). CLI: `--methods`, `--coreset-size`, `--coreset-candidates`, `--fusion-*`, `--resume`.
  - **Composable pipeline** for framings A/B/C: `src/ports.py`, `src/adapters.py`, `src/registry.py`, `src/pipeline.py`; add-ons D/E via `src/routers.py` + `scripts/run_cross_category.py` / `scripts/run_two_stage.py` (see `docs/ARCHITECTURE.md`, `docs/phases/PHASE_R1_pipeline_seams.md`).
- **Evidence:** `results/phase3/{bottle,carpet,metal_nut}_methods.json`.
- **Gap:** no explicit **cascade** (pre-filter + deep stage-2).
- **R6 closed (§2026-12-10):** the two-stage router now calibrates each category's score with a z-score fitted on a held-out normal split — pooling raw scores across banks compares incommensurable scales (calibration means range from 32 on `bottle` to 72 on `grid`). With deep features the router is exact (1.000) on five categories and pooled AUROC rises from **0.930 raw to 0.971 calibrated**; per-category AUROC stays 0.987–1.000. Evidence: `results/two_stage/two_stage.json`.
- **Caveat:** the router was tested on five visually distinct categories, so 1.000 is an upper bound, not a general routing estimate; the protocol change (category no longer assumed known) is disclosed.
- **Next:** add cascade if time allows.

## Phase 6 — Validation of learning ✅

- **Implemented:** `src/metrics.py` → `image_auroc`, `image_average_precision`, `f1_at_best_threshold`, `per_defect_type_auroc`, `pixel_auroc`, `aupro`, `upsample_score_map`. `src/experiment.py` → `kfold_indices`, `summarize`, `paired_wilcoxon`, `set_seed`, `configure_determinism`.
- **Evidence:** `results/metrics_summary.json` etc.
- **Full 15-category benchmark done:** classical 0.860, deep 0.967, PCA-128 0.959, PCA-64 0.949 image AUROC; AUPRO 0.764/0.914/0.901/0.893; per-category in `results/full15/summary_full15.json` and report Table II/Appendix C.
- **Held-out G2 + deep + robustness done:** see `docs/phases/PHASE_2_preprocessing.md` §3l–§3n.
- **R1 cross-validation done (both representations):** 40 folds each (4 dev categories × 2 seeds × 5 folds) → classic `results/evaluation/cv/496cabb8d007/cv_summary.json` (macro AUROC **0.894**, fold SD ≤0.020) and deep `results/evaluation/cv/d0eebc65b529/cv_summary.json` (macro AUROC **0.997**, SD ≤0.002). The deep 1-NN now runs on GPU (`--detector-device auto`, recorded in the config hash); the earlier attempt stalled because it scored on CPU. The classic re-run reproduces the previously published numbers exactly, so the caching refactor changed nothing.
- **R3 isolated distortion done:** 8 conditions → `results/evaluation/isolated/`; distortion-specific training restores robustness but can destroy clean detection (0.378, 0.418).
- **Error analysis done:** per defect-size tercile → `results/full15/size_analysis.json`; per defect type → `results/full15/defect_type_analysis.json` (`scripts/analyze_defect_types.py`).
- **Phase doc:** `docs/phases/PHASE_3_evaluation.md`.
- **Phase doc (R1/R6 closure):** `docs/phases/PHASE_11_cv_deep_and_r6_calibration.md`.
- **Phase doc (robustness, 3 seeds, both families):** `docs/phases/PHASE_12_robustness_3seeds.md`.

## Phase 7 — Visualization & result analysis ✅

- **Implemented:** `notebooks/MVTecAD_Anomaly_Detection_Notebook.ipynb` (full walkthrough) + `notebooks/MVTecAD_Anomaly_Detection_Presentation.ipynb` (outputs stripped; run from `notebooks/`); ROC/PR, heatmaps, robustness/scenario/preprocessing comparisons. Archived exploratory notebooks in `notebooks/archive/` (untracked).
- **Gap:** notebooks reference `results/` paths (already fixed after consolidation); keep them in sync as new experiments land.

## Phase 8 — Discussion, limitations, ethics, future work ✅

- **Implemented:** report §V covers interpretation (held-out gain, H1 disconfirmation, size effect, compression), limitations (single dataset, synthetic corruptions, one seed for the 15-cat benchmark, no held-out deep run, frozen backbone, known category), a dedicated **Ethics and data** paragraph (MVTec AD is CC BY-NC-SA 4.0, non-commercial use, no external data, no personal data, deployment harm, compute cost), a **deployment paragraph** (coreset when memory or latency bind; industrial augmentation when the camera or part can move; calibrate per condition) and future work.

## Phase 9 — Report ✅

- **Final report:** `report/DVA263_PRO1_Group_3.tex` (IEEEtran, conference) → PDF via `tectonic` (8 pages, 4,442 words, `pdftotext -layout`) → DOCX via pandoc + `report/finalize_docx.py`. 16 verified references (Crossref/OpenAlex, all peer-reviewed); 5 figures (pipeline schematic, three EDA figures, qualitative anomaly maps), 8 tables, 2 equations. Build: `python report/build_report.py`.
- **Content:** Abstract, Introduction (RQ1–RQ4, contributions), Background & related work, Methodology (data/protocol, pre-registered criteria, preprocessing, features, detector, evaluation), Results (EDA, preprocessing selection, full benchmark, compression, deep confirmation, robustness, feature & error analysis), Discussion (incl. limitations, ethics), Conclusion, References, Appendices (tried-and-discarded, reproducibility, per-category table).
- **Problem-to-solution thread:** the Introduction states the proposed solution and how success is defined, §V assesses O1–O7 (O3 and O4 partly met), and the Conclusion is structured as problem → solution → evidence → verdict.
- **Scope notes are explicit in the text:** one seed for the 15-category benchmark; robustness covers four development categories at three seeds, averaged over seeds with the category as the analysis unit ($n=4$, descriptive; a Wilcoxon over four categories cannot go below $p=0.125$); the percentile choice is disclosed as development-selected.
- **Layout:** appendices start on a fresh page, Appendix A table is non-floating (kept with its heading), and the per-category table is a single-column float next to its section.
- **Review pass (`docs/report-review-fixes`, 2026-12-10):** `ml-paper-writing` review applied — H1 and objectives O1–O7 now defined in §III-B (`Pre-registered criteria`) instead of being used as undefined labels; `\subsection{Limitations}`, `Ethics and data` and `Future work` are now real subsections; the 227-word analysis paragraph split into three; pipeline schematic added as Fig. 1 (`scripts/make_pipeline_figure.py`), class-balance figure moved to §IV-A; t-SNE dropped (cited for an analysis the report does not show) and the random-forest citation moved to its use; RQ4 reports fusion numbers with their run stated; PCA latency now reported from `results/benchmarks/latency.json` (46/44 ms) instead of being called untimed; robustness deltas restated as macro differences that reconcile with Table V; O4 wording restored to the pre-registered absolute criterion; abstract scope constrained to the classical branch. All per-category values re-checked programmatically against `summary_full15.json` (one rounding fix: `metal_nut` classical 0.785 → 0.784). Word budget reclaimed by trimming redundant prose (4,435 words at that point).
- **Correction pass (`fix/report-corrections`, 2026-12-14):** nine text corrections from `correcciones_reporte.md`; no experiment was rerun. Robustness p-values over category×seed dropped as pseudo-replication — the comparisons are now descriptive (seed means per category, $n=4$, number of agreeing categories) in §IV-F, Table IV and `docs/phases/PHASE_12_robustness_3seeds.md`. Table I caption now states SD over all category–seed runs (matching ±0.130/±0.122/±0.104). The 0.932 in Appendix A relabelled F1 (it is the oracle F1 from `results/preprocessing/p1c_thresholds`, not an AUROC). The 12.8\% FPR anchored to clean held-out images in the abstract and Table IV. §V no longer conflates the G2 margin with per-category wins; §IV-G marks the size terciles as per-category, not global; §VI attributes the 0.18 heavy-blur advantage to the classical branch; one sentence duplicating Table IV dropped in §IV-G. Now 8 pages, 4,442 words.
- **Optional follow-ups (`fix/report-corrections`, 2026-12-14):** `tests/test_deep_batching.py` marked `network`; `pytest.ini` registers the marker and puts the repository root on `pythonpath`, which also repairs plain `pytest tests/` (it previously imported `src` only under `python -m pytest`); the README documents the offline selection (`-m "not network"`, 72 tests). §II now scopes the novelty claim to MVTec AD and states that the contribution is the controlled measurement, not a new detector. Verified: `pytest tests/` 76 passed; `pytest tests/ -m "not network"` 72 passed, 4 deselected.
- **Repository is public:** <https://github.com/Crownyny/dva263-pro1-mvtec-ad>; the appendix cites the URL and the artefacts behind the numbers.
- Required sections covered: Abstract, Introduction, Background & related work, Implementation/Methodology, Evaluation, Discussion & Future work, Conclusion, References.

## Phase 10 — Packaging & reproducibility ✅

- **Implemented:** `README.md` (structure, setup, dataset, how-to-run, *Where the reported numbers live*, reproduce-my-numbers, docs links); `requirements.txt` + `requirements-dev.txt` + `requirements-lock.txt`; `setup_env.sh`; `configs/default.json`; runners in `scripts/` (`python -m scripts.<name>`); notebooks in `notebooks/`; `pytest` suite (76 tests); `.gitignore`.
- **Release audit (2026-12-10):** every number in the report was re-derived from the committed artefacts. Two rounding slips were corrected (deep macro AUPRO 0.915 → 0.914, PCA-64 macro AUROC 0.950 → 0.949), one robustness cross-reference was aligned with the three-seed run (0.686 → 0.679), and the per-defect-type analysis — previously prose-only — now has a committed artefact. Full record: `docs/phases/PHASE_13_release_and_reproducibility.md`.
- **Repo hygiene:** no dataset, virtualenv, notebook archives or LaTeX logs are tracked; figures stay regenerable except the EDA/threshold figures the report embeds.
- **Phase doc:** `docs/phases/PHASE_13_release_and_reproducibility.md`.

---

## Professor recommendations (R1–R6) — status

> These six items are the **professor's recommendations**, tracked here and in `docs/PROJECT_STANDARDS.md`. They are part of the required scope, not optional extras. Each is tagged **(professor recommendation R#)** where it appears in other documents.

| ID | Recommendation | Status | Where it lands |
|---|---|---|---|
| R1 | Cross-validation on the two representations (same 1-NN detector) | ✅ 40 folds per representation (`scripts/run_cv.py --feature {classic,deep}`); fusion add-ons are not cross-validated | Phase 6 |
| R2 | Balance classes + balanced accuracy | ✅ Balanced accuracy reported (held-out table, CV) | Phase 6 |
| R3 | Isolated distortion-type experiments | ✅ 8 conditions, train and test side (`scripts/run_isolated_distortion.py`) | Phase 6 |
| R4 | Unsupervised PCA/ICA clustering | ✅ PCA/ICA + k-means, ARI ≈ 0 (`scripts/run_feature_analysis.py`) | Phase 4 |
| R5 | Automated feature selection (DT/XGBoost) | ✅ Random-forest importance + top-k (XGBoost dropped: not needed) | Phase 4 |
| R6 | Two-stage pipeline (router → detector) | ✅ Implemented with per-category score calibration (router 1.000, pooled AUROC 0.930 raw → **0.971** calibrated, 5 cats) — `results/two_stage/` | Phase 5 |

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

Environment verified: `python -m py_compile scripts/*.py src/*.py tests/*.py` OK; `pytest tests/` OK (76 passed, CPU, ~20-25 s); **CUDA available** on the main workstation (torch 2.15.0+cu132).

## Git state

- `main` — integration branch, always working. Code and results: <https://github.com/Crownyny/dva263-pro1-mvtec-ad>.
- Merged feature branches: preprocessing, pipeline ports/runner, evaluation (R1/R3 + 15 categories), R1/R6 calibration, robustness at three seeds, report build and review rounds; the release branch (`docs/report-review-fixes`) carries the final report and the release audit.
- Current structure: runners in `scripts/`, notebooks in `notebooks/`, docs in `docs/` (+ `docs/phases/`), tests in `tests/`, report in `report/`, committed results in `results/`.

## How to update this tracker

1. Change the badge in the **Master tracker** and the phase section.
2. If a gap is closed, move it from "Gap" to "Implemented" and add the evidence path under `results/`.
3. Keep "Evidence on disk" pointing at concrete files so the report can cite them directly.
4. When a phase closes, write/refresh `docs/phases/PHASE_<NN>_<slug>.md` and link it from that phase's section.
5. Merges into `main` require explicit approval after a change summary (see `docs/PROJECT_STANDARDS.md` §3).
