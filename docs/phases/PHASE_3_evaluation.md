# Phase 3 — Evaluation, ablations and error analysis

Status: **closed**. Branch: `feat/preprocessing` (not yet merged into `main`).
Report: `report/DVA263_PRO1_Group_3.{tex,pdf,docx}` (IEEEtran, 8 pages, 4,443 words).

## 1. What was done

### 1.1 Full 15-category benchmark (one seed, frozen default config)

Command (resumable, one category at a time; the first attempt crashed because
`src/dataset.py` was edited while workers were alive — fixed with
`getattr(self, "single_corruption", None)`):

```bash
for c in carpet grid leather tile wood bottle cable capsule hazelnut metal_nut \
         pill screw toothbrush transistor zipper; do
  python -m scripts.run_experiments --categories "$c" --output-dir "results/full15/$c"
done
python -m scripts.analyze_full15        # -> results/full15/summary_full15.{json,csv}
python -m scripts.analyze_defect_size   # -> results/full15/size_analysis.json
```

Macro results (`results/full15/summary_full15.json`):

| Model | AUROC | texture | object | Pixel AUROC | AUPRO | F1 | Mem (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical 112-D | 0.860 | 0.906 | 0.837 | 0.921 | 0.764 | 0.900 | 23 |
| Deep 1536-D | **0.967** | **0.979** | **0.960** | **0.976** | **0.914** | **0.966** | 1111 |
| PCA 128-D | 0.959 | 0.972 | 0.953 | 0.970 | 0.901 | 0.963 | 93 |
| PCA 64-D | 0.949 | 0.956 | 0.946 | 0.966 | 0.893 | 0.958 | 46 |

The deep bank wins in **all 15 categories**, which disconfirms H1 with the full
benchmark rather than the four development categories alone.

### 1.2 Error analysis

- **Per defect type** (`scripts/analyze_defect_types.py` →
  `results/full15/defect_type_analysis.json`; mean over the categories where the
  type occurs): classical loses most on scratches (0.769 vs 0.948) and colour
  defects (0.769 vs 0.981), least on holes (0.972 vs 0.995) and combined defects
  (0.970 vs 0.994).
- **Per defect size** (`scripts/analyze_defect_size.py`, per-category mask-area
  terciles, AUROC against all normal test images):

| Features | small | medium | large |
|---|---:|---:|---:|
| Classical 112-D | 0.800 | 0.876 | 0.903 |
| Deep 1536-D | 0.942 | 0.975 | 0.983 |
| PCA 128-D | 0.932 | 0.965 | 0.980 |
| PCA 64-D | 0.919 | 0.956 | 0.974 |

- **Worst categories**: deep — screw 0.899, toothbrush 0.900, grid 0.913;
  classical — screw 0.704, capsule 0.732, metal_nut 0.784. Classical AUPRO falls
  to 0.524 (toothbrush) and 0.603 (metal_nut); deep AUPRO never below 0.822.

### 1.3 R1 — k-fold cross-validation of the normal training split

`python -m scripts.run_cv --categories carpet leather bottle metal_nut --seeds 42 43 --folds 5`
(40 folds; threshold from the held-out normal fold; `results/evaluation/cv/2440b62f0073/`):

| Category | AUROC (mean ± SD over 10 folds) | Balanced acc. | FPR at p95 |
|---|---:|---:|---:|
| carpet | 0.824 ± 0.002 | 0.722 | 0.339 |
| leather | 0.965 ± 0.002 | 0.633 | 0.725 |
| bottle | 0.997 ± 0.001 | 0.926 | 0.135 |
| metal_nut | 0.790 ± 0.020 | 0.720 | 0.091 |

Fold-to-fold variation is an order of magnitude smaller than between-category
variation, so results are not sensitive to the particular normal subset.
Balanced accuracy stays below AUROC because the validation percentile does not
transfer to test normals (same limitation as in the main study).

### 1.4 R3 — isolated distortion training (one corruption at a time)

`python -m scripts.run_isolated_distortion --categories carpet bottle --corruptions gaussian_blur gaussian_noise perspective rotation --severity 0.6`
(`results/evaluation/isolated/`). Train with the corruption, evaluate clean and corrupted:

| Category | Corruption | AUROC corrupted | AUROC clean |
|---|---|---:|---:|
| carpet | blur | 0.843 | **0.378** |
| carpet | noise | 0.710 | 0.762 |
| carpet | perspective | 0.681 | 0.838 |
| carpet | rotation | 0.722 | 0.695 |
| bottle | blur | 0.994 | 0.756 |
| bottle | noise | 0.944 | **0.418** |
| bottle | perspective | 0.979 | 0.994 |
| bottle | rotation | 0.992 | 0.974 |

Training with a distortion restores performance under that distortion but can
destroy clean detection (0.378, 0.418): distortion-specific training is not a
general substitute for multi-condition calibration.

### 1.5 R4/R5 — clustering and feature selection

`python -m scripts.run_feature_analysis --tasks selection clustering --categories carpet leather bottle metal_nut --max-train 120`
(`results/feature_analysis/`).

- **R4 (unsupervised):** k-means on PCA or ICA projections gives adjusted Rand
  index between -0.032 and 0.029 on all four categories — no usable global
  normal/defective separation, so patch-level modelling is required.
- **R5 (supervised relevance, uses test labels, never used to fit the detector):**
  random forest on pooled classical features reaches AUROC 0.949–1.000 with the
  top 5 of 224 pooled features (carpet 0.990, leather 1.000, bottle 0.949,
  metal_nut 0.969), i.e. a small subset carries most of the class signal.

### 1.6 Deep-feature ablation

`python -m scripts.run_feature_ablation --categories carpet bottle` (resumable;
`results/feature_ablation/feature_ablation.json`):

| Variant | carpet AUROC/AUPRO | bottle AUROC/AUPRO | dim | bank (MB) |
|---|---:|---:|---:|---:|
| layer2+layer3 (default) | 0.999 / 0.947 | 1.000 / 0.946 | 1536 | 1286 / 960 |
| layer2 only | 0.990 / 0.954 | 1.000 / 0.962 | 512 | 429 / 320 |
| layer3 only | 0.997 / 0.918 | 1.000 / 0.905 | 1024 | 214 / 160 |
| multi-scale 1.0+1.5 | 1.000 / 0.953 | 1.000 / 0.951 | 3072 | 2572 / 1920 |
| no neighbourhood pooling | 0.995 / 0.958 | 0.998 / 0.958 | 1536 | 1286 / 960 |

Layer2 and layer3 carry different information (layer2 better for maps, layer3
for image scores); multi-scale costs 2x memory for <=0.005 AUPRO; dropping
pooling improves maps but costs image AUROC.

### 1.7 Qualitative localisation figure

`python -m scripts.make_qualitative_figure` builds the finalist pipeline for four
categories (deep features on carpet and bottle, classical on screw and
metal_nut), takes the first anomalous test image, and renders input + ground
truth versus the predicted score map (`results/eda/figures/fig_qualitative.png`,
`results/qualitative/panels/` cache). It replaces the earlier 15-category example
grid, which overflowed the page and was clipped in the PDF.

### 1.8 Problem-to-solution framing in the report

The report now closes the loop on the framing document: the Introduction states the
solution and its success criteria, the Discussion assesses the pre-registered
objectives O1–O7 explicitly (O1, O2, O5, O6, O7 met; O3 partly met, three
categories instead of ten; O4 not met, macro AUROC 0.73–0.87 under moderate
corruptions), and the Conclusion follows problem → solution → evidence → verdict.

## 2. Considerations and decisions

- **Caching in the CV script.** Features are extracted once per
  (category, seed) and reused across folds. This is mathematically equivalent to
  re-extracting per fold except that the augmentation draw depends on the
  dataset index, which changes when a fold subset is built (`seed + idx` with
  subset positions). Verified with and without `--no-cache-features`; the
  difference is an augmentation draw, not leakage. Checkpointing after every
  fold keeps interrupted runs resumable.
- **R5 is supervised.** It uses test labels to rank features and is reported
  only as feature relevance, never to fit the one-nearest-neighbour bank. This is
  stated in the report.
- **Robustness remains descriptive.** One seed and four categories: the exact
  Wilcoxon test cannot reach p<0.05 with n=4, so it is reported as directional.
- **Discarded options** (see the report appendix table for the full list):
  - multi-scale features — rejected: 2x memory for <=0.005 AUPRO.
  - layer3-only — rejected as default: better image score but much worse AUPRO.
  - distortion-specific training as the general default — rejected: destroys
    clean detection on carpet/bottle.
  - global clustering as a detector — rejected: ARI ~ 0.
  - test-tuned F1 as a headline metric — rejected: uses test labels.
- **One seed for the 15-category benchmark.** Chosen for runtime; the
  three-seed held-out study and the 40-fold CV bound the variability, and the
  report states the scope explicitly.
- **Figure and float layout.** Appendices start on a fresh page, the Appendix A table is a non-floating `minipage` + `captionof` block so the caption can never be orphaned from its rows, and the per-category table is a single-column float placed next to its section instead of a page-filling `table*` at the end. The qualitative figure is a single-column figure sized to the IEEE column width.
- **Word budget.** The report is capped at 4,450 words; prose that duplicated
  numbers already in tables was compressed, and every remaining claim is backed
  by a result file.

## 3. Future work left pending

- **Held-out deep run.** Would test the deep branch on the eleven confirmation
  categories. Implementation: `scripts.run_experiments --feature deep` with the
  held-out list; ~2 h of GPU. Not done for time; the report lists it as a limitation.
- **Per-defect-type detector.** Calibrate thresholds per defect family (scratch
  and colour are the classical weak spot). Implementation: extend
  `scripts/run_experiments` with a per-defect-type threshold table; needs labels
  at validation time, which the protocol does not currently have.
- **Real degraded images.** The corruption study is synthetic; a real dataset
  (e.g. repeated captures under controlled lighting drift) would test external
  validity. Out of scope for this project.
- **Two-stage router (R6)** and **leave-one-category-out** exist as scripts
  (`scripts/run_two_stage.py`, `scripts/run_cross_category.py`) and are reported
  in earlier phase docs; they are not part of the headline claims.
