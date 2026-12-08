# Phase 1 — Data exploration (EDA)

- **Status:** 🟢 tooling implemented and tested · 🟡 full run on the real dataset pending (numbers below are filled in from that run)
- **Issue:** #2 `[Phase 1][P1] Data exploration — EDA and visualizations`
- **Rubric:** Data exploration & processing (10)
- **Entry point:** `python -m scripts.run_eda` → `results/eda/`

## 1. Goal

Characterise MVTec AD before modelling and produce the visual evidence the report needs: how much data each category has, how the anomalies are distributed (types and sizes), what the images look like (resolution, texture vs object), and how separable normal and defective patches are in the feature spaces we use.

## 2. What the script does

| Scope item (issue #2) | Output | How it is computed |
|---|---|---|
| Counts per category (train/test, normal/anomaly) | `counts.csv`, `fig_counts.png`, table in `eda_summary.md` | file inventory of `train/good`, `test/good`, `test/<defect>`; also counts test images whose mask is missing |
| Defect-type distribution | `defect_types.csv`, `fig_defect_types.png` | images per defect type and category, with mask-area median/p90 and mean number of connected regions per type |
| Defect-size distribution (mask area) | `defect_sizes.csv`, `fig_defect_sizes.png`, `size_bins.json` | area fraction = defect pixels / image pixels at native mask resolution; connected regions via `scipy.ndimage.label`; global terciles define **small / medium / large** bins |
| Resolution statistics | `resolution.csv`, table in `eda_summary.md` | native `W×H` and colour mode of every image (header read only) |
| Texture-vs-object characterisation | `characterization.csv`, `fig_characterization.png` | on up to 40 train normals per category (resized to 256): intensity mean/std, colourfulness (Hasler & Süsstrunk), grey-level entropy, Sobel edge density, **non-stationarity** (CV of 4×4 block means) and **mean-image structure** (std of the mean image ÷ mean per-image std: high when parts are aligned, close to 0 for stationary textures) |
| PCA / t-SNE projections of features (supports R4) | `fig_projection_<feature>_<cat>.png`, `projection_stats_<feature>.json` | patch features (classic 112-D by default, `--feature deep` for WRN-50 `layer2+layer3`); `StandardScaler` + 2-D PCA **fitted on normal train patches only**; test-normal patches and defective patches (≥ 25 % of the patch inside the mask) projected; t-SNE on test patches (labels only colour the points) |
| Figures ready for the report | `results/eda/figures/` (committed, see `.gitignore` exception) | consistent palette (texture blue, object orange), validated for colour-vision deficiency; every figure has a table counterpart in `eda_summary.md` |
| Example images | `fig_examples.png` | one normal and one defective test image per category with the mask contour |

`eda_summary.md` is **generated**; regenerate it instead of editing. `eda_summary.json` holds every number.

## 3. Leakage and rigour notes

- EDA uses test labels and masks **only descriptively** (counts, sizes, colouring). Nothing is selected or tuned from them; no model, scaler, PCA or threshold used later is fitted here.
- In the projections, the scaler and PCA are fitted on **normal training patches only**; test patches are only transformed. t-SNE is unsupervised.
- The patch-level 1-NN AUROC in `projection_stats_*.json` is a descriptive separability indicator of the feature space at the chosen patch-labelling threshold (`--defect-fraction`). It is **not** a detector result and must not be compared with the image AUROC of the pipeline.
- The size bins are terciles over **all** anomalous test images (pooled). They stratify the later error analysis (Phase 7: detection rate vs defect size); they are not used for fitting.
- Fixed seed (`--seed 42`) for subsampling, PCA and t-SNE.

## 4. How to run

```bash
# Full EDA: 15 categories, classic-feature projections on the 4 dev categories (CPU, minutes)
python -m scripts.run_eda

# Deep-feature projections (GPU recommended; downloads WRN-50 weights once)
python -m scripts.run_eda --feature deep --projection-categories carpet leather bottle metal_nut

# Statistics and figures only (fast)
python -m scripts.run_eda --no-projections
```

Tested with `pytest tests/test_eda.py` on a synthetic dataset with the MVTec folder layout (counts, size bins, window/mask alignment, classic and deep projection paths).

## 5. Findings (fill in from `results/eda/eda_summary.md` after the run)

> Do not write numbers here that are not in `eda_summary.md` / `eda_summary.json`. Each bullet should cite the figure or table it comes from.

- [ ] **Class balance:** training is normal-only; anomalous share of each test set (table *Counts*). Consequence for metrics: AUROC/AUPRO are threshold-free; F1 depends on the test prevalence → report balanced accuracy too (R2).
- [ ] **Defect types:** number of types per category and the most frequent ones (`fig_defect_types.png`); categories with many rare types are harder to summarise with one AUROC → per-defect-type breakdown in Phase 6/7.
- [ ] **Defect sizes:** median and spread per category; tercile edges (`size_bins.json`); which categories are dominated by small defects (`fig_defect_sizes.png`). Expectation to check: small defects are where the classic 28-px windows and the 8-px deep grid lose localisation.
- [ ] **Resolution:** native sizes per category (table *Native resolution*); all images are resized to 256 → 224 (or letterboxed for objects), so the downscale factor per category tells how much detail is lost before feature extraction.
- [ ] **Texture vs object:** do textures cluster at low non-stationarity / low mean-image structure and objects at high values (`fig_characterization.png`)? This is the data-level justification of the texture/object split used in RQ1/H1 and of the `per_type` augmentation policy (objects keep orientation).
- [ ] **Separability (R4):** in which categories defective patches leave the normal cloud in PCA/t-SNE and which overlap (`fig_projection_*`); patch 1-NN AUROC per category, classic vs deep.

## 6. Design decisions (no experiments run yet)

These are choices made when writing the script, not experimental results. Once the EDA is run, add a separate "Experiments tried & discarded" table if any setting is changed after looking at the output (e.g. a different `--defect-fraction`).

| Alternative considered | Decision | Why |
|---|---|---|
| Size bins per category (terciles within each category) | **global** terciles instead | per-category bins make "small" mean different physical sizes across categories, which breaks the pooled error analysis; per-category spread is still shown in `fig_defect_sizes.png` |
| Labelling a patch as defective if *any* mask pixel falls inside | **≥ 25 % coverage** instead (`--defect-fraction`) | windows touching the mask border with a few pixels are visually normal and blur the normal/defect contrast; the threshold is a CLI flag so the sensitivity can be reported |

## 7. Links

- Script: `scripts/run_eda.py` · tests: `tests/test_eda.py`, `tests/conftest.py`
- `docs/PROBLEM_FRAMING.md` (RQ1/H1 texture vs object) · `docs/PROJECT_STANDARDS.md`
- Feeds: Phase 4 (R4 clustering), Phase 6/7 (per-defect and size-stratified error analysis), report *Data* section.
