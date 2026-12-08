# Phase 1 — Data exploration (EDA)

- **Status:** 🟢 implemented, tested and **run on the full dataset** (15 categories); findings below come from `results/eda/eda_summary.md`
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

## 5. Findings (from `results/eda/eda_summary.md`)

- **Class balance.** 3,629 normal training images; test = 467 normal + 1,258 anomalous (**72.9%** anomalous). The anomalous share varies from **40.0%** (`transistor`) to **84.4%** (`pill`), so F1 depends on prevalence; AUROC/AUPRO remain threshold-free and balanced accuracy is reported alongside F1 (R2). (Table *Counts*.)
- **Defect types.** 1 type (`toothbrush`) to 8 (`cable`); `pill` and `zipper` have 7. Rare types make a single AUROC optimistic; per-defect-type breakdown is reported in Phase 6/7. (`fig_defect_types.png`.)
- **Defect sizes.** Median mask area spans **0.29%** (`screw`) to **7.93%** (`tile`). Global terciles: small ≤0.73%, medium ≤2.79%, large >2.79% (`size_bins.json`). `screw` is 98.3% small; `tile` 77.4% large; `capsule` 72.5% small. Small defects are where the 28-px classical window and the 8-px deep grid lose localisation — checked in the Phase 7 size-stratified error analysis. (`fig_defect_sizes.png`.)
- **Resolution.** Native images are 700² (`metal_nut`) to 1024²; most are 1024²; `grid`, `screw`, `zipper` are grayscale. Resizing to 256→224 (letterbox for objects) downscales by ~4×, so fine defects lose detail before feature extraction. (Table *Native resolution*.)
- **Texture vs object.** Texture categories have low non-stationarity (mean **0.041**) and low mean-image structure (**0.405**); objects have **0.398** and **0.902**. This is the data-level justification for the texture/object split (RQ1/H1) and for the orientation-preserving `per_type` augmentation policy. (`fig_characterization.png`.)
- **Separability (R4).** PCA/t-SNE projections separate normal and defective patches clearly in `leather` and `bottle`, and partially in `carpet` and `metal_nut`. Descriptive patch 1-NN AUROC (classic): carpet **0.848**, leather **0.993**, bottle **0.992**, metal_nut **0.942**; PC1+PC2 variance 25.5–48.9%. These are separability indicators, not detector results. (`fig_projection_classic_*.png`, `projection_stats_classic.json`.)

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
