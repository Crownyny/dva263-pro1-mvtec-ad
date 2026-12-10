# MVTec AD — One-Class Anomaly Detection (DVA263 PRO1)

One-class anomaly **detection and localization** on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset. Models are trained on **normal images only**; anomaly scores are patch distances to a memory bank of normal patches (PatchCore-style). The project compares **classical** (LBP/GLCM/HOG/Gabor/HSV), **deep** (frozen WideResNet-50-2, `layer2+layer3`) and **hybrid** feature families under a held-constant pipeline, adds compression (PCA, k-center coreset), and studies robustness to acquisition corruptions and combined scenarios.

## Repository structure

```
.
├── configs/default.json          # dataset path, categories, preprocessing, hyperparameters
├── docs/
│   ├── ARCHITECTURE.md           # ports/adapters design (A/B/C + D/E add-ons)
│   ├── PLAN.md                   # working narrative log
│   ├── PROBLEM_FRAMING.md        # research problem, RQs, objectives (report Introduction source)
│   ├── PROJECT_STANDARDS.md      # mandatory documentation + scientific rigor
│   ├── PROJECT_STATUS.md         # phase tracker + rubric mapping
│   └── phases/                   # one doc per closed phase
├── notebooks/
│   ├── MVTecAD_Anomaly_Detection_Notebook.ipynb
│   └── MVTecAD_Anomaly_Detection_Presentation.ipynb
├── report/                       # final report (DVA263_PRO1_Group_Id) goes here
├── results/                      # JSON metrics (PNGs are regenerable and gitignored)
├── scripts/                      # entry points, run as modules: python -m scripts.<name>
├── src/                          # library: features, detectors, metrics, pipeline, ports, registry, routers
├── tests/test_ports.py           # adapter/pipeline checks (pytest-compatible)
├── MVTecAD/                      # dataset (gitignored; not committed)
├── requirements.txt
├── requirements-dev.txt
├── requirements-lock.txt        # exact environment used for the reported results
├── setup_env.sh
└── .gitignore
```

## Requirements

- Python 3.10+ (the project virtualenv was built with 3.14).
- Minimum versions are listed in `requirements.txt`; `requirements-lock.txt` records the exact environment used for the reported results (torch, torchvision, scikit-learn, scikit-image, numpy, scipy, pandas, matplotlib, joblib, tqdm, ipykernel).

```bash
# Option A — automated setup (creates .venv, installs deps, registers Jupyter kernel)
bash setup_env.sh

# Option B — manual
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dataset

Download MVTec AD from the official page and extract it so the layout is:

```
MVTecAD/<category>/{train/good, test/<defect_type>, ground_truth/<defect_type>}
```

The dataset is **not** committed (`.gitignore`). The expected 15 categories are: carpet, grid, leather, tile, wood (texture); bottle, cable, capsule, hazelnut, metal_nut, pill, screw, toothbrush, transistor, zipper (object).

## Quick start

Runners live in `scripts/` and **must be executed as modules from the repository root** (so `from src...` and the relative paths `./MVTecAD`, `./results` resolve):

```bash
source .venv/bin/activate

# Main pipeline, two categories (fast)
python -m scripts.run_experiments --categories carpet bottle

# All 15 categories from configs/default.json
python -m scripts.run_experiments

# Detector-family comparison (kNN, coreset, Mahalanobis, OCSVM, IForest, static, fusion)
python -m scripts.run_phase3 --category bottle

# Robustness under acquisition corruptions and combined scenarios
python -m scripts.run_robustness --category bottle
python -m scripts.run_scenarios --category carpet

# Phase 1 — exploratory data analysis (tables + figures under results/eda/)
python -m scripts.run_eda

# Phase 2 — preprocessing study: pending held-out / deep / corrupted runs + analysis
bash scripts/phase2_pending.sh

# Evaluation analyses used in the report
# (a) 15-category benchmark, one category at a time (resumable), then aggregate
for c in carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper; do
  python -m scripts.run_experiments --categories "$c" --output-dir "results/full15/$c"
done
python -m scripts.analyze_full15       # -> results/full15/summary_full15.{json,csv}
python -m scripts.analyze_defect_size  # -> results/full15/size_analysis.json (AUROC by defect-size tercile)

# (b) R1 cross-validation over the normal training split (threshold from the held-out fold).
#     Run once per representation; the 1-NN bank stays on GPU unless --detector-device cpu.
python -m scripts.run_cv --categories carpet leather bottle metal_nut --seeds 42 43 --folds 5 --feature classic
python -m scripts.run_cv --categories carpet leather bottle metal_nut --seeds 42 43 --folds 5 --feature deep

# (c) R4/R5 feature analysis (clustering + random-forest importance / top-k retraining)
python -m scripts.run_feature_analysis --tasks selection clustering \
    --categories carpet leather bottle metal_nut --max-train 120

# (d) R3 isolated-distortion training (one corruption at a time)
python -m scripts.run_isolated_distortion --categories carpet bottle \
    --corruptions gaussian_blur gaussian_noise perspective rotation --severity 0.6

# (e) Deep-feature ablation (layers, multi-scale, neighbourhood pooling); resumable
python -m scripts.run_feature_ablation --categories carpet bottle

# (f) Robustness across families and profiles (needs the corrupted sweeps in results/preprocessing/)
python -m scripts.analyze_robustness_families   # -> robustness_families.json (mean±SD over seeds, Holm-corrected Wilcoxon)
```

## Reproduce headline numbers

```bash
# Default preprocessing is `standard` augmentation + `per_type` policy (frozen after held-out confirmation).

# Deep features + 1-NN on carpet     -> image AUROC ~0.9988
python -m scripts.run_pipeline --category carpet --feature deep --detector knn --no-pixel

# Classic descriptors + kNN on carpet -> image AUROC ~0.8210
python -m scripts.run_pipeline --category carpet --feature classic --reducer standardize --detector knn --no-pixel
```

Results are written under `results/` (override with `--output-dir`); metrics are saved as JSON.

## Add-on framings (extensions)

```bash
# D — leave-one-category-out (generalization to an unseen category)
python -m scripts.run_cross_category --held-out bottle --feature classic --reducer standardize --no-pixel

# E — two-stage: category router -> per-category detector (professor recommendation R6)
#     Routed scores are calibrated per category (z-score from a held-out normal split),
#     so the pooled score is comparable across categories.
python -m scripts.run_two_stage --categories carpet leather bottle metal_nut grid --feature deep --no-pixel
```

These are documented extensions (see `docs/ARCHITECTURE.md`), not the main benchmark.

## Report

The IEEE conference report is in `report/`:

- `report/DVA263_PRO1_Group_3.tex` — IEEEtran source (authoritative).
- `report/DVA263_PRO1_Group_3.pdf` — compiled with `tectonic`.
- `report/DVA263_PRO1_Group_3.docx` — generated with pandoc.

Rebuild all three:

```bash
pip install -r requirements-dev.txt   # pypandoc, python-docx
python report/build_report.py
```

The PDF engine is `tectonic` (self-contained LaTeX); install it separately if absent. 

## Tests

```bash
pip install -r requirements-dev.txt   # pytest
pytest tests/                          # or: python tests/test_ports.py
```

## Reproducibility & integrity

- Fixed seed in `configs/default.json` (`seed`), config-driven runs, deterministic transforms.
- **No data leakage:** scaler / PCA / coreset / threshold are fitted on normal training patches only; the test set is never used for fitting or tuning; augmentation is train-only.
- Fair baselines: detectors are compared on the same features and split.

## Documentation

- `docs/PROJECT_STANDARDS.md` — mandatory documentation and scientific-rigor standards.
- `docs/PROJECT_STATUS.md` — phase tracker mapped to the course rubric.
- `docs/PROBLEM_FRAMING.md` — problem, research questions, objectives, success criteria.
- `docs/ARCHITECTURE.md` — pipeline design and how D/E plug in.
- `docs/PLAN.md` — narrative implementation log.
- `docs/phases/` — per-phase completion records.

## Acknowledgements

Dataset: Bergmann et al., *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. Method inspiration: Roth et al., *PatchCore*, CVPR 2022.
