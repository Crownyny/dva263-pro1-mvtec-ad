# Phase 2 — Preprocessing: Implementation & Rigorous Validation Plan

- **Status:** PLAN (not implemented yet)
- **Maps to rubric:** "Data exploration and data processing" (10 pts, target 5/Excellent) — overlaps Phase 1 (EDA). This plan focuses on preprocessing, noise handling and leakage.
- **Companion:** `docs/PROJECT_STATUS.md`, `docs/PROBLEM_FRAMING.md`, `docs/ARCHITECTURE.md`.

## 0. Objective

Determine, with **controlled and bias-aware** experiments, which preprocessing configuration maximizes detection/localization quality and robustness at an acceptable cost, **without data leakage**, and justify every choice. "Preprocessing" covers: resolution/cropping, geometry/padding, train-only augmentation, restoration, and normalization.

## 1. Preprocessing research questions

- **PQ1 Resolution.** Does a higher input resolution improve pixel AUROC / AUPRO (fine defects) and at what memory/time cost?
- **PQ2 Geometry.** Letterbox (aspect-preserving) vs resize+center-crop vs full-resize — effect per type (texture vs object) and on border defects.
- **PQ3 Padding.** Letterbox fill (black / reflect / edge / mean) — effect on border false positives.
- **PQ4 Augmentation.** Profile (`none` / `standard` / `industrial`) and policy (global geometric vs per-type) — clean quality vs robustness trade-off.
- **PQ5 Restoration.** Deterministic chain (`none` / `clahe` / `unsharp` / combos) — helps or destroys subtle defects, on clean and corrupted test.
- **PQ6 Normalization.** ImageNet stats for the frozen backbone; how to keep it correct for future backbones (DINOv2/CLIP).
- **PQ7 Partitioning/threshold.** How much optimism does test-threshold F1 introduce; what is the honest F1 with a normal-only validation threshold.

## 2. Design principles (bias-aware by construction)

1. **Pre-registration.** Freeze factors, levels, metrics and the decision rule (§8) *before* running. Report **all** configs tried (appendix), not only winners.
2. **Never tune on test.** Split categories into a **dev set** (screening) and a **held-out set** (one-shot confirmation). Select on dev, freeze, confirm once on held-out; do **not** re-tune on held-out.
3. **Detector-agnostic conclusions.** Evaluate preprocessing on **≥2 fixed pipelines** (deep + kNN; classic + kNN) and check that the *ranking* of configs is stable. A choice that only helps one detector is flagged, not generalized.
4. **Macro averaging.** Report the **mean over categories** (not pooled patches/images) so large categories do not dominate; also report texture vs object groups.
5. **Threshold-free primary metrics.** Image AUROC, pixel AUROC, AUPRO are primary. F1 only at a threshold chosen on **normal-only validation**; also report "oracle" F1 to quantify optimism.
6. **Iso-cost reporting.** Report memory and time per image; compare configs at iso-budget or as an accuracy–cost Pareto, never quality without cost.
7. **Strict leakage controls** (§5). Fit-free preprocessing or fit on train/val normals only; augmentation train-only; no test-time augmentation.
8. **Reproducibility.** Fixed seeds, deterministic transforms, config hash + git commit stored with every result.

## 3. Bias & validity control

| Bias | Risk | Mitigation | Reported as |
|---|---|---|---|
| Test-set leakage / selection bias | Inflated results | Dev vs held-out categories; select on dev; freeze; one-shot confirmation | Both dev and held-out; no post-hoc re-tuning |
| Category sampling bias | Object categories dominate | Stratified dev set (2 texture + 2 object); macro averages | Texture/object group means |
| Seed / augmentation variance | Lucky single run | ≥3 seeds; mean ± std; deterministic per-sample aug | mean ± std across seeds |
| Detector-specificity | Conclusion tied to one detector | Two fixed detectors; ranking-stability check | Per-detector table + agreement |
| Threshold optimism | F1 too high | Threshold from normal-only val percentile; AUROC/AUPRO primary | "operational F1" vs "oracle F1" |
| Compute confound | Quality gains from budget only | Report memory/time; Pareto / iso-budget | Accuracy vs cost curves |
| Multiple comparisons | False positives among many configs | Limited pre-registered factors; Holm–Bonferroni; effect sizes | Adjusted p-values + CIs |
| Fit leakage | Scaler/PCA/coreset/threshold leak | Fit on train (or train+val normals) only | Leakage checklist (§5) |
| Split overlap | Val image in train | Disjoint, recorded indices; official test untouched | Split manifest |
| Mask/annotation bias | Pixel metrics wrong | Official masks; mask-coverage validation | Mask coverage report |
| Object-semantics bias | Flips/rotations of objects | Per-type augmentation policy | Per-type ablation |
| Padding-region bias | Border FPs from black padding | Mask excludes padding; border-region analysis | Border vs interior metrics |
| Synthetic-corruption overfitting | Tuning to simulated corruptions | Calibrate severities; evaluate **clean vs corrupted**; treat corruptions as a proxy | Clean vs corrupted table |
| Clean-only discard bias | Discarding configs that help under degradation | Final discard only with both clean **and** corrupted evidence | Per-config clean/corrupted |
| Cherry-picking | Only winners reported | Frozen decision rule; full appendix | All configs table |
| Domain/dataset bias | Over-generalization | Single dataset stated as limitation | Threats to validity |

## 4. Factors and levels (pre-registered)

| Factor | Levels | Current default |
|---|---|---|
| Resolution (crop) | 224 (256→224), 384, 512 | 224 |
| Geometry | center-crop, letterbox-objects, letterbox-all, full-resize | letterbox-objects |
| Padding fill | black(0), reflect, edge, mean | black |
| Augmentation profile | none, standard, industrial | industrial (to change) |
| Augmentation policy | global-geometric, per-type (textures full / objects mild) | global-geometric |
| Restoration | none, clahe, unsharp, clahe+unsharp, denoise+clahe+unsharp | none |
| Normalization | ImageNet (WRN), backbone-native (future) | ImageNet |

**Fixed controls:** primary = deep WideResNet-50-2 (`layer2+layer3`, 1536-D) + kNN; secondary = classic 112-D + StandardScaler + kNN. Optional stability check: deep + coreset.
**Design:** one-factor-at-a-time first, then a small factorial for `resolution × geometry` and `profile × policy`.

## 5. Data partitioning & leakage checklist

- **Partitioning:** train normals (fit) → normal **validation** subset (threshold + preprocessing selection) → official **test** (untouched until final).
- **Dev / held-out categories (stratified, frozen now):**
  - **Dev:** `carpet`, `leather` (texture) + `bottle`, `metal_nut` (object).
  - **Held-out:** `grid`, `tile`, `wood` (texture) + `cable`, `capsule`, `hazelnut`, `pill`, `screw`, `toothbrush`, `transistor`, `zipper` (object).
- **Leakage checklist:** [ ] scaler/PCA/coreset fit on train normals only · [ ] threshold from normal-only val · [ ] augmentation train-only · [ ] no test-time augmentation · [ ] geometric transform identical for image and mask · [ ] dev/held-out disjoint · [ ] residual images never used for fitting.

## 6. Metrics & statistical analysis

- **Primary:** image AUROC, pixel AUROC, AUPRO (FPR limit 0.3); **macro mean over categories**.
- **Secondary:** F1 at validation-selected threshold; "oracle" F1 (test-optimal) to quantify optimism; memory (MB) and time per image.
- **Repeats:** ≥3 seeds per (config, category).
- **Statistics:** per-category mean ± std; **paired Wilcoxon** on per-category means between configs; **Holm–Bonferroni** correction; **bootstrap 95% CI over categories**; effect size (mean difference).
- **Stability:** rank correlation (Spearman) of configs across the two detectors.

## 7. Experimental phases & gates

- **P0 — Correctness & leakage (code, low cost).** Add normal-only val split; threshold from val percentile; default `augment_profile=standard`; per-type augmentation policy; integrity checks (image readability, mask coverage); build the sweep/analysis tooling. **Gate G0:** current baseline regression unchanged (`carpet` deep 0.9992, classic 0.7829).
- **P1 — Dev OFAT sweep.** 4 dev categories × factor levels × 3 seeds. **Gate G1:** stats + detector-stability computed. Discards are **provisional** until the corrupted-test check (P3).
- **P2 — Held-out confirmation.** Shortlist ≤3 configs, freeze, run on the 11 held-out categories × 3 seeds; finalists also evaluated on a **corrupted test** (initial robustness screen). **Gate G2:** one-shot confirmation (if it fails, report honestly; no re-tuning).
- **P3 — Interactions & robustness.** Factorial for key pairs; full **clean vs corrupted** evaluation for the chosen augmentation/restoration; permanent discard only with **both** axes. **Gate G3.**
- **P4 — Synthesis.** Full-15 descriptive table (chosen config vs baseline), plots, phase doc, report section. **Gate G4.**

## 8. Pre-registered decision rule

Select on **dev** the config maximizing **macro-mean AUPRO** (3 seeds) subject to (i) image AUROC within 1 std of the dev best and (ii) memory/time within budget (or on the Pareto frontier). Tie-break by **parsimony** (lower resolution / fewer steps). Freeze, then confirm once on held-out. Do not re-tune after confirmation.

## 9. Reproducibility & tooling

- `scripts/run_preprocessing_sweep.py` — iterate configs × categories × seeds; `--split {dev,heldout,all}`; `--resume`; stores config hash + git commit; JSON under `results/preprocessing/<study>/`.
- `scripts/analyze_preprocessing.py` — aggregation, Wilcoxon/Holm, bootstrap CI, plots (factor curves, Pareto).
- Config additions: `inputs.{resolution,geometry,padding}`, `augmentation.{profile,policy}`, `restoration.steps`, `validation.{val_ratio,threshold_percentile}`.
- Determinism: `set_seed` + `configure_determinism`; deterministic per-sample augmentation; CUDA nondeterminism noted.

## 10. Threats to validity

Single dataset (MVTec AD); synthetic corruptions are proxies; dev/held-out category split reduces but does not eliminate selection bias; compute budget limits repeats; frozen-ImageNet backbone bias; some CUDA ops are not bit-deterministic.

## 11. Deliverables

Code (P0 tooling + fixes), results JSON + plots, `docs/phases/PHASE_2_preprocessing.md` (completion doc), report section with tables/visuals, updated `configs/default.json`.

## 12. Links

- `docs/PROJECT_STATUS.md` — phase tracker (Phase 1/2, R1–R3).
- `docs/PROBLEM_FRAMING.md` — RQ2 (robustness), objectives O1–O7.
- `docs/ARCHITECTURE.md` — composable pipeline used for the sweep.
