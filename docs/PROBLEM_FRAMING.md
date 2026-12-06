# Problem Framing (finalized) — Robust and Efficient One-Class Anomaly Detection on MVTec AD

> Source of truth for the report's **Problem formulation** (15 pts, target 5/Excellent). Supersedes the Supervision-1 draft (`docs/PRO1 Problem Formulation …docx`); the deltas and decisions are summarised in §12–§13. The phase tracker lives in `docs/PROJECT_STATUS.md`.

> **Notation — professor recommendations.** `R1–R6` are the *professor's* recommendations: **R1** cross-validation, **R2** balancing + balanced accuracy, **R3** isolated distortion-type experiments, **R4** unsupervised PCA/ICA clustering, **R5** automated feature selection (DT/XGBoost), **R6** two-stage router pipeline. They are tagged **(professor recommendation R#)** wherever they are used in this document.

---

## 1. Problem and motivation (why it matters)

Industrial visual inspection must **detect and localize** surface and structural defects on manufactured parts. Defective samples are rare, diverse, and expensive to label, so supervised defect classification is impractical. The standard formulation is **one-class anomaly detection (OCAD)**: fit a model on defect-free images only, then flag and localize anything that deviates from normality.

Two deployment realities are usually under-served by the literature. (i) **Cost:** state-of-the-art patch-memory methods (PatchCore, PaDiM, SPADE) store high-dimensional CNN patch features, so memory and inference time grow with feature dimension and bank size—critical for edge devices next to a line. (ii) **Acquisition shift:** real cameras and lighting drift (blur, noise, exposure, slight perspective/pose). Benchmarks such as MVTec AD are evaluated on clean, controlled images, so it is unclear how much each detector family degrades when acquisition is imperfect.

This matters for **reliability** (missed defects carry safety and quality costs), **cost** (edge memory/time budgets), and **reproducibility** (practitioners need evidence, not a single clean-number victory). The project therefore characterizes the **accuracy–robustness–cost trade-off** across feature families and compression levels under a strict one-class protocol, and identifies configurations that stay within a defined tolerance at a fraction of the cost.

## 2. Specific technical challenge / limitation of existing methods

The literature optimizes **clean-image AUROC per category** and rarely reports, jointly and under a held-constant pipeline:

1. the real gap between **handcrafted** texture descriptors (cheap, low-dimensional, no training) and **frozen pretrained CNN** features for both detection *and* localization;
2. **robustness** of each family to controlled acquisition corruptions and combined scenarios;
3. the **compression frontier** (PCA dimensionality, k-center coreset) between full-bank cost and retained quality.

Because previous comparisons often change the detector, the split, or the preprocessing together with the features, the observed differences are confounded. **The challenge is to isolate the contribution of the representation and of compression, so that differences are attributable to the features rather than to the rest of the pipeline**, and to explain *where* (texture vs object, defect size) and *why* each family succeeds or breaks under shift.

## 3. Learning setting (formal)

- **Task:** one-class / semi-supervised anomaly **detection and localization**.
- **Training:** per category, `D_train = {x_i}` of **normal images only**; no defect label is used to fit or tune any model or hyperparameter.
- **Test:** normal and anomalous images; pixel masks are used **only for evaluation**.
- **Category is known at test time** (standard MVTec protocol); open-set/cross-category routing is out of scope (§9).

## 4. Inputs, outputs, dataset

- **Input:** a single RGB image, resized to 256 px and cropped to 224 px (letterbox for object categories to avoid cropping edge defects).
- **Outputs:** (a) an **image-level anomaly score** for normal/defective decision; (b) a **pixel-level anomaly map** for localization.
- **Dataset:** MVTec AD — 15 categories (5 texture, 10 object), ~3,600 normal training images, ~1,700 test images with pixel-level ground-truth masks.

## 5. Assumptions

- Training images are genuinely defect-free and representative of normal appearance.
- On the clean baseline, the test normal distribution matches the training acquisition (same camera/lighting/pose).
- The tested corruptions are plausible, monotone proxies of real acquisition shift; severity is a controlled knob, not a calibrated physical model.
- A frozen ImageNet-pretrained backbone transfers usefully to industrial textures/objects (justified empirically by layer/scale ablations, §8).
- Ground-truth masks are accurate enough to compute pixel AUROC and AUPRO.

## 6. Constraints

- No defect labels during training; no backbone fine-tuning (frozen, justified by ablation, not assumed).
- Single GPU; fixed seeds; config-driven, deterministic, reproducible runs.
- No external/web data; the core pipeline is implemented by the team (not a black-box library) to demonstrate competence.
- Report 2750–4450 words with ≥5 peer-reviewed ML references.

## 7. Research questions and hypotheses

- **RQ1 — Representation.** With the detector, split, and preprocessing held constant, how large is the gap between handcrafted (LBP/GLCM/HOG/Gabor/HSV) and frozen-CNN (WideResNet-50 `layer2+layer3`) patch features for image AUROC and pixel AUPRO, and does it differ between texture and object categories?
  **H1:** handcrafted features are competitive on textures but fall clearly behind on objects; the gap is larger in localization than in image-level detection.
- **RQ2 — Robustness to acquisition shift.** How much do image AUROC and pixel AUPRO of each family degrade under individual acquisition corruptions (blur, noise, perspective, photometric) and under combined deployment scenarios?
  **H2:** deep features are more robust to photometric/geometric shifts; classical features degrade faster under blur/noise; a hybrid is at least as robust as its best branch.
- **RQ3 — Compression / efficiency.** To what extent can deep patch features and the memory bank be compressed (PCA 128/64; k-center coreset) before image AUROC/AUPRO drop beyond a tolerance, and what memory/time savings result?
  **H3:** a coreset retains ≥95% of full-bank image AUROC at ≤10% of the bank memory.
- **RQ4 — Hybrid fusion (secondary).** Does fusing classical + deep evidence improve over the best single branch, and at what memory/compute cost?
  **H4:** fusion helps mainly on textures (where classical is strong) and is neutral-to-negative on objects.
- **Secondary analysis.** (a) error analysis by defect **size/type**; (b) unsupervised **clustering separability** of normal vs defective features **(professor recommendation R4)**; (c) **feature importance** by tree models → top-k retraining **(professor recommendation R5)**. These support RQ1/RQ4 and the rubric's "feature analysis" requirement.

## 8. Objectives and measurable success criteria

| # | Objective | Success criterion (target) |
|---|---|---|
| O1 | Evaluate all feature families on **all 15 categories**, grouped texture/object | Report image AUROC, pixel AUROC, AUPRO, F1 per group and overall |
| O2 | Establish the deep baseline | Mean image AUROC ≥ 0.95 overall |
| O3 | Characterize compression frontier | Coreset at ≤10% memory with **≤1 pt** image-AUROC drop (≥95% retention) on ≥10/15 categories |
| O4 | Quantify robustness | Report ΔAUROC/ΔAUPRO per corruption/scenario; deep or hybrid keeps ≥0.90 image AUROC under moderate corruptions (severity ≤0.6) on ≥10/15 categories |
| O5 | Statistical rigor | k-fold **mean ± std** and **paired Wilcoxon** (α = 0.05) for family comparisons |
| O6 | Reproducibility | Fixed seeds; `README` reproduces headline numbers from config in one command |
| O7 | Error analysis | Detection rate vs defect-area bins and per-defect-type AUROC |

These replace the draft's "proposed, to confirm" thresholds with concrete, testable targets; several are already partially met (see tracker) and the rest define the remaining work.

## 9. Scope and non-goals

**In scope:** feature-family comparison; compression (PCA, coreset); classical + deep + hybrid detectors; robustness under controlled corruptions and combined scenarios; image + pixel metrics; statistical validation; error analysis; clustering and feature-importance analyses.

**Out of scope (explicit):** model deployment/serving; supervised defect *classification* (defect types known at test); open-set/cross-category generalization and domain adaptation; synthetic defect generation (CutPaste/DRAEM); the two-stage category-router pipeline **(professor recommendation R6)** — noted as future work because it changes the standard MVTec protocol; 3D/multimodal/temporal inspection.

## 10. Limitations and threats to validity

- **Synthetic shift:** corruptions approximate, but do not fully reproduce, real acquisition drift; severity is heuristic.
- **Single dataset:** MVTec AD only; results may not transfer to other domains.
- **Known category at test:** not an open-set system; the router variant is future work.
- **Backbone bias:** frozen ImageNet features may encode biases; mitigated but not eliminated by layer/scale ablations.
- **Coreset stochasticity:** k-center selection depends on initialization/seed; reported with fixed seeds and averaged where relevant.
- **Metric dependence:** pixel AUROC/AUPRO depend on mask quality and thresholding (AUPRO integrates up to an FPR limit); reported transparently.
- **Compute:** single-GPU budget constrains the number of repeats and the full corruption × category grid.

## 11. Alternatives considered (framings) — pros/cons and decision

| Option | Framing | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A** | Feature-representation trade-off only (current draft: handcrafted vs deep, compression) | Clean, fair, already implemented; low risk | Ignores robustness (our strongest asset); SRP not implemented; risks "just comparing features" | **Absorbed as RQ1 + RQ3** |
| **B** | **Accuracy–robustness–cost joint trade-off** (recommended) | Matches implemented robustness/scenarios/coreset/fusion; specific gap; measurable; strong for Evaluation/Discussion | Broader; needs 15-cat × corruption grid (compute) | **PRIMARY framing** |
| **C** | Efficiency-first (coreset/PCA Pareto only) | Sharp, highly measurable | Underuses robustness work; narrower contribution | Sub-axis (RQ3) |
| **D** | Cross-category generalization / domain adaptation | High novelty | Not implemented; high risk/time | Future work |
| **E** | Two-stage router (category → detector) | Deployment realism | Changes benchmark protocol; extra scope **(professor recommendation R6)** | Future work |

**Decision:** adopt **B** as the primary framing, with **A** (RQ1) and **C** (RQ3) as first-class sub-axes and **D/E** explicitly out of scope. This keeps the framing aligned with what is built and with the **professor's** evaluation-focused recommendations (R1–R6), instead of promising unimplemented methods.

## 12. Changes from the Supervision-1 draft

1. **Added RQ2 (robustness / acquisition shift)** as a first-class question — it was absent but is fully implemented (14 corruptions, 6 scenarios).
2. **Compression broadened** to PCA **and** k-center coreset (coreset implemented; Sparse Random Projection retained only as an optional ablation, see §13).
3. **Scope raised to all 15 categories** (the draft left 6 as an option) to satisfy "comprehensive" in the rubric.
4. **Success criteria made concrete** (O2–O5) instead of "proposed, to confirm".
5. **Hybrid fusion** added as RQ4 (implemented) and **secondary analyses** aligned to the professor's recommendations R4/R5.
6. **Supervisor questions resolved into decisions** (see §13).
7. **Explicit non-goals and limitations** added to prevent scope creep and to pre-empt rubric criticism.

## 13. Resolved decisions (former supervisor questions)

- **Frozen pretrained backbone acceptable?** Yes — justified by problem fit, held-constant comparison against handcrafted features, and layer/scale ablations (rubric explicitly accepts justified, ablated model features).
- **6 vs 15 categories?** Target **all 15**; texture/object grouping for reporting. (Fallback subset only if compute proves infeasible, reported honestly.)
- **Use `anomalib` or implement?** Implement the core pipeline (feature extraction, memory bank, k-NN/coreset, scoring) ourselves to demonstrate competence; use standard libraries (sklearn, skimage, torch) for building blocks.
- **Are two RQs enough?** Use RQ1–RQ3 (+ secondary RQ4) so each maps to a rubric criterion and to implemented functionality.
- **Sparse Random Projection?** Optional ablation (sklearn `SparseRandomProjection`, low cost); if time is short it is reported as "considered, not adopted", with PCA + coreset as the compression study.

## 14. Rubric self-check — Problem formulation → 5 (Excellent)

| Excellent requirement | Where addressed |
|---|---|
| Specific technical challenge / limitation of existing methods | §2 (confounded comparisons; robustness & cost under-characterized) |
| Learning setting, inputs, outputs, assumptions, constraints | §3, §4, §5, §6 |
| Precise research questions / hypotheses | §7 (RQ1–RQ4, H1–H4) |
| Measurable objectives and success criteria | §8 (O1–O7, concrete thresholds) |
| Why the problem is important | §1 (reliability, cost, reproducibility) |

## 15. References (peer-reviewed; expand in the report)

- Bergmann et al. (2019). *MVTec AD: A comprehensive real-world dataset for unsupervised anomaly detection.* CVPR.
- Roth et al. (2022). *Towards total recall in industrial anomaly detection (PatchCore).* CVPR.
- Defard et al. (2021). *PaDiM: A patch distribution modeling framework for anomaly detection and localization.* ICPR Workshops.
- Cohen & Hoshen (2020). *Sub-image anomaly detection with deep pyramid correspondences (SPADE).* arXiv:2005.02357.
- Gudovskiy et al. (2022). *CFLOW-AD: Real-time unsupervised anomaly detection with localization via conditional normalizing flows.* WACV.
- Ojala et al. (2002). *Multiresolution gray-scale and rotation invariant texture classification with LBP.* IEEE TPAMI.
- Haralick et al. (1973). *Textural features for image classification.* IEEE Trans. SMC.
- Zagoruyko & Komodakis (2016). *Wide residual networks.* BMVC.
- Chen & Guestrin (2016). *XGBoost: A scalable tree boosting system.* KDD. *(professor recommendation R5)*
- van der Maaten & Hinton (2008). *Visualizing data using t-SNE.* JMLR. *(professor recommendation R4)*
- Hyvärinen & Oja (2000). *Independent component analysis: algorithms and applications.* Neural Networks. *(professor recommendation R4)*
