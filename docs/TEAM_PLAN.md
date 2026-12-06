# Team Plan — DVA263 PRO1 (MVTec AD one-class anomaly detection)

> Two-person plan. Source of truth for phases: `docs/PROJECT_STATUS.md`. Project standards (documentation + rigor): `docs/PROJECT_STANDARDS.md`.
> This document answers: **who does what, how we collaborate, and how to describe current work + what remains.**

## 0. One-paragraph project description (elevator pitch)

We build and evaluate a **one-class anomaly detection and localization** pipeline on **MVTec AD**: models are trained on **normal images only** and score patches by their distance to a memory bank of normal patches (PatchCore-style). We compare **classical** (LBP/GLCM/HOG/Gabor/HSV), **deep** (frozen WideResNet-50-2) and **hybrid** features under a held-constant pipeline, add compression (PCA, k-center coreset), and study **robustness to acquisition corruptions** and **cost**. The goal is a rigorous, reproducible study and a report that maximizes the course rubric.

## 1. Current status snapshot (see the tracker for detail)

| Area | Status |
|---|---|
| Problem framing | 🟢 finalized (`docs/PROBLEM_FRAMING.md`) |
| Preprocessing | 🟢 P0 (leakage-free val/threshold) + P1-A/B + P3 clean-vs-corrupted preliminary; **P1-C thresholds running** |
| Feature construction / pipeline | 🟢 classical + deep + composable pipeline (A/B/C) ; D/E add-ons initial |
| Evaluation | 🟡 metrics implemented; **full 15 categories, CV, balanced accuracy, isolated noise pending** |
| EDA (Phase 1) | 🟡 partial |
| Feature selection / clustering (R4/R5) | 🔴 not started |
| Report | 🔴 not started |
| Packaging / GitHub | 🟢 README, tests, scripts/, private GitHub repo |

## 2. Suggested workstreams (ownership flexible)

Milestones are the contract; **who** takes each is flexible and agreed between the two contributors. The split below is a suggestion that keeps the workstreams independent (they meet at stable interfaces: `build_pipeline(config)`, `configs/default.json`, the results JSON schema). Either person may take any milestone as long as the acceptance criteria and `docs/PROJECT_STANDARDS.md` are met.

### Workstream 1 — **Data, Preprocessing & Features** (Phases 1–4)
Owns:
- **Phase 1 — EDA:** class balance, defect-type and defect-size distributions, resolution stats, texture-vs-object characterisation, PCA/t-SNE projections. → `docs/phases/PHASE_1_data_exploration.md`, notebook/plots.
- **Phase 2 — finish preprocessing:** P2 held-out confirmation, deep confirmation of finalists, P4 synthesis (choose default config), corrupted-test extension (more corruptions; geometric with mask pairs). → `scripts/run_preprocessing_sweep.py`, `docs/phases/PHASE_2_preprocessing.md`.
- **Phase 3 — feature ablations:** layer choice, pooling, multi-scale; justify deep features (rubric demands it).
- **Phase 4 — R4/R5:** unsupervised PCA/ICA/t-SNE clustering; DT/XGBoost feature importance → top-k retraining.
- Report sections: **Implementation (features + preprocessing)**, part of Related work.

### Workstream 2 — **Models & Evaluation** (Phases 5–7)
Owns:
- **Phase 5 — modeling:** cascade detector; improve D/E add-ons (supervised router / deep stage-2) — or keep as extensions.
- **Phase 6 — evaluation rigor (biggest rubric gap):** wire `--folds N` (R1), balanced accuracy + balancing (R2), isolated-distortion train/test (R3), run **all 15 categories**, mean ± std, paired Wilcoxon/Holm, bootstrap CI.
- **Phase 7 — visualisation/analysis:** ROC/PR, heatmaps, per-group (texture/object) tables, error analysis (defect size/type).
- Report sections: **Evaluation**, **Models**, part of Discussion.

### Shared (both)
- **Report:** Abstract, Introduction, Background/related work, Discussion (limitations, ethics, future work), Conclusion, References; final formatting and consistency.
- **Integration:** merge branches, resolve config/schema changes, keep `docs/PROJECT_STATUS.md` and phase docs current.
- **Code review:** each reviews the other's PRs before merge (see §4).

### Phase → issue → suggested owner

| Phase | Deliverable | Suggested owner | Issue |
|---|---|---|---|
| 0 | Problem framing | done | — |
| 1 | Data exploration & EDA | P1 | #2 |
| 2 | Preprocessing (validation, clean vs corrupted) | P1 | #1 |
| 3 | Feature construction / ablations | P1 | #3 |
| 4 | Feature selection / clustering (R4, R5) | P1 | #4 |
| 5 | Modeling (cascade, D/E) | P2 | #8 |
| 6 | Evaluation (R1–R3, 15 categories) | P2 | #5, #6, #7 |
| 7 | Visualization & analysis | P2 | #12 |
| 8 | Discussion / limitations / ethics | Shared | #13 |
| 9 | Report (outline + full draft) | Shared | #9, #14 |
| 10 | Reproducibility & submission | Shared | #10 |
| — | Final demo / presentation | Shared | #15 |

*Suggested, not fixed:* agree with your teammate; acceptance criteria + `docs/PROJECT_STANDARDS.md` are the contract.

**Why this split:** A produces the *features/preprocessing* evidence the report's Implementation needs; B produces the *evaluation* evidence the rubric weights most (15 pts). They meet through the composable pipeline (`src/ports.py`, `src/pipeline.py`, `configs/default.json`) and the **results JSON schema**, so neither blocks the other.

## 3. Interface contract (to avoid rework)

- Feature/detector/reducer composition: **`build_pipeline(config)`** (`src/pipeline.py`) + registry (`src/registry.py`); add new pieces via the registry, not by editing runners.
- Config keys: `inputs.*`, `augmentation.*`, `restoration.*`, `validation.*` (see `docs/plans/PHASE_2_preprocessing_plan.md`).
- Results: one JSON per run under `results/<study>/`, with `config_hash` + `commit`; aggregate via `scripts/analyze_preprocessing.py`.
- Conventions: no leakage (fit on normal train/val only), train-only augmentation, fixed seeds, fair baselines.

## 4. Collaboration protocol

1. **One branch per change** (`feat/...`, `fix/...`, `docs/...`, `exp/...`), off `main`.
2. **PR-style review:** push the branch, describe the change + verification; the other reviews; **merge only with explicit approval** (`docs/PROJECT_STANDARDS.md` §3).
3. **Experiment logging:** every tryout (including negative/discarded) is recorded (`docs/PROJECT_STANDARDS.md` §1); never delete negative results.
4. **Weekly sync (30 min):** update `docs/PROJECT_STATUS.md`, agree on next milestones, flag blockers.
5. **No simultaneous edits** to the same file: if a shared file must change, one person owns it per change.

## 5. Milestones (relative; adjust to deadline)

- **M1 — Preprocessing closed (A):** P2 held-out + deep + P4 synthesis + corrupted test → phase doc.
- **M2 — Evaluation core (B):** 15 categories + CV + balanced accuracy + isolated noise → results + phase doc.
- **M3 — Feature analyses (A):** Phase 3 ablations + R4/R5 → results + phase doc.
- **M4 — Report draft (shared):** all sections, ≥5 ML references, figures from `results/`.
- **M5 — Final (shared):** reproducibility pass (README commands reproduce headline numbers), GitHub link, submission file `DVA263_PRO1_Group_Id`.

## 6. How to describe "what we are doing" / "what remains"

**Short version (English):**
> We are running a one-class anomaly-detection study on MVTec AD. The problem framing and a composable pipeline (classical/deep/hybrid) are done, and preprocessing is being validated with a leakage-free dev/held-out protocol. What remains: full 15-category evaluation with cross-validation and balanced accuracy, feature ablation/selection/clustering analyses, consolidating robustness, and writing the report.

**Versión corta (Español):**
> Estamos haciendo un estudio de detección de anomalías one-class sobre MVTec AD. Ya están el planteamiento del problema y un pipeline componible (clásico/deep/híbrido), y estamos validando el preprocesamiento con un protocolo sin fuga (dev/held-out). Falta: evaluación completa de las 15 categorías con validación cruzada y balanced accuracy, análisis de ablación/selección/clustering de features, consolidar robustez y escribir el informe.

**Task board (current):**

| ID | Task | Owner | Status |
|---|---|---|---|
| A1 | Finish preprocessing (P2 held-out, deep, P4) | A | doing |
| A2 | Phase 1 EDA + visuals | A | todo |
| A3 | Feature ablations + R4 clustering + R5 selection | A | todo |
| B1 | `--folds N` + balanced accuracy + 15 cats | B | todo |
| B2 | Isolated-distortion experiments (R3) | B | todo |
| B3 | Cascade / D-E polishing | B | todo |
| S1 | Report outline + references | both | todo |
| S2 | Reproducibility pass + submission | both | todo |

## 7. Risks / de-duplication

- **Both editing `src/pipeline.py`/configs** → assign one owner per change; communicate via the PR.
- **Long GPU sweeps on one machine** → stagger heavy jobs; run CPU-only analyses while a GPU job is active, each with its own output dir.
- **Divergent numbers** → reproduce the `carpet`/`bottle` regression before merging result-affecting changes (`docs/PROJECT_STANDARDS.md` §3).
- **Scope creep** → D/E stay extensions; deliver A/B/C + rubric items first.

## 8. Definition of done (per task)

Code + unit check + results JSON + phase-doc entry ("what was done / decisions / future work" + "tried & discarded") + `docs/PROJECT_STATUS.md` updated + branch pushed + reviewed + merged with approval.

## 9. GitHub milestone board

- **Hub / board issue:** [#11 Project Board & Milestones](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/11)
- **Phase 1:** [#2 Data exploration — EDA and visualizations](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/2)
- **Phase 2:** [#1 Preprocessing — finalize validation and select the configuration](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/1)
- **Phase 3:** [#3 Feature construction — ablations and justification](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/3)
- **Phase 4:** [#4 Feature analysis — clustering (R4) and feature selection (R5)](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/4)
- **Phase 5:** [#8 Modeling — cascade and two-stage extensions](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/8)
- **Phase 6:** [#5 Evaluation rigor (R1, R2)](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/5) · [#6 Robustness (R3)](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/6) · [#7 Benchmark 15 categories](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/7)
- **Phase 7:** [#12 Result visualization and analysis](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/12)
- **Phase 8:** [#13 Discussion, limitations, ethics, future work](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/13)
- **Phase 9:** [#9 Report outline + references](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/9) · [#14 Report full draft](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/14)
- **Phase 10:** [#10 Reproducibility and submission package](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/10)
- **Presentation:** [#15 Final demo and presentation](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/15)
- **Completed (closed, assigned):** [#16 Problem framing](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/16) · [#17 Repo/hygiene/GitHub](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/17) · [#18 Pipeline+regression](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/18) · [#19 D/E add-ons](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/19) · [#20 Preprocessing P0](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/20) · [#21 P1-A/B](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/21) · [#22 P1-C](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/22) · [#23 P3](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/23) · [#24 Standards/team/board](https://github.com/Crownyny/dva263-pro1-mvtec-ad/issues/24)

> GitHub *Projects* (Kanban) cannot be created with the API token used here. To get a real board: **Projects → New project → Board → Add items**, select issues #1–#15. Ownership is flexible: `[P1]/[P2]` in the titles are suggestions to confirm with your teammate. Custom labels (`person-1`/`person-2`) must be created in Settings → Labels (not creatable with this token); once created they can be applied.
