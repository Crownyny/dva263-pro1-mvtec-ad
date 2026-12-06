# Phase 0 — Problem Framing

- **Status:** 🟢 Implemented (closed; lifted into the report later, Phase 9)
- **Branch:** `docs/problem-framing` → merged into `main`
- **Primary artifact:** `docs/PROBLEM_FRAMING.md`
- **Tracker:** `docs/PROJECT_STATUS.md` → Phase 0

## 1. What was done

- Extracted and reviewed the Supervision-1 draft (`docs/PRO1 Problem Formulation One-Class Anomaly Detection on MVTec AD (2).docx`).
- Diagnosed seven gaps against the rubric's "Excellent (5)" (missing robustness dimension, weak/“to confirm” success criteria, unimplemented Sparse Random Projection, undecided scope 6 vs 15 categories, unresolved supervisor questions, no stated limitations/non-goals, mismatch between the draft's 2 RQs and the built system).
- Chose the working framing and wrote the finalized `docs/PROBLEM_FRAMING.md` (§1–§15): motivation, specific technical challenge, formal learning setting, inputs/outputs, assumptions, constraints, RQ1–RQ4 + H1–H4, measurable objectives O1–O7, scope/non-goals, limitations, alternatives, resolved decisions, rubric self-check, references.
- Created `AGENTS.md` (gitignored, auto-loaded) with the distilled rubric, the **professor's recommendations R1–R6**, and working conventions.
- Updated `docs/PROJECT_STATUS.md`: Phase 0 → 🟢.

**Evidence / files:** `docs/PROBLEM_FRAMING.md`, `docs/PROJECT_STATUS.md`, `AGENTS.md` (local), `.gitignore` (adds `AGENTS.md`).

## 2. Considerations / decisions

- **Framing alternatives A–E evaluated** (see `PROBLEM_FRAMING.md` §11 and the simple comparison in-session). Chosen: **B (accuracy–robustness–cost joint trade-off)** because it matches the already-built system (corruptions, scenarios, coreset, fusion) and targets the rubric's Evaluation/Discussion criteria.
  - **A** (representation only) absorbed as **RQ1**; **C** (efficiency) as **RQ3**.
  - **D** (cross-category / domain adaptation) and **E** (two-stage router) declared **out of scope / future work**.
- **Supervisor questions resolved into decisions:** frozen pretrained backbone accepted (justified by ablation); target all 15 categories; implement the core pipeline ourselves (no black-box library); RQ1–RQ3 (+ secondary RQ4) sufficient.
- **Success criteria made concrete** (O1–O7) instead of “proposed, to confirm” — e.g. coreset ≤10% memory at ≤1 pt AUROC drop; deep baseline mean image AUROC ≥ 0.95; paired Wilcoxon at α = 0.05.
- **Integrity notes:** one-class setting preserved (no defect labels in fitting); corruptions framed as monotone proxies, not calibrated physics; no leakage claims made that the pipeline does not satisfy.

## 3. Future work left pending (and how / why)

- **Lift the framing into the report Introduction** (Phase 9). *How:* map §1–§8 of `PROBLEM_FRAMING.md` into the Introduction + Problem formulation sections; keep O1–O7 as the evaluation plan. *Effort:* low, no compute.
- **Sparse Random Projection ablation** (from the draft's H2). *How:* add `SRPReducer` using `sklearn.random_projection.SparseRandomProjection` and a `--reducer srp` flag; compare against PCA at matched dimensions. *Effort:* ~1 day, negligible compute. *Or discard:* PCA + coreset already cover the compression axis; SRP adds little rubric value — report it as "considered, not adopted".
- **D — cross-category generalization / domain adaptation.** *How:* after the ports refactor (`docs/ARCHITECTURE.md`), add a `LeaveOneCategoryOutProtocol` + `run_cross_category.py`, optionally a generalist `DinoV2Extractor`. *Effort:* +2–5 days (protocol) and more with a new backbone; outcome uncertain. Kept as a documented extension.
- **E — two-stage router (professor recommendation R6).** *How:* add `CategoryRouter` + `RoutedProtocol` + `run_two_stage.py`, reusing per-category detectors. *Effort:* +3–5 days. Deferred because it changes the MVTec benchmark protocol (category assumed known).
- **Robustness severity calibration.** *How:* fit empirical severity curves from the corruption module; report breakpoints. *Effort:* low once full 15-category runs exist (Phase 6).
- **Defect-size error analysis.** *How:* bin mask areas (from ground-truth masks) and report detection rate per bin. *Effort:* low, reuses `metrics.py` per-defect utilities (Phase 6/7).

## Links

- `docs/PROBLEM_FRAMING.md` — finalized framing.
- `docs/ARCHITECTURE.md` — how D/E become plug-in add-ons.
- `docs/PROJECT_STATUS.md` — phase tracker.
