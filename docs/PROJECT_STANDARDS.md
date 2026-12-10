# Project Standards — DVA263 PRO1

> Applies to **every contributor**. These requirements are mandatory for the submission. They are intentionally public so any team member can pick up a milestone and work in their own style while meeting the same bar.

## 1. Documentation of all processes (mandatory)

- **Record every experiment/tryout**, including failed, negative and discarded ones. No cherry-picking.
- For each experiment record:
  - what was tried (factors/levels, config, command);
  - scope (categories, seeds, split);
  - quantitative summary (image AUROC, pixel AUROC, AUPRO, operational F1 vs oracle F1, memory/time);
  - decision (kept / needs confirmation / discarded) **and a one-line rationale**;
  - artefact path.
- **Where:** raw runs in `results/<study>/` (one JSON per run + `summary.json`/`.csv`); phase docs `docs/phases/PHASE_<NN>_<slug>.md` with a **"Experiments tried & discarded"** section; optional rolling log `docs/experiments/LOG.md`.
- **Never delete negative results.** They feed the report's Evaluation (failure analysis) and Discussion (limitations).

## 2. Scientific rigor (mandatory)

- **No data leakage:** scaler / PCA / coreset / threshold fitted on **normal training or validation** data only; the test set is never used for fitting or tuning; augmentation is train-only; no test-time augmentation.
- **Partitioning:** dev vs held-out categories; select on dev, confirm once on held-out; pre-registered decision rules.
- **Reproducibility:** fixed seeds; config-driven runs; store `config_hash` + `git commit` with results.
- **Fair baselines:** compare detectors on the same features and split; declare whenever features differ.
- **Statistics:** ≥3 seeds where feasible; mean ± std; paired tests with multiple-comparison correction; effect sizes / confidence intervals.
- **Metrics:** threshold-free primary metrics (AUROC/AUPRO); F1 only at a validation-selected threshold; report "oracle" F1 solely to quantify optimism.
- **Report all configs** tried (appendix), not only winners.

## 3. Collaboration

- **One branch per change** (`feat/…`, `fix/…`, `docs/…`, `exp/…`), off `main`.
- **Review before merge:** push the branch, describe the change + verification; merge only with explicit approval.
- **Regression gate:** for result-affecting changes, reproduce the known `carpet`/`bottle` numbers before merging (unless the change is explicitly meant to alter them).
- **One owner per shared file per change** to avoid conflicting edits.
- **Work style is flexible.** Any contributor may take any milestone and work however they prefer, **as long as** the milestone acceptance criteria and this document are met.

## 4. Milestones & ownership

- Milestones are defined by the course rubric and the GitHub issues (see the project board issue).
- Ownership is **flexible**: the two contributors agree who takes which milestone; the board tracks status.
- Phase status and evidence: `docs/PROJECT_STATUS.md`.
