# Phase 13 — Release, artefact audit and reproducibility

**Status:** closed (2026-12-10) · **Branch:** `docs/report-review-fixes` · **Owner:** Julian D. Meneses Daza, Carlos M. Vivas Garcia

This phase turned the working repository into a submission-ready public artefact: it re-derived every number in the report from the committed JSON, added the one analysis that existed only as prose, cleaned the tree, and pointed the report at the public URL.

## 1. What was done

### 1.1 Claim-to-artefact audit

Every quantitative claim in `report/DVA263_PRO1_Group_3.tex` was re-derived from `results/` with a script and compared to the printed value.

| Report item | Artefact re-read | Verdict |
|---|---|---|
| Abstract + Table I (held-out, 11 cats × 3 seeds) | `results/preprocessing/p2_heldout/summary.json`, `summary_compare_*.json` | exact (0.773/0.813/0.839; Δ+0.066 [0.033,0.104], Holm 0.008; Δ+0.092 [0.056,0.134], 0.005) |
| Table II/III (15 categories, macro and per-category, memory, F1) | `results/full15/summary_full15.json` | all 60 per-category cells exact; 2 macro roundings fixed (below) |
| Table V (13 conditions × 3 seeds × 2 families) | `results/preprocessing/robustness_families.json` | 52/52 cells exact; seed SD ≤ 0.045 |
| Table VI (defect-size terciles) | `results/full15/size_analysis.json` | exact |
| Table VII (deep-feature ablation) | `results/feature_ablation/feature_ablation.json` | exact |
| §IV-D compression, fusion (RQ4), latency | `results/phase3/*_methods.json`, `results/benchmarks/latency.json` | exact (coreset 0.0032 carpet / 0.0016 bottle; fusion −0.071 / 0.000 / −0.232; 874/138/47/44/23 ms) |
| §IV-E deep confirmation | `results/preprocessing/p2_deep_dev/summary.json` | exact (0.998/0.949 vs 0.992/0.935) |
| §IV-F cross-validation (R1) | `results/evaluation/cv/*/cv_summary.json` | exact (classic 0.894, per category 0.824±0.002, 0.965±0.002, 0.997±0.001, 0.790±0.020; deep 0.997±0.002) |
| §IV-F clustering (R4), feature selection (R5) | `results/feature_analysis/*.json` | exact (ARI −0.03…0.03; top-5 AUROC 0.949–1.000) |
| §IV-F isolated distortion (R3) | `results/evaluation/isolated/<hash>/*.json` | exact (0.843 corrupted; 0.378 / 0.418 clean) |
| §V two-stage router (R6) | `results/two_stage/two_stage.json` | exact (0.930 raw → 0.971 calibrated; router 1.000) |
| §IV-A EDA | `results/eda/eda_summary.json` | exact (72.9% anomalous; 0.041/0.398 non-stationarity; tercile edge 0.73%) |
| Appendix B (76 tests) | `pytest tests/` | exact (76 passed, 18.9 s) |

Corrections applied to the report:

| Item | Printed | Artefact | Action |
|---|---|---|---|
| Table II/IV/§IV-C/Conclusion: deep macro AUPRO | 0.915 | 0.91449 → 0.914 | corrected in 4 places |
| Table II/IV/§IV-C/Conclusion: PCA-64 macro AUROC | 0.950 | 0.94946 → 0.949 | corrected in 4 places |
| §IV-C: ΔAUROC CI upper bound vs `std+global` | 0.048 | 0.04748 → 0.047 | corrected |
| §IV-F: clean-trained finalist under heavy blur, macro AUROC | 0.686 | 0.67891 → 0.679 (three-seed run) | corrected; 0.686 was a single-seed value superseded by `robustness_families.json` |

### 1.2 The one analysis that had no artefact

The per-defect-type error analysis (§IV-F) existed only as prose in this phase log: the numbers were correct but untraceable, and `results/full15/*/metrics_detailed.json` does not store per-image defect labels. Added `scripts/analyze_defect_types.py`, which aggregates the `per_defect_auroc` map the pipeline already writes (`src/evaluate.py`), re-enumerates the test split only to recover labels and counts, and aborts if a stored value disagrees with the stored per-image scores. Output: `results/full15/defect_type_analysis.json` (48 types × 4 models, 292 category-type-model rows, macro over the categories where each type occurs; 34 types occur in a single category and are marked `single_category`).

The re-computation reproduces the report exactly: scratch 0.769/0.948 (4 categories), color 0.769/0.981 (5), hole 0.972/0.995 (3), combined 0.970/0.994 (4).

### 1.3 Public repository and instructions

- `README.md`: public URL at the top, new **Where the reported numbers live** table (report item → artefact → producer script), defect-type command added, test count and derived-artefact note.
- `report/` Appendix B: the repository URL is now current (the "private while the course runs; access on request" sentence is gone) and lists what the result tree contains per kind of run.
- `docs/PROJECT_STATUS.md`: phase 0, 7 and 10 closed; stale roadmap entries replaced by the final state; benchmark table aligned with the corrected artefacts.
- Tree hygiene: the course handout copy under `docs/` untracked (`PRO1 Problem Formulation …docx`), `*.log` added to `.gitignore`, stray caches (`__pycache__/`, `.pytest_cache/`, `report/__pycache__/`) removed from disk. No dataset, virtualenv, notebook archive, `.npz/.npy/.pt` or regenerable figure is tracked.

## 2. Considerations / decisions

- **Everything stays, nothing is cherry-picked.** All historical runs under `results/` are kept, including the ones the report rejects (aggressive restoration, test-tuned F1, resolution 384). Removing them would break the "tried and discarded" appendix and the negative-results section of the rubric.
- **Derived artefacts do not re-run the pipeline.** `analyze_defect_size` and `analyze_defect_types` read the stored per-image scores and re-enumerate the dataset only to recover masks and labels, so they need `MVTecAD/` but no GPU and no re-extraction. This is why the scores, `y_true` and the full config are stored in `metrics_detailed.json`.
- **Git history is not rewritten.** `.git` is ~149 MB, mostly early notebook revisions (19–31 MB blobs). A `filter-repo` rewrite would shrink the clone but changes every commit hash, invalidating the `commit` fields stored in the preprocessing run JSONs. Rejected: the cost (broken provenance) exceeds the benefit (clone size). Documented as future work.
- **Process documents stay public.** `docs/PLAN.md`, `docs/TEAM_PLAN.md` and `docs/RUBRIC_CHECKLIST.md` are internal working records; they are kept because the rubric rewards documented process, and they contain no personal or third-party material.
- **No `LICENSE` added.** The code is course work and the figures derive from MVTec AD (CC BY-NC-SA 4.0), so a permissive licence would misrepresent the redistribution terms. The dataset licence is stated in the report's *Ethics and data* section and in the acknowledgements. Deferred to the authors.
- **Rounding policy.** Three decimals everywhere; ties go to the nearest even value of the artefact, never up "for consistency with a neighbour cell". That is what produced the four corrections above.

## 3. Experiments tried & discarded

| Experiment | Result | Decision |
|---|---|---|
| Re-derive defect-type AUROC from `defect_types` in `metrics_detailed.json` | field is the *unique* type list, not per-image labels; naive indexing gave 0.615/1.000 for scratch | discarded → re-enumerate the dataset instead |
| Pool defect-type scores across categories before computing AUROC | mixes incommensurable bank scales (mean score 32 `bottle` … 72 `grid`); 0.775/0.981 for scratch | discarded → per-category AUROC, macro over categories |
| Rewrite history to shrink `.git` | 149 MB → est. <20 MB, but all commit hashes change | rejected (breaks stored `commit` provenance) |
| Delete historical `results/prep_*` runs | shrinks the tree by ~40 JSON files | rejected (negative results are report evidence) |

## 4. Future work left pending

- **Shrink the clone** (optional, low value): `git filter-repo --strip-blobs-bigger-than 5M --path-glob '*.ipynb'` on a fresh clone, then re-publish; only worth it if a reviewer complains about clone time. Effort: ~15 min, risk: provenance hashes.
- **CI** (not required by the rubric): a GitHub Actions workflow running `pytest tests/` + `py_compile` on push would make the "code runs" claim self-verifying. Effort: ~30 min, needs a `requirements-ci.txt` without torch.
- **Licence**: decide with the course examiner whether MIT/Apache-2.0 for the code is compatible with the MVTec AD non-commercial clause. Blocked on a policy decision, not on engineering.
- **Regenerate figures from a clean clone**: EDA and threshold figures are the only committed PNGs; the rest are rebuilt by the `scripts/make_*_figure.py` helpers. A single `make figures` target was considered and deferred (adds a build dependency for four files).
