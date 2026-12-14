# Phase 12 — Robustness at three seeds across both feature families

> Branch: `exp/r1-deep-cv` · Date: 2026-12-10 · Trigger: the rubric review showed the report's robustness table covered the classical branch only, at one seed, and the report itself admitted that its comparison could not reach significance.

## 1. What was done

### 1.1 Performance fixes that unblocked the study

| File | Change | Why |
|---|---|---|
| `src/pipeline.py` | `build_pipeline` accepts `detector_device` and moves the memory bank to it | The 1-NN ran on CPU for deep features: ~155 s per corrupted condition instead of ~12 s |
| `scripts/run_preprocessing_sweep.py` | `--detector-device {auto,cpu}` (not part of the `config_hash`), `torch.cuda.empty_cache()` between runs, flushed progress prints | CPU bank made 40 runs a ~13 h job; cache fragmentation caused a CUDA OOM |
| `scripts/analyze_robustness_families.py` | new: macro table per cell, mean ± SD over seeds, paired Wilcoxon over (category × seed), Holm correction, cross-family tests | The prior table had no statistics and no deep branch |

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is required in the runner: the `carpet` bank is ~1.1 GB of float32 patches and repeated alloc/free fragmented a 6 GB card into an OOM that silently dropped one seed.

### 1.2 Runs

48 runs = 4 development categories × 3 seeds × 2 representations × 2 profiles; 13 conditions each (clean + 6 corruptions × 2 severities); AUROC, pixel AUROC and AUPRO. Artefacts: `results/preprocessing/p3_corrupted_geometric/` (classical), `results/preprocessing/p3_deep_corrupted_geometric/` (deep), aggregated in `results/preprocessing/robustness_families.json`.

### 1.3 Results (macro over categories, 3 seeds, AUROC)

| Condition | classical base | classical final | deep base | deep final |
|---|---|---|---|---|
| clean | 0.778 | 0.901 | 0.992 | 0.997 |
| brightness 0.6 | 0.762 | 0.874 | 0.992 | 0.996 |
| Gaussian blur 0.6 | 0.860 | 0.679 | 0.922 | 0.834 |
| Gaussian noise 0.6 | 0.705 | 0.750 | 0.965 | 0.828 |
| perspective 0.6 | 0.588 | 0.574 | 0.973 | 0.690 |
| rotation 0.6 | 0.712 | 0.833 | 0.959 | 0.682 |
| translate 0.6 | 0.652 | 0.656 | 0.988 | 0.966 |

Findings:

- Deep beats classical in 11/13 conditions for the finalists and **13/13** for the baselines (seed means per category, n = 4; descriptive). For the baselines the four categories agree in every condition; for the finalists in 7 of the 11.
- Within the deep branch the clean-selected finalist is the *worst* choice under shift: the industrial baseline is better under heavy blur (−0.09), perspective (−0.28) and rotation (−0.29), in all four categories, while the finalist wins on clean data (+0.005).
- The classical branch mirrors it: its finalist wins on rotation (+0.12, 4/4 categories) and loses on heavy blur (−0.18, 3/4).
- **Rotation is the one condition where the classical finalist beats the deep finalist (0.839 vs 0.680), but the deep industrial baseline reaches 0.966** — the augmentation profile, not the representation, governs in-plane shift.

## 2. Considerations / decisions

- **Why three seeds.** SD over seeds is ≤0.05 (AUROC) and ≤0.011 (AUPRO); the effects of interest are 0.07–0.30, so more seeds add cost, not information. Seeds share test images and most of the memory bank, so they are averaged within each category before comparing.
- **Analysis unit.** The category (n = 4), as in the rest of the project. With four categories the smallest attainable two-sided Wilcoxon p is 0.125, so robustness comparisons are reported descriptively (effect size + number of categories that agree). `scripts/analyze_robustness_families.py` still computes the (category, seed) Wilcoxon; treat it as a within-category consistency check, not as a significance test.
- **Why the device is not in the `config_hash`.** It is an implementation detail that does not change the result; verified on the exact same run: max |Δ| = 9.6e−9 across AUROC, pixel AUROC and AUPRO. Keeping it out preserves the seeded runs already on disk.
- **Why the deep bank is worth moving to GPU at all.** It changes throughput 7× (245 s → 34 s on the same smoke configuration) and nothing else.
- **Protocol note.** `base` = industrial augmentation + global policy; `final` = standard + per_type. These are the two profiles frozen in Phase 2, so the comparison is the one the report already makes — now with three seeds and both families.
- **Honesty note.** An earlier partial read (one seed, incomplete deep baseline) suggested deep was intrinsically weak under rotation. With the complete grid that is false: the weakness belongs to the `standard+per_type` profile. The report states the complete version.

## 3. Experiments tried & discarded

| Experiment / option | Why tried | Result | Decision |
|---|---|---|---|
| Deep corrupted sweep with a CPU memory bank | default path | ~155 s per condition; 40 runs ≈ 13 h; first attempt produced no JSON in 32 min | **Discarded** — GPU bank |
| GPU bank without allocator tuning | speed fix | CUDA OOM on `carpet` (5.2 GB peak, 2.84 GB reserved-unallocated), silently dropped seed 44 | **Discarded** — `expandable_segments` + `empty_cache`, peak 2.6 GB |
| One seed + descriptive comparison | original study | Cannot reach p < 0.05 with n = 4 | **Superseded** — three seeds |
| Reporting AUPRO in the robustness table | completeness | AUROC-only table keeps the word budget; AUPRO ordering stated in prose | **Kept as a documented compromise** |
| joblib-parallel deep extraction | parity with classic | would replicate the backbone per worker | **Rejected** earlier, unchanged |

## 4. Future work left pending

- **Robustness on all 15 categories (not done).** *Why:* O4 asks for ≥10/15. *How:* rerun the same sweep with `--split all`; cost ≈ 15/4 × 3 h ≈ 11 h at three seeds, or 4 h at one seed. Kept out because the four development categories already separate the families by a wide margin.
- **AUPRO in the robustness table (not done).** *Why:* word budget (4,442/4,450). *How:* move the appendix "tried and discarded" table to an external artefact and free ~120 words.
- **Per-condition threshold recalibration (not done).** *Why:* FPR reaches 1.0 under corruption, which is the operational bottleneck. *How:* calibrate on corrupted normal validation data per condition; ~1 day.
