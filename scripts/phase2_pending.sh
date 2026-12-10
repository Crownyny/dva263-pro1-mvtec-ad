#!/usr/bin/env bash
# Phase 2 (issue #1) — runs that still need the real dataset.
#
# Run from the repository root with the venv active and MVTecAD/ in place:
#     bash scripts/phase2_pending.sh            # everything, in order
#     bash scripts/phase2_pending.sh heldout    # one step: heldout | deep | corrupted | analyze
#
# Every sweep uses --resume, so an interrupted step can be restarted safely.
# Configs compared (hashes are printed by the sweep and stored in every JSON):
#   baseline  = industrial + global   (current configs/default.json)
#   control   = standard   + global   (isolates the effect of per_type on held-out objects)
#   finalist  = standard   + per_type (configs/preprocessing_finalist.json)
# Pre-registered decision (G2) and how to report it: docs/phases/PHASE_2_preprocessing.md §5.
set -euo pipefail

STEP="${1:-all}"
SEEDS="${SEEDS:-42 43 44}"
JOBS="${JOBS:-8}"
PCTS="90 95 97 99"
OUT=results/preprocessing

run_heldout() {
  # P2: one-shot confirmation on the 11 held-out categories (classic, 3 seeds). Do NOT re-tune afterwards.
  for profile_policy in "industrial global" "standard global" "standard per_type"; do
    set -- $profile_policy
    python -m scripts.run_preprocessing_sweep --split heldout --seeds $SEEDS \
      --feature classic --reducer standardize --detector knn \
      --augment-profile "$1" --augmentation-policy "$2" \
      --threshold-percentile 95 --threshold-percentiles $PCTS \
      --n-jobs "$JOBS" --resume --output-dir "$OUT/p2_heldout"
  done
}

run_deep() {
  # Deep confirmation of the finalist vs the baseline on the 4 dev categories.
  # Memory: the uncompressed WRN-50 bank is ~1.3 GB per category; add
  # --detector coreset --detector-kwargs '{"coreset_size": 10000}' if RAM is short
  # (and say so in the phase doc: it changes the detector).
  for profile_policy in "industrial global" "standard per_type"; do
    set -- $profile_policy
    python -m scripts.run_preprocessing_sweep --split dev --seeds $SEEDS \
      --feature deep --reducer none --detector knn \
      --augment-profile "$1" --augmentation-policy "$2" \
      --threshold-percentile 95 --threshold-percentiles $PCTS \
      --n-jobs "$JOBS" --resume --output-dir "$OUT/p2_deep_dev"
  done
}

run_corrupted() {
  # P3: clean vs corrupted on dev, now including geometric corruptions with aligned masks.
  for profile_policy in "industrial global" "standard per_type"; do
    set -- $profile_policy
    python -m scripts.run_preprocessing_sweep --split dev --seeds $SEEDS \
      --feature classic --reducer standardize --detector knn \
      --augment-profile "$1" --augmentation-policy "$2" --threshold-percentile 95 \
      --test-corruptions gaussian_blur gaussian_noise brightness perspective rotation translate \
      --corruption-severities 0.3 0.6 \
      --n-jobs "$JOBS" --resume --output-dir "$OUT/p3_corrupted_geometric"
  done
}

find_hash() {
  # find_hash <study_dir> <augment_profile> <augmentation_policy> -> config hash (empty if absent)
  python - "$1" "$2" "$3" <<'PY'
import json, sys, pathlib
root, prof, pol = sys.argv[1:]
for p in sorted(pathlib.Path(root).rglob("*_seed*.json")):
    d = json.loads(p.read_text()); s = d.get("study", {})
    if s.get("augment_profile") == prof and s.get("augmentation_policy") == pol:
        print(d["config_hash"]); break
PY
}

run_analyze() {
  # Hashes are looked up from the run JSONs, so this works whatever they are on your machine.
  local base fin ctrl study
  local -a margin
  for study in p2_heldout p2_deep_dev p3_corrupted_geometric; do
    [ -d "$OUT/$study" ] || { echo "[analyze] skip $study (no runs)"; continue; }
    base=$(find_hash "$OUT/$study" industrial global)
    fin=$(find_hash "$OUT/$study" standard per_type)
    ctrl=$(find_hash "$OUT/$study" standard global)
    if [ -n "$base" ] && [ -n "$fin" ]; then
      # The G2 non-inferiority decision (--margin) only applies to the held-out confirmation.
      margin=()
      [ "$study" = "p2_heldout" ] && margin=(--margin 0.01)
      python -m scripts.analyze_preprocessing --results-dir "$OUT/$study" --output "$OUT/$study/summary" \
        --compare "$base" "$fin" ${margin[@]+"${margin[@]}"}
    fi
    if [ -n "$ctrl" ] && [ -n "$fin" ]; then
      python -m scripts.analyze_preprocessing --results-dir "$OUT/$study" --output "$OUT/$study/summary" \
        --compare "$ctrl" "$fin"
    fi
    if [ "$study" != "p3_corrupted_geometric" ] && [ -n "$fin" ]; then
      python -m scripts.review_thresholds --results-dir "$OUT/$study" --config-hash "$fin" \
        --output-dir "$OUT/$study/threshold_review_finalist"
    fi
  done
}

case "$STEP" in
  heldout)   run_heldout ;;
  deep)      run_deep ;;
  corrupted) run_corrupted ;;
  analyze)   run_analyze ;;
  all)       run_heldout; run_deep; run_corrupted; run_analyze ;;
  *) echo "unknown step: $STEP (use heldout | deep | corrupted | analyze | all)"; exit 2 ;;
esac
