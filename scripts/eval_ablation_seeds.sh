#!/usr/bin/env bash
# From a downloaded Kaggle output folder to the three-seed table, in one command.
# Usage: scripts/eval_ablation_seeds.sh <kaggle_output_dir> <tag> [checkpoint=last]
#   BASELINE_LOGS=runs/survany   replay logs of the reference model (default)
# Steps: check that A and B of each seed got equal training -> replay every model through the
# C++ binary -> evaluate each seed against the same baseline -> one table across seeds.
set -euo pipefail
src="$1"; tag="$2"; checkpoint="${3:-last}"
baseline="${BASELINE_LOGS:-runs/survany}"
mkdir -p results
python3 eval/check_ablation_pairs.py "$src" --out "results/${tag}_training_check.json" || {
  echo "STOP: training of A and B is not matched, see results/${tag}_training_check.json (ALLOW_UNMATCHED=1 to continue)" >&2
  [ "${ALLOW_UNMATCHED:-0}" = 1 ] || exit 1; }
scripts/replay_ablation.sh "$src" "$tag" "$checkpoint"
runs=()
for folder in "$src"/ablation_s*; do
  seed="${folder##*_s}"
  [ -d "runs/${tag}_s${seed}_A" ] && [ -d "runs/${tag}_s${seed}_B" ] || { echo "seed $seed: logs missing, skipped" >&2; continue; }
  out="results/${tag}_s${seed}"
  rm -rf "$out"
  python3 eval/evaluate.py --manifest data/clips_manifest.csv --reference survany \
    --logs "survany=$baseline" --logs "A=runs/${tag}_s${seed}_A" --logs "B=runs/${tag}_s${seed}_B" \
    --onsets data/smoke_onsets.txt --out "$out" > "$out.log" 2>&1 || { echo "seed $seed: evaluation failed, see $out.log" >&2; continue; }
  runs+=(--run "$seed=$out")
done
python3 eval/summarize_seeds.py "${runs[@]}" --out "results/${tag}_seeds.md"
echo "table: results/${tag}_seeds.md"
