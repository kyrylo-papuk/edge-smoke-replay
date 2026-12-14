#!/usr/bin/env bash
# Replays the A and B models of every seed found in a downloaded Kaggle output folder.
# Usage: scripts/replay_ablation.sh <kaggle_output_dir> <tag> [checkpoint=last]
# Expects <dir>/ablation_s<seed>/main/{A,B}/weights/<checkpoint>.onnx ; writes runs/<tag>_s<seed>_{A,B}/
set -euo pipefail
src="$1"; tag="$2"; checkpoint="${3:-last}"
for folder in "$src"/ablation_s*; do
  seed="${folder##*_s}"
  for arm in A B; do
    model="$folder/main/$arm/weights/$checkpoint.onnx"
    [ -f "$model" ] || { echo "missing $model" >&2; continue; }
    out="runs/${tag}_s${seed}_${arm}"
    rm -rf "$out"
    python3 eval/run_replay.py --manifest data/clips_manifest.csv --clips-root data/clips \
      --model "$model" --kind yolo --out "$out" --threads 2 > "$out.replay.log" 2>&1
    echo "seed $seed $arm: $(tail -n 1 "$out.replay.log")"
  done
done
