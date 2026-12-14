#!/usr/bin/env bash
# Latency, peak memory and file size of each model for several thread counts.
# Usage: scripts/bench_edge.sh <clip> <out.tsv> <name=model.onnx:kind> [more models...]
# The clip is sampled at 5 Hz so that every run has a few hundred timed frames.
set -euo pipefail
clip="$1"; out="$2"; shift 2
bin="${BIN:-build/smoke_replay}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
printf 'model\tkind\tthreads\tframes\ttotal_p50_ms\ttotal_p95_ms\tinfer_p50_ms\tpeak_rss_mb\tfile_mb\n' > "$out"
for spec in "$@"; do
  name="${spec%%=*}"; rest="${spec#*=}"; model="${rest%%:*}"; kind="${rest##*:}"
  file_mb="$(python3 -c "import os,sys; print(f'{os.path.getsize(sys.argv[1])/1e6:.1f}')" "$model")"
  for threads in ${THREADS:-1 2 4}; do
    /usr/bin/time -v "$bin" --model "$model" --kind "$kind" --video "$clip" --out "$tmp/log.jsonl" \
        --threads "$threads" --fps 5 > /dev/null 2> "$tmp/time.txt"
    rss_mb="$(awk -F': ' '/Maximum resident set size/ {printf "%.0f", $2/1024}' "$tmp/time.txt")"
    python3 - "$tmp/log.jsonl" "$name" "$kind" "$threads" "$rss_mb" "$file_mb" >> "$out" <<'PY'
import json, sys
summary = json.loads(open(sys.argv[1], encoding="utf-8").read().strip().splitlines()[-1])
lat = summary["latency_ms"]
print("\t".join([sys.argv[2], sys.argv[3], sys.argv[4], str(summary["frames_processed"]),
                 f'{lat["total_p50"]:.1f}', f'{lat["total_p95"]:.1f}', f'{lat["infer_p50"]:.1f}', sys.argv[5], sys.argv[6]]))
PY
  done
done
column -t -s $'\t' "$out"
