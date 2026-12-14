# Offline replay evaluator (stdlib only)

```bash
python3 research/gpt/eval/evaluate.py \
  --manifest research/gpt/clips_manifest.csv \
  --logs A=/path/to/A_logs --logs B=/path/to/B_logs \
  --reference A --out research/gpt/eval_run_01
```

Use a **new output directory**. No pip dependencies. Outputs: `results.json`,
`results.md`, `split_manifest.csv`. The first named model is the reference unless
`--reference` is supplied. Every model uses the same reference-selected configuration.

Each log must be named `<clip_id>.jsonl`, not `<video filename>.jsonl`. For example:

- `firesense_testpos01_817.jsonl` for `pos/testpos01.817.avi`.
- `teide_vent.jsonl` for `teide_vent.webm`.

The current two C++ sample logs use video filenames. They were read directly for a
compatibility check; the evaluator does not silently guess file-to-clip mappings.
Missing logs are errors. `--allow-partial` explicitly evaluates only the common set
across models, preserving the original full-manifest split and reporting missing IDs.
It still requires both labels in calibration and at least one test clip.

## Selection and grouping

- SHA-256(`42:scene_id`) order; rounded one-third calibration within each category.
  A scene containing several categories uses their **joint category signature** as
  its stratum, preventing the same scene from entering both splits. Singleton strata
  remain test-only. Strata below three scenes are descriptive.
- 26 configurations: thresholds 0.10–0.70, step 0.05, K/N 1/1 and 3/5.
- Select only on reference calibration: minimum negative alarm-event count at
  positive-clip hit rate >=0.90. If unreachable, maximum hit rate, then minimum alarms.
  Delay is unavailable, so its tie-break is skipped; then lower threshold, then 1/1.
- After selection, apply the same setting to all test logs and models. Also report
  the two predefined temporal rules at this fixed threshold without choosing on test.
- A frame is positive only if a retained detection of class `smoke` exceeds the
  candidate threshold. Logged `positive`, `max_score`, `alarm` and summary alarm counts
  are not used in the offline decision. Frame counts and final summary are validated.
- Early K-of-N confirmation is allowed. Re-arm requires 10 consecutive observed
  negative samples. Missing slots are not negative evidence; gaps over one second
  reset state. Window entries expire by 2 Hz sample slot, not just list length.
- Model logs must have identical frame indices/times. Existing NMS cannot be undone;
  current C++ applies class-aware NMS. Missing `nms_iou` metadata emits a warning;
  add `nms_iou: 0.45` to C++ meta for auditable future runs.

## What is and is not measured

The present manifest has no event intervals/onsets. Therefore:

- `event_recall` is **null**, status “не измерено”.
- `event_recall_clip_proxy`, `positive_clips_with_alarm` and `misses_clip_proxy`
  implement the requested pilot comparison, assuming one event per positive clip.
  They can credit a pre-onset false alarm and are explicitly not true event recall.
- `delay_seconds` is null, “не измерено”; alarm timestamps are preserved for auditing,
  not interpreted as detection delay.
- Formal `false_alarms_per_hour` requires negative clips with `timebase=realtime`,
  `visual_status=full_video_reviewed` (also accepted: reviewed/fully_reviewed/full_reviewed/verified),
  no failed download status, and complete sampled coverage. Its numerator and denominator
  use exactly the same eligible subset. Change these flags only after actual verification.
- The existing manifest's unverified FIRESENSE timebases and preview-only review
  therefore produce “не измерено” for formal rates. Raw alarm counts and x/n are still
  reported descriptively, along with excluded clip counts and reasons.
- Neither source scene independence from training data nor the physical truth of
  manifest labels is established by this program.

## Validation

```bash
cd research/gpt/eval
python3 -m unittest -v test_evaluate.py
```

Nine tests passed in both Windows Python and WSL Ubuntu-26.04, including the isolated
stdlib CLI, grouped split, no test-set tuning, shared model settings, missing/truncated
logs, timestamp mismatch, re-arm/gaps, fire-only detections and unverified rates.
Real-log check at threshold 0.4, K/N 3/5 reproduced C++ exactly: one event at 1.5 s
for testpos01 and one at 1.0 s for teide_vent. These are first-alarm times, **not delays**.
