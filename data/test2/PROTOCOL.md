# Test 2: videos from other places

Written on 2026-12-14 before any model was run on these videos. Nothing below is tuned on them.

## What it is for

Experiment 2 trains and tests in one room (MmodalFire). Test 2 shows what happens to all four models
outside the data they were trained on. It is a description of transfer, not a benchmark: 38 short
videos, old and mostly 320x240.

## Videos

38 videos chosen from our coarse table of 317 public videos by one rule: fixed camera, picture
quality "ok", not used in Experiment 1, and from MIVIA Fire (18), KMU Fire & Smoke (14) or the
negative videos of the FIRESENSE fire set (6). `manifest.csv` lists them; `build_manifest.py`
rebuilds the list. The videos are third-party and are not part of this repository.

D-Fire surveillance videos are left out on purpose: models A and B were trained on D-Fire images,
so they would not be an independent test for them.

## Truth per video

| Truth | Rule | Videos |
|---|---|---|
| event | publisher labels it fire or smoke, or our table saw smoke or flame | 16 |
| no_event | publisher labels it negative and our table saw neither | 17 |
| unclear | everything else; listed separately, counted neither way | 5 |

Our table comes from 12 frames per video, so it is coarse. MIVIA Fire labels flame only: seven of its
"non-fire" videos show smoke and count as events here.

## Alarm rules

Models A and B (YOLO11n, C++ replay at 2 Hz): the setting chosen in Experiment 1 on its own
calibration clips, unchanged: score 0.45, 3 of the last 5 samples, class `smoke`. A second column
counts `smoke` or `fire` detections with the same numbers, because some event videos show flame only.

Models C and D (clip networks trained on MmodalFire):

- the whole frame is resized to 180x180 (training used a 540x540 crop around the fire source);
- frames are taken at 5 per second, as in training;
- windows of 36 frames, a new window every 18 frames; the state of D is reset for every window;
- window score = mean of the per-frame outputs, as in training;
- a video raises an alarm when at least one window reaches the threshold that the model fixed on
  its own MmodalFire validation part;
- a video with fewer than 36 frames at 5 per second is not scored and is listed as too short.

All trained models are scored (5 splits x 3 seeds per arm). Results are counts of videos per model,
with the median and range across models.

## Known limits

- Crop in training against whole frame here: scale, background and scene change at once. A failure
  on this set does not show that time is useless, and a success does not show that it helps.
- No onset labels, so no detection delay.
- One alarm anywhere in a video counts; on event videos an alarm before the event cannot be told
  from a correct one.
