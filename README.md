# edge-smoke-replay

A small C++ / ONNX Runtime benchmark that replays real videos through a smoke detector the way an
edge camera would run it. It measures what an operator actually feels: **alarm events** on
outdoor smoke look-alikes (steam, fog, clouds) versus smoke it still catches.

Built in one weekend as preparation for an interview with the Bosch AVIOTEC team. It is a pilot,
not a product evaluation, and it does not test or reproduce AVIOTEC. Every limitation I know of
is listed below.

What is in it:

1. **A replay pipeline** in C++ with a 2 Hz sampler, a 20×12 cell grid and a verification time,
   plus an offline evaluator that picks its settings on calibration scenes only.
2. **Edge measurements**: latency by thread count, peak memory, model size, INT8 quantisation
   and what it costs in accuracy.
3. **Experiment 1 – better data.** Do hard negative images reduce false alarms of a single-frame
   detector? A paired A/B fine-tune, three seeds.
4. **Experiment 2 – time.** Does a recurrent state over frames help? One network with one
   switch (per-frame vs ConvGRU) on indoor fire recordings with dry ice and water mist as
   controls, five by-day splits, three seeds.
5. **A transfer test.** All four model kinds on 38 videos from other places, by a protocol
   written before the run.

## Why this problem

Bosch's own AVIOTEC 8000i IR documents name these look-alikes directly:

- **Clouds** "may have similar behavior like smoke" and "may trigger false alarms"
  (*Planning manual*, F.01U.414.169, 2023-10, p. 33). Firmware 9.40 lists "better handling of
  blinking lights, image noise, and cloud reflections" for AVIOTEC (*CPP14 release letter*
  9.43.0010, 2025-07-07, section 8.3).
- **Steam**: "ascending steam of a machine, may trigger false alarms and should be avoided in
  the detection area" (*User manual*, F.01U.414.168, 2023.10, p. 45). The remedy offered there
  is a mask, which switches detection off, or delays it, in that part of the image. More
  generally, "continuous upward motion might lead to false alarms" (p. 7).
- **Fog**, snow and rain "can adversely affect the detection performance" (*User manual*, p. 7).
- An alarm is raised only after a **verification time**: 4–30 s for smoke, default 10 s;
  smaller values detect faster at a higher risk of false alarms (*User manual*, p. 44).

A per-frame detector plus a temporal confirmation rule is the cheapest version of that design.
This repository shows how far such a pipeline gets on look-alikes, and where it breaks.

### What Bosch documents, and what is my assumption

Documented (title, number and page in each case):

- The picture is divided into a **20×12 grid** and the algorithm decides per cell whether there
  is flame or smoke; the verification time is a global counter that starts when at least one
  cell is in alarm (*Planning manual*, p. 19). "Each grid cell can individually trigger an
  alarm"; a mask switches a cell off when it covers more than 50 % of it (*User manual*, p. 44).
  How the counter resets is not described.
- Detection is a deep learning network trained on an internal database and runs in the camera
  (*Planning manual*, p. 19).
- Smoke is detectable from **1.6 % of the picture width**: a 0.3 m wide plume at up to 7.8 m with
  the widest lens setting and 20.8 m with the narrowest (*Installation manual*, F.01U.414.171,
  2023-10, p. 15).
- The camera must be mounted horizontally; a 90° or 270° rotation is not permitted
  (*Installation manual*, p. 33).
- Sensor 2688×1520, up to 60 fps, PoE 7–12.95 W (*Datasheet*, V3, 2023-10-17).

Public Bosch patents, as I read them on Google Patents. Whether the product uses any of them is
not public, and I do not assume it does:

- US 12,387,581 B2: smoke detection with stacked **ConvLSTM** layers over image sequences.
- DE 10 2023 201 939 A1: a CNN whose output is a **grid of cells**, each classified as smoke,
  flames or neither.
- DE 10 2023 201 938 A1: grayscale frames with a background image subtracted as network input.

My assumptions, not Bosch statements:

- The horizontal-mount rule and the upward-motion warning suggest that motion direction matters
  to the product's algorithm.
- Hypothesis: in a single frame, steam is hard to tell from smoke. Experiment 1 tests it with
  better training data; if model B stops alarming on steam, the hypothesis is wrong and the
  results section says so. Experiment 2 tests the next hypothesis, that a state carried over
  earlier frames helps, on a different video set.

## Pipeline

```
video ─► sample at 2 Hz ─► letterbox 416 ─► ONNX Runtime (CPU, 2 threads) ─► decode + NMS
      ─► per-frame smoke score ─► K-of-N confirmation + re-arm ─► JSONL log (every box ≥ 0.05)
      ─► offline evaluator: boxes ─► 20×12 cells ─► verification rules ─► alarm events
         (threshold and K/N chosen on calibration scenes only, applied to test)
```

- `cpp/` – the replay binary `smoke_replay` (C++20, OpenCV 4, ONNX Runtime 1.32). It supports
  YOLOX-style raw grids and Ultralytics YOLO heads. Catch2 unit tests cover preprocessing,
  decoding, NMS and the temporal filter.
- `eval/run_replay.py` runs the binary on every clip in the manifest. `eval/evaluate.py`
  (standard library only) recomputes alarms offline from the logs for any threshold and rule.
  It splits **scenes**, not clips, into calibration and test by a fixed hash, so the same place
  never appears on both sides.
- **Grid.** The evaluator maps every smoke box onto a 20×12 grid: a cell is positive when a box
  covers more than half of it (the mirror of Bosch's mask rule), and a box too small for that
  marks the cell under its centre. Two verification rules are reported side by side: *any cell*
  positive for M samples in a row, and *the same cell* positive for M samples in a row. The
  second is my variant, not Bosch's algorithm.
- `scripts/quantize_int8.py`, `scripts/bench_edge.sh` – INT8 quantisation and the latency /
  memory benchmark.
- `training/` – training scripts for the two experiments.

## Baseline results (Survany YOLOX-tiny, not fine-tuned)

32 clips: 12 with smoke, 20 without (4 steam, 4 fog, 6 cloud, 6 other outdoor scenes).

**Test split** (24 clips, 19 scene groups). Threshold 0.45 and rule 3-of-5 were selected on
calibration scenes only: the fewest false alarm events while catching ≥ 90 % of positive clips.

| Slice | Clips | Clips with a false alarm | False alarm events | Smoke clips detected |
|---|---:|---:|---:|---:|
| Steam (vents) | 3 | **3 / 3** | 3 | – |
| Fog | 3 | **2 / 3** | 3 | – |
| Clouds | 4 | 0 / 4 | 0 | – |
| Other outdoor scenes | 5 | 1 / 5 | 1 | – |
| Smoke (incl. 1 white smoke) | 9 | – | – | 9 / 9 |

**Verification-time curve.** Same threshold, M positive samples in a row at 2 Hz, test split:

| M (window) | False alarm events | Negative clips with alarm | Smoke clips detected |
|---|---:|---:|---:|
| 1 (0.5 s) | 10 | 8 / 15 | 9 / 9 |
| 3 (1.5 s) | 7 | 6 / 15 | 9 / 9 |
| 5 (2.5 s) | 5 | 5 / 15 | 8 / 9 |
| 8 (4 s) | 3 | 3 / 15 | 8 / 9 |
| 20 (10 s, AVIOTEC default) | 2 | 2 / 15 | 7 / 9 |

Longer confirmation trades false alarms for misses, as the manual says. From 4 s on, fog and
other scenes raise no alarms, but **steam still does**: 3/3 vents at 4 s and 2/3 at 10 s. A vent
plume is confidently "smoke" for many seconds in a row. That is a model problem, not a timing
problem, and the motivation for the two experiments below.

On all 32 clips with the live defaults (0.50, 3-of-5): 12/12 smoke clips alarmed, 3/4 steam
and 2/4 fog clips raised false alarms, clouds and other scenes raised none
([table](results/baseline_survany/live_defaults_all_clips.md)).

Full reports: [results/baseline_survany/results.md](results/baseline_survany/results.md).

### The grid changes nothing for this detector

The *same cell* rule gives exactly the same curve as the frame-level rule above, for every M.
The reason is the size of the detections: a median smoke box of this model covers 66 of the 240
cells, so some cell stays positive whenever the frame does. A per-cell rule only pays off with a
detector that localises tightly. This one does not.

### What a mask would cost

Bosch's documented remedy for steam is a mask over the affected area. For every negative test
clip that raised an alarm, the table counts the cells that were ever positive, which is what one
would have to mask to silence it (an upper bound, not a minimal mask):

| Clip | Slice | Cells to mask (of 240) | Share of the picture |
|---|---|---:|---:|
| yellowstone_vent | steam | 240 | 100 % |
| transmission_gully_fog | fog | 180 | 75 % |
| hverir_vent | steam | 137 | 57 % |
| sutro_tower_fog | fog | 77 | 32 % |
| teide_vent | steam | 73 | 30 % |
| firesense_testneg02_808 | other | 18 | 8 % |

With boxes this large, masking the steam means switching off a third to all of the picture. A
mask is a real remedy only when the plume is small in the image or the detector localises it.

## Edge measurements

i5-11400H, WSL2 Ubuntu, ONNX Runtime 1.32 CPU, one 70 s clip sampled at 5 Hz (351 frames per run).
Latency is pre-processing + inference + decode + NMS per frame. Memory is the peak resident set
of the whole process, including OpenCV video decoding.

| Model | Threads | p50, ms | p95, ms | Peak memory, MB | File, MB |
|---|---:|---:|---:|---:|---:|
| YOLOX-tiny FP32 (baseline) | 1 | 60.6 | 67.3 | 171 | 20.2 |
| | 2 | 35.2 | 50.6 | 172 | |
| | 4 | 27.8 | 37.5 | 172 | |
| YOLOX-tiny INT8 | 1 | 24.1 | 27.8 | 136 | 5.5 |
| | 2 | 16.8 | 22.1 | 135 | |
| | 4 | 13.5 | 16.5 | 135 | |
| YOLO11n FP32 (Experiment 1, model A) | 1 | 30.9 | 34.3 | 158 | 10.5 |
| | 2 | 20.3 | 28.6 | 156 | |
| | 4 | 15.0 | 22.2 | 156 | |

- **Threads.** Going from 1 to 2 threads cuts latency by 42 %; from 2 to 4 only by a further
  21 %. At the 2 Hz the protocol needs (500 ms per frame), one thread is already eight times faster
  than required.
- **INT8** (static QDQ quantisation, 200 calibration frames taken from calibration scenes only,
  per-channel weights): 2.1–2.5× faster, 3.7× smaller on disk, 21 % less memory.
- **What INT8 costs.** It is not free here. Over 1,812 frames the smoke score moves by 0.007 in
  the median but by 0.18 at the 95th percentile, and 99 frames (5.5 %) end up on the other side
  of the 0.45 threshold. At alarm level: the same 9/9 smoke clips at the default setting, one
  more false alarm clip (7/15 instead of 6/15 negative clips), and at a 10 s verification time
  5/9 smoke clips instead of 7/9. Keeping the detection head in float did not help (100 frames),
  so the error comes from the backbone. I would not ship this INT8 model without percentile or
  entropy calibration, or quantisation-aware training; percentile calibration ran out of memory
  on this laptop.
- **A bug INT8 exposed.** The quantised model fired on the grey letterbox padding. After mapping
  back to the frame those boxes had zero height, and the evaluator rejected the log. The C++
  decoder now drops boxes with less than one pixel inside the frame (unit-tested); the float
  model's logs are unchanged by this.
- A camera SoC is slower than this laptop. These numbers show ratios, not on-camera speed.

Raw numbers: [results/edge/](results/edge/), INT8 comparison:
[results/int8_vs_fp32/results.md](results/int8_vs_fp32/results.md).

## Experiment 1 – better data: do hard negatives help?

Question: if half of the ordinary negative images are replaced by **hard negatives from
wildfire cameras** (Pyro-SDIS images with an empty smoke annotation), does a small single-frame
detector raise fewer alarms on steam and fog without losing smoke?

- **A** – YOLO11n fine-tuned on 3,000 D-Fire positive images plus 1,500 ordinary negatives.
- **B** – the same, but 750 of the negatives are Pyro-SDIS images. They were selected by their
  empty annotation and not checked by hand.
- Same positives, image size, epochs, optimizer steps and augmentation settings (shift, scale
  and horizontal flip; colour jitter, mosaic and mixup are off). The only configured difference
  is the 750 negatives.
- **Three seeds** (42, 43, 44). A seed changes both the sample of images and the training
  randomness.
- All six models are exported to ONNX and replayed through the same C++ binary. One setting
  (threshold 0.45, 3-of-5), chosen on calibration scenes with the baseline, is applied to all.

Test split, 9 smoke clips and 15 negative clips:

| Seed | Model | Smoke clips detected | Negative clips with alarm | Steam | Fog | Cloud | Other | False alarm events |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| – | baseline (not fine-tuned) | 9/9 | 6/15 | 3/3 | 2/3 | 0/4 | 1/5 | 7 |
| 42 | A | 6/9 | 4/15 | 2/3 | 1/3 | 1/4 | 0/5 | 4 |
| 42 | B | 6/9 | 6/15 | 3/3 | 1/3 | 1/4 | 1/5 | 6 |
| 43 | A | 6/9 | 5/15 | 2/3 | 1/3 | 1/4 | 1/5 | 5 |
| 43 | B | 7/9 | 6/15 | 2/3 | 2/3 | 1/4 | 1/5 | 7 |
| 44 | A | 6/9 | 4/15 | 2/3 | 2/3 | 0/4 | 0/5 | 4 |
| 44 | B | 6/9 | 5/15 | 2/3 | 2/3 | 1/4 | 0/5 | 5 |

What this shows:

- **No false-alarm reduction at the shared setting.** B has more negative clips with an alarm
  than A in every seed (+2, +1, +1) and never fewer false alarm events; in seed 43 it detects one
  more smoke clip. Each difference is one or two clips out of 15. This is "no benefit shown in
  this pilot", not a general verdict on hard negatives.
- **Steam stays.** A alarms on 2 of 3 steam clips in every seed; B on 3, 2 and 2. Two vents
  (`hverir_vent`, `yellowstone_vent`) and one fog clip (`transmission_gully_fog`) raise an alarm
  in all seven models, the baseline included. The hypothesis that steam is hard to tell from
  smoke in a single frame is not refuted by this data change. It is not proven either: these are
  three clips.
- **The fine-tuned YOLO11n models detect fewer smoke clips than the baseline** at this setting:
  6–7 of 9 against 9 of 9. The baseline is a different detector (YOLOX-tiny) with its own
  training history, so this does not show that fine-tuning made YOLO11n worse. They miss the same
  clips almost every time: `firesense_testpos03_819` (thin bluish
  smoke from a small ground fire) and `firesense_testpos06_822` / `07_823` (pale smoke in front of a pale wall). With
  4,500 images and light augmentation this is a controlled comparison, not a tuned detector.
- **Calibrating each model separately gives mixed trade-offs,** with no consistent gain on both
  measures. Seed 42: B detects 8 of 9 smoke clips against 6 for A, with 6 against 5 negative
  clips alarming. Seed 44: B has 5 negative clips alarming against 7 for A, but 6 against 7 smoke
  clips. Both the threshold (0.25 to 0.50) and the K-of-N rule change between models, on 8
  calibration clips.
- **One possible explanation, not tested:** the Pyro-SDIS negatives are distant landscapes seen
  by wildfire cameras, while the look-alikes in the test are close-range vents and fog.

Checks on the experiment itself:

- **Matched training budget.** The training script's own verdict marks all three pairs as
  invalid: its epoch counter reported 41 epochs for 40, a bug fixed after this run had started
  (see [training/README.md](training/README.md)). That verdict is kept in
  `results/ablation_training/`. `eval/check_ablation_pairs.py` re-checks the raw records
  instead: epochs 1..40 in order, 11,280 batches = 11,280 optimizer steps = 40 × ⌈4500/16⌉ in
  each arm, the same initial checkpoint, training arguments that differ only in the data path,
  and exported ONNX files that match their recorded hashes
  ([result](results/ablation_training_check.json)). A matched budget does not mean identical
  weight updates: the negatives differ on purpose.
- **Repeatability.** Seed 42 was trained in two separate runs. The recorded post-NMS smoke
  scores match on all 1,812 sampled frames of the 32 clips, for A and for B (log precision: four
  decimals, score floor 0.05). This is an observation about two runs in one environment, not a
  claim of bit-identical weights.
- **What a seed changes.** Both the sample of training images and the training randomness, so
  the two effects are not separated. All seeds are evaluated on the same 24 test clips: three
  seeds are not three independent test sets.

Time from clip start to the first alarm, on the smoke clips each model detects (test split,
shared setting, 2 Hz sampling, so the resolution is 0.5 s):

| Model | Smoke clips with an alarm | Median, s | Longest, s |
|---|---:|---:|---:|
| Baseline | 9/9 | 1.0 | 20.5 |
| A, seeds 42 / 43 / 44 | 6/9, 6/9, 6/9 | 3.5 / 2.3 / 2.0 | 6.5 / 6.5 / 12.0 |
| B, seeds 42 / 43 / 44 | 6/9, 7/9, 6/9 | 2.3 / 1.5 / 2.0 | 8.0 / 6.5 / 6.5 |

This is **not** a time-to-detection measurement. Smoke is already visible in the first frame of
all 12 smoke clips, so the onset is 0 everywhere and the number is "seconds of video until the
alarm", with at least 1 s of that taken by the 3-of-5 rule itself. The medians are also taken
over different clips, because the models detect different ones. Measuring how early a growing
fire is caught needs clips that start before the smoke does; this set has none.

Full table with per-model calibration and the verification-time curve:
[results/ablation_seeds.md](results/ablation_seeds.md). Training records:
[results/ablation_training/](results/ablation_training/). Models: `models/ablation/`.

## Experiment 2 – time: does a recurrent state over frames help?

Question: with the same small network, the same clips and the same training budget, does passing
a ConvGRU state from frame to frame change the alarms, compared with judging every frame alone?

What it tests is **fire against no fire in one room**, with dry ice and water mist as controls.
Most positive clips show flame. It is not a test of smoke against machine steam.

- **Data.** MmodalFire (CC BY 4.0): one room, a fixed 1920×1080 camera at 25 fps, recorded on
  five days. 34 experiments are used: 26 fires (cotton, n-heptane, polyurethane, wood), 3 with dry
  ice, 3 with water mist, 2 with an empty room. Each was matched to its recording by the clock
  shown in the picture.
- **Clips.** 36 frames at 5 frames per second (7.2 s) of a 540×540 box around the source, scaled
  to 180×180. 2,208 clips: 1,440 fire (1,081 with flame, 203 after the flame, 156 smoke before
  any flame), 458 before the fire starts, 117 dry ice, 165 mist, 28 empty room.
- **Labels.** Two classes, alarm and no alarm. Event boundaries per experiment were proposed by
  a vision model from 32 frames and are accurate to 18–94 s; the stretch between "still clean"
  and "visible" is not used. Parts with a changed view or nothing visible are left out, each
  listed with its reason in `training/temporal/mmodalfire/exclusions.csv`.
- **Splits by recording day.** The camera was re-aimed between days, so the test part is always
  one whole day. Five splits. Validation is one held-out experiment of each kind from the other
  days. Train and validation keep every second fire clip, so that the threshold is not chosen
  under a two-to-one class ratio; the test part keeps all clips.
- **Model.** MobileNetV3-small (ImageNet weights) to stride 16, a 1×1 convolution to 64
  channels, one ConvGRU cell, global average pooling, a linear layer: 415,225 parameters. The
  clip score is the mean of the 36 per-frame outputs.
- **The one switch.** In the **ConvGRU** arm the state passes from frame to frame. In the
  **frame** arm the state input is the current frame's own features, so every weight is used but
  each frame is judged alone. Same parameters, optimiser, epochs, clips and augmentation.
- **Training.** 8 epochs, three seeds per split: 15 pairs, 30 models. Both arms keep the last
  epoch, a rule fixed before this run: validation average precision is 0.97 or higher after the
  first epoch (0.99 or higher in 27 of the 30 models) and leaves almost nothing to rank epochs
  by. The alarm threshold is the best-F1 threshold on validation; test is scored once.
- **Order control.** Every ConvGRU model scores its test clips three more times, each time with
  the frames of every clip in a different shuffled order.
- **Edge form.** Each model exports a streaming step `(frame, state, first) -> (score, new state)`
  to ONNX: 1.7 MB, 1.1 to 3.4 ms per 180×180 frame on the laptop CPU with two threads. `first`
  resets the state: 1 on every frame gives the frame network, 1 on the first frame only gives
  the ConvGRU network. The recorded single-step export checks differ from PyTorch by less than
  4e-6.

Clips with an alarm on the held-out day. The three entries in a cell are the three seeds; in the
last column each entry is the lowest and highest count over the three shuffled orders:

| Test day | Clips shown | Clips | Frame network: clips with alarm | ConvGRU network: clips with alarm | ConvGRU, frames shuffled (three orders) |
|---|---|---:|---|---|---|
| 2 Aug | fire, all phases | 235 | 183 / 163 / 211 | 201 / 146 / 229 | 197–198 / 145–149 / 230 |
| 2 Aug | fire: flame visible | 178 | 131 / 111 / 157 | 150 / 99 / 172 |  |
| 2 Aug | fire: after the flame | 57 | 52 / 52 / 54 | 51 / 47 / 57 |  |
| 2 Aug | no event | 94 | 1 / 1 / 1 | 2 / 0 / 8 | 1–3 / 0–1 / 8–11 |
| 3 Aug | fire, all phases | 584 | 579 / 544 / 572 | 583 / 574 / 575 | 583 / 571–576 / 576–577 |
| 3 Aug | fire: flame visible | 514 | 509 / 474 / 502 | 513 / 504 / 505 |  |
| 3 Aug | fire: after the flame | 70 | 70 / 70 / 70 | 70 / 70 / 70 |  |
| 3 Aug | no event | 152 | 29 / 22 / 24 | 46 / 22 / 29 | 45–46 / 20–22 / 26–29 |
| 4 Aug | fire, all phases | 119 | 119 / 119 / 119 | 119 / 119 / 119 | 117–119 / 119 / 119 |
| 4 Aug | fire: flame visible | 118 | 118 / 118 / 118 | 118 / 118 / 118 |  |
| 4 Aug | fire: after the flame | 1 | 1 / 1 / 1 | 1 / 1 / 1 |  |
| 4 Aug | vapour (dry ice or mist) | 117 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0–1 / 0 |
| 4 Aug | no event | 19 | 0 / 0 / 0 | 0 / 19 / 0 | 0 / 17–19 / 0 |
| 8 Aug | fire, all phases | 262 | 243 / 259 / 245 | 239 / 247 / 247 | 239–241 / 248–250 / 246–248 |
| 8 Aug | fire: flame visible | 246 | 227 / 243 / 229 | 223 / 231 / 231 |  |
| 8 Aug | fire: after the flame | 16 | 16 / 16 / 16 | 16 / 16 / 16 |  |
| 8 Aug | no event | 73 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 10 Aug | fire, all phases | 240 | 231 / 237 / 200 | 175 / 226 / 233 | 177–180 / 227–228 / 234–235 |
| 10 Aug | fire: flame visible | 25 | 25 / 25 / 25 | 16 / 25 / 25 |  |
| 10 Aug | fire: smoke, no flame yet | 156 | 147 / 153 / 132 | 100 / 146 / 149 |  |
| 10 Aug | fire: after the flame | 59 | 59 / 59 / 43 | 59 / 55 / 59 |  |
| 10 Aug | vapour (dry ice or mist) | 165 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 10 Aug | no event | 148 | 0 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

All 15 pairs, the experiments behind each false alarm and the per-model records:
[results/temporal_mmodalfire/](results/temporal_mmodalfire/).

What this shows:

- **No consistent gain from the recurrent state.** The ConvGRU network alarms on more fire clips
  in 7 pairs, the frame network in 5, and 3 are equal. The spread between seeds of one arm is as
  large as the difference between arms: on 2 August the frame network finds 163 to 211 of 235 fire
  clips and the ConvGRU network 146 to 229.
- **The ConvGRU network raises more false alarms, not fewer.** On clips without an event it has
  the larger count in 5 pairs and the smaller in 2. In one run (4 August, seed 112) it alarms on
  all 19 clips before the fire of one experiment, where the other five models of that day raise
  none.
- **Correct frame order adds nothing measurable.** The ConvGRU output does depend on order, but
  little: with shuffled frames a clip score changes by 0.012 in the median (thresholds are 2 to
  6 on that scale), and a median of 3 clips per evaluation change sides, 16 at most, out of 255
  to 736. The changes go both ways, so the totals move by at most 5 fire clips and 3 no-event
  clips, and the shuffled network is neither better nor worse. This does not show that the
  network ignores time; it shows no advantage from the true order in this experiment. The
  appendix repeats the control on a second video set.
- **Dry ice and mist raised no alarm:** 0 of 117 dry-ice clips in the six models tested on
  4 August and 0 of 165 mist clips in the six models tested on 10 August. Each vapour kind is
  tested on a day when it was absent from training: dry ice occurs only on 4 August and mist only
  on 10 August. On 10 August the training days also hold no smoke without flame, and the frame
  network still alarms on 132 to 153 of those 156 clips. So the network that judges every frame
  alone and averages 36 of them was enough to tell these vapours from fire in this room. One
  shuffled-order evaluation of one ConvGRU model alarms on 1 dry-ice clip. This is three dry-ice
  and three mist experiments in one room, and the vapour sources may differ from the fire tray
  in more than the vapour itself.
- **One scene causes most false alarms.** In all six models of 3 August, 22 to 29 of the 29
  clips before the fire of experiment `mm_07` raise an alarm. In five of the six models these
  are all, or all but one, of that day's false alarms. In those frames the cotton lies on the tray and does not burn; there is a bright
  sunlit patch on the wall behind it. I do not know which part of the picture the networks react
  to.
- **Every fire experiment gets an alarm** in 29 of the 30 models; one ConvGRU model misses one of
  the four experiments of 2 August.

Checks on the experiment itself:

- **Training budget.** The script's own strict verdict marks all pairs as invalid, and that
  verdict is kept in `results/temporal_mmodalfire/summary.json`. The reason: with mixed precision
  the gradient scaler skips an optimizer step when it finds non-finite gradients, and every run
  made 3 to 5 steps fewer than the 376 to 496 planned. The two arms of a pair differ by at most 2
  steps. I report this instead of relaxing the check.
- **What a seed changes.** Initialisation of the new layers, batch order and augmentation. All
  three seeds of a split are tested on the same day, so they are not independent test sets.
- **Thresholds differ between models** (2.0 to 5.8 on the output scale), because each is chosen on
  its own validation part of 240 to 315 clips. Part of the spread between seeds is the threshold.

## Test 2 – all four model kinds on videos from other places

38 videos from three other public sets (MIVIA Fire 18, KMU Fire & Smoke 14, negative videos of
the FIRESENSE fire set 6): fixed camera, acceptable picture, not used in Experiment 1. The rules
were written before any model ran on them: [data/test2/PROTOCOL.md](data/test2/PROTOCOL.md).
Truth per video: 16 with an event, 17 without, 5 unclear and counted on neither side.

Models A and B run through the C++ replay with the Experiment 1 setting unchanged (0.45, 3 of 5):

| Seed | Model | Event videos with alarm, class `smoke` | Same, `smoke` or `fire` | No-event videos with alarm, class `smoke` |
|---|---|---:|---:|---:|
| 42 | A | 4/16 | 6/16 | 2/17 |
| 42 | B | 6/16 | 8/16 | 0/17 |
| 43 | A | 7/16 | 8/16 | 0/17 |
| 43 | B | 5/16 | 6/16 | 0/17 |
| 44 | A | 5/16 | 7/16 | 3/17 |
| 44 | B | 6/16 | 8/16 | 2/17 |

With `smoke` or `fire` the no-event column is the same except for B of seed 44, which has 3 of 17.

Models C (frame) and D (ConvGRU) see the whole frame at 180×180, in windows of 36 frames, each
with the threshold from its own validation part. Three videos are too short for a window, which
leaves 15 event and 15 no-event videos:

| Network | Models | Event videos with alarm, median (range) | No-event videos with alarm, median (range) |
|---|---:|---:|---:|
| C, frame | 15 | 7 (2–10) of 15 | 2 (1–7) of 15 |
| D, ConvGRU | 15 | 7 (1–11) of 15 | 3 (0–7) of 15 |

What this shows:

- **Weak transfer for every kind.** At its frozen threshold the median model of each kind alarms
  on about half of the event videos or fewer; the best single models reach 10 or 11 of 15. A and
  B were trained on outdoor fire images, C and D on one indoor room; these videos are old, small
  and mostly outdoor. The kinds follow different protocols and are not ranked against each other.
- **A against B stays undecided,** as in Experiment 1: B finds more event videos in two seeds
  and fewer in one, with 0 to 3 false-alarm videos on either side.
- **D alarms more often than C on both sides:** more event videos in 7 pairs against 4, and more
  no-event videos in 9 pairs against 4. Counts at fixed thresholds do not show better separation.
- **Fog is the common false alarm.** One fog video (`kmu_008`) alarms in 15 of 15 C models, 13 of
  15 D models and 3 of the 6 YOLO models. A and B raise no alarm on any of the four no-event
  videos with clouds.
- **One "event" may be steam.** The publisher lists `kmu_001` as indoor smoke; in the frames it
  looks like white vapour from a box. No model of any kind alarms on it. I could not settle from
  the frames what it is.

Per-video table: [results/test2.md](results/test2.md).

## Appendix – the same comparison on an outdoor timelapse set (RISE)

Before MmodalFire was prepared I ran the same script on [RISE](https://github.com/CMU-CREATE-Lab/deep-smoke-machine)
(CC0): 12,567 clips of industrial smoke from fixed cameras, 36 frames each, one frame about every
ten seconds, with the authors' camera-view splits S0 to S2. Two seeds per split, 12 models, on free
Kaggle GPUs. Here the checkpoint is chosen by validation average precision, the script's default.

| Split | Seed | Test clips | F1, frame | F1, ConvGRU | F1, ConvGRU with shuffled frames | Frame: false alarms / misses | ConvGRU: false alarms / misses |
|---|---|---:|---:|---:|---:|---:|---:|
| S0 | 100 | 3,182 | 0.636 | 0.608 | 0.603 | 218 / 529 | 333 / 521 |
| S0 | 110 | 3,182 | 0.621 | 0.608 | 0.603 | 395 / 473 | 592 / 408 |
| S1 | 101 | 3,219 | 0.618 | 0.677 | 0.676 | 1018 / 169 | 477 / 307 |
| S1 | 111 | 3,219 | 0.635 | 0.592 | 0.589 | 737 / 260 | 610 / 397 |
| S2 | 102 | 3,284 | 0.618 | 0.661 | 0.661 | 1116 / 224 | 1180 / 82 |
| S2 | 112 | 3,284 | 0.637 | 0.622 | 0.623 | 1310 / 86 | 1347 / 111 |

The totals look the same on a set more than five times larger and from another domain: the
ConvGRU network has the higher F1 in 2 of 6 pairs and the lower in 4, and shuffling the frames
moves its F1 by 0.005 or less. Per-clip changes were not saved in that run. The strict budget check is `invalid` here for the same reason (3 or 4 skipped steps
of about 3,900 per run). RISE is a timelapse without a steam label, so this run says nothing
about look-alikes; it is here because it repeats the order control. Records:
[results/temporal_rise/](results/temporal_rise/).

## Limitations (read before trusting any number)

- **Small test set.** 32 short clips with clip-level labels; the test split has 15 negative and
  9 positive clips from 19 scene groups. One clip changes a result materially, so results are
  given as clip counts, never as percentages, and this set cannot establish a difference that
  generalises.
- **Detection delay.** "Smoke clips detected" is a clip-level proxy: an alarm before the smoke
  appears would also count. Onset times are in `data/smoke_onsets.txt`: proposed from contact
  sheets of 12 frames per clip and confirmed by eye by one person. All 12 are 0 s, because every
  smoke clip starts with the smoke already visible, so the set cannot measure how early a
  developing fire is detected. I looked for open video that starts before the smoke does and found
  none that fits an indoor fixed camera and can be downloaded directly: HPWREN FIgLib has 40
  minutes before each ignition, but it is long-range wildfire at one frame per minute
  (CC BY-NC); the NIST fire calorimetry videos are indoor but time-compressed with a plot
  overlay; ONFIRE 2025 (annotated fire start) is given on request. Part of the MIVIA fire
  detection set is used in Test 2, without onset labels.
- **Alarms per hour are not reported.** Most clips are not fully reviewed or have an unverified
  time base, and 3 cloud clips are timelapses. Counts are given instead of rates.
- **Not AVIOTEC.** The product analyses spatio-temporal patterns: plume speed, direction and
  width on a 20×12 cell grid (*Planning manual*, pp. 19–21, 49). The detector here sees one frame
  at a time. The grid, the K-of-N rule and the verification time are my reconstruction from the
  manuals and are not equivalent to the product's logic.
- **Resolution.** The camera has a 2688×1520 sensor and detects smoke from 1.6 % of the picture
  width, about 43 px (*Datasheet*, V3, 2023-10-17). That is a 0.3 m wide plume at 7.8 m with a
  100° field of view and at 20.8 m with 48.5° (*Installation manual*, p. 15). Both models here take
  a 416 px input, where 1.6 % is about 7 px. Downsampling may limit the detection of small
  plumes; I did not isolate this experimentally, and Bosch's geometric threshold does not carry
  over to these detectors.
- **Experiment 1 is a controlled comparison, not a tuned model.** 4,500 training images, 40
  epochs, light augmentation, one configured difference between A and B. The fine-tuned models
  are not expected to beat a model trained for accuracy. The 750 Pyro-SDIS negatives were not
  checked by hand, and there is no YOLO11n control without fine-tuning. Validation numbers printed during
  training are not reported: D-Fire's train and validation images can be neighbouring frames of
  one video.
- **Experiment 2 is one room and mostly flame.** MmodalFire has 34 usable experiments in one
  room; the positive clips show flame in 1,081 of 1,440 cases, and smoke without flame comes from
  four wood experiments on one day. Vapour is three dry-ice and three mist experiments. The
  result says nothing about steam from a machine, and "alarm" there means fire, not smoke. Its
  numbers cannot be compared with the replay tables, and it does not measure whether time fixes
  the errors that model B still makes.
- **Experiment 2 labels are coarse.** Event boundaries were proposed by a vision model from 32
  frames per experiment and are accurate to 18–94 s; the stretch between "still clean" and
  "visible" is not used. I did not review every boundary by eye, and detection delay is not
  reported for that reason.
- **Clip scores are not alarms.** In Experiment 2 an alarm is one 7.2 s clip over a threshold.
  There is no verification time on top, so its counts are not comparable with alarm events.
- **Test 2 is a description, not a benchmark.** 38 old videos, mostly 320×240, truth from the
  publishers' labels and a table built from 12 frames per video. Models C and D were trained on
  a crop around the source and see the whole frame there.
- **Domain.** FIRESENSE positives are 2017-era clips. Steam clips are geothermal vents, standing
  in for industrial steam. One fog clip is filmed from a moving car.
- **Laptop CPU timing** is not on-camera timing.

## What I would do next

1. **Give the recurrent network something only time can show.** In Experiment 2 the ConvGRU
   gained nothing measurable from frame order. My hypothesis is that nothing in the set-up made
   time necessary. I would try the two inputs Bosch's patents describe: frames in direct
   succession at full frame rate (US 12,387,581 B2) and grayscale frames with the background
   removed (DE 10 2023 201 938 A1), and a loss on every frame instead of the clip mean.
2. **Train on look-alikes that move like smoke.** Machine steam next to real smoke, filmed by a
   fixed camera from before the event. I did not find such a set that downloads directly; some
   sets are given only on request by e-mail.
3. **Put the temporal model behind the detector in C++.** Experiment 2 exports a streaming step
   `(frame, state) -> (score, new state)` to ONNX. The next step is to run it on the cells the
   detector marks, with the camera's verification time on top.
4. **Fix INT8 properly:** percentile or entropy calibration on a machine with more memory, or
   quantisation-aware training, then repeat the alarm-level comparison.
5. **Raise the input resolution or tile the frame.** 416 px discards most of what a 2688×1520
   sensor sees; the cost in latency is measurable with the same benchmark.
6. **Annotate onsets and event intervals for every clip**, then report event recall and alarms
   per hour instead of clip counts.
7. **Run on real edge hardware** (an ARM board with NNAPI, or an NPU through an ONNX Runtime
   execution provider) instead of a laptop CPU.

## Reproduce

Linux (tested on Ubuntu 26.04 under WSL2) with CMake ≥ 3.20, Ninja, a C++20 compiler and the
OpenCV development package.

```bash
scripts/fetch_onnxruntime.sh          # ONNX Runtime 1.32.0 into third_party/
scripts/fetch_models.sh               # Survany YOLOX-tiny ONNX, SHA-256 checked
python3 scripts/fetch_clips.py        # 32 clips into data/clips/, SHA-256 checked (~260 MB)

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build && ctest --test-dir build

# Baseline: replay, then evaluate (grid, mask cost, verification curve, delay)
python3 eval/run_replay.py --manifest data/clips_manifest.csv --clips-root data/clips \
  --model models/survany_yolox_tiny_416.onnx --kind yolox --out runs/survany
python3 eval/evaluate.py --manifest data/clips_manifest.csv --logs survany=runs/survany \
  --onsets data/smoke_onsets.txt --out runs/eval_survany
python3 -m unittest discover -s eval -p "test_*.py"

# Edge measurements (INT8 needs: pip install onnx onnxruntime opencv-python numpy)
python3 scripts/quantize_int8.py --model models/survany_yolox_tiny_416.onnx --kind yolox \
  --split results/baseline_survany/split_manifest.csv --manifest data/clips_manifest.csv \
  --clips-root data/clips --out models/survany_yolox_tiny_416.int8.onnx
scripts/bench_edge.sh data/clips/firesense_testpos07_823.avi results/edge/bench.tsv \
  fp32=models/survany_yolox_tiny_416.onnx:yolox int8=models/survany_yolox_tiny_416.int8.onnx:yolox

# Experiment 1: from a downloaded Kaggle output folder to the three-seed table
scripts/eval_ablation_seeds.sh <kaggle_output_dir> ablation

# Test 2: A and B on the 38 videos with the Experiment 1 setting, then the per-video table
python3 eval/run_replay.py --manifest data/test2/manifest.csv --clips-root <datasets_root> \
  --model models/ablation/s42_A.onnx --kind yolo --out runs/test2_s42_A     # same for the other five
python3 eval/apply_fixed_setting.py --manifest data/test2/manifest.csv \
  --setting results/ablation_s42/results.json --logs s42_A=runs/test2_s42_A ... --out results/test2_ab
python3 eval/test2_table.py data/test2/manifest.csv results/test2_ab/per_video.csv \
  results/test2_cd/per_video.csv > results/test2.md
```

Training for both experiments, the clip builder for Experiment 2 and the transfer test: see
[training/README.md](training/README.md) and [data/test2/PROTOCOL.md](data/test2/PROTOCOL.md).
Experiment 1 is one `kaggle kernels push` on a free GPU; Experiment 2 ran on a laptop GPU with
4 GB in about 95 minutes for all 30 models.

## Licenses and attribution

- **Code in this repository:** AGPL-3.0 (see `LICENSE`). The Experiment 1 training script uses
  Ultralytics, which is AGPL-3.0, and the fine-tuned YOLO11n weights inherit that license.
- **Baseline model:** Survany fire/smoke YOLOX-tiny ONNX weights, Apache-2.0
  ([model card](https://github.com/PacifAIst/survany/blob/main/models/fire-smoke/MODEL_CARD.md)).
  Only the weights are used, none of Survany's application code.
- **Experiment 1 data:** D-Fire (CC0; `PublicDataset*` images are excluded because they keep
  their original terms) and Pyro-SDIS v2.0 (Apache-2.0, pinned Hugging Face revision).
- **Experiment 2 data:** MmodalFire, a multimodal dataset of indoor fires
  ([figshare](https://springernature.figshare.com/articles/dataset/MmodalFire_A_Multimodal_Dataset_Comprising_Video_and_Physical_Sensing_Data_for_Detecting_Indoor_Fires/28804448)),
  CC BY 4.0. No video is redistributed here: the repository holds the tables I derived from the
  recordings (clock ranges, crop boxes, event frames, exclusions) and the result numbers.
- **Test 2 videos:** MIVIA Fire Detection Dataset (Creative Commons, variant not stated on the
  page), KMU Fire & Smoke (the page says academic research only) and the FIRESENSE fire set
  (Zenodo record 836749, CC BY 4.0). Not redistributed; `data/test2/manifest.csv` lists the files.
  D-Fire's surveillance videos are left out of the test because models A and B were trained on
  D-Fire images.
- **Appendix run:** RISE (Hsu et al., AAAI 2021), CC0; see `training/README.md`.
- **Experiment 2 backbone:** MobileNetV3-small from torchvision (BSD-3-Clause) with its ImageNet
  weights. torchvision notes that pre-trained weights may carry terms derived from the training
  dataset.
- **Clips are not redistributed.** `scripts/fetch_clips.py` downloads them from the original
  sources. Every clip's author, license and source URL is in `data/clips_manifest.csv`:
  - FIRESENSE smoke video set (Zenodo record 836749), N. Grammalidis, K. Dimitropoulos,
    E. Cetin, CC BY 4.0;
  - Wikimedia Commons clips under CC0, CC BY 2.0/3.0 and CC BY-SA 3.0/4.0, each credited to its
    author in the manifest.
- Bosch documents are cited by title, document number and page. They are not included here.
