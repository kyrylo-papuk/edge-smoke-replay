# Kaggle training scripts

Two experiments, each a self-contained Kaggle script (`kaggle kernels push -p <folder>`):

- this folder: the **paired A/B ablation** of a single-frame detector (YOLO11n), described below;
- [`temporal/`](temporal/): **frame vs ConvGRU**, one script for two video sets: MmodalFire (the run
  reported in the main README, trained on a laptop GPU) and RISE (a Kaggle run), described at the end.

Results are in the main README.

# Paired A/B ablation

Status: runs on a phone-verified Kaggle account with two T4 GPUs. One A/B pair (pilots, 40 epochs
each, ONNX export) takes about 37 minutes; the kernel runs seeds 42, 43 and 44 one after another,
each into its own `ablation_s<seed>/` folder. The seed changes both the image sample and the
training run.

## Script push (no notebook cells)

`kernel_entry.py` is self-contained: it embeds the training source and requirements,
installs packages, discovers the attached dataset, and runs `--time 2 --epochs 40` once per seed.
Put your Kaggle username into `id` in `kernel-metadata.json`, then run from the repository root:

```bash
kaggle kernels push -p training
```

Metadata requests `machine_shape: NvidiaTeslaT4` (T4 ×2), documented by the
[Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).
Actual allocation is still unverified. If only one CUDA GPU is visible, the script
runs A and B sequentially and budgets using the **sum** of their pilot times.
Zero GPUs is a clear error. No paid fallback. The kernel defaults to private;
this does not determine the project's GitHub visibility or license.

After changing training source or requirements, run `python build_kernel_entry.py`
and the tests to regenerate/check the embedded copy. Requirements use Ultralytics
8.4.236 and ONNX Runtime 1.32.0; Python >=3.11 is required. NumPy 2 is allowed.

Select **GPU T4 x2**, Internet on. Kaggle only gives notebooks internet on phone-verified
accounts; without it `pip install` fails with "Temporary failure in name resolution"
even though `enable_internet` is true in the metadata. Add the dataset
[`sayedgamal99/smoke-fire-detection-yolo`](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo)
using Kaggle's Add Input. The [D-Fire authors link this mirror](https://github.com/gaia-solutions-on-demand/DFireDataset).
Its public file API preserves `AoF*`, `WEB*`, and `PublicDataset*`; see `source_check.json`.
Its `data.yaml` specifies `smoke=0, fire=1`. The script independently checks all 21,527
image identifiers, category totals, and both class box counts before removing **all**
`PublicDataset*`. It fails if names or counts changed; it never silently accepts a renamed mirror.

Upload this folder as notebook input or copy its files into `/kaggle/working/kaggle`.
In notebook cells, use the actual observed path for the attached D-Fire dataset:

```python
%pip install -r /kaggle/working/kaggle/requirements.txt
```

Restart the notebook kernel after installation if it had already imported NumPy/torch.

```bash
python /kaggle/working/kaggle/train_ablation.py \
  --dfire-root /kaggle/input/smoke-fire-detection-yolo \
  --out /kaggle/working/ablation --time 3 --epochs 20
```

If the attachment path differs, adjust `--dfire-root`. Omitting it uses kagglehub to
download the same dataset. Do not copy the full dataset to the laptop.

Default: 3,000 identical positives + 1,500 backgrounds. B replaces 750 backgrounds
with Pyro-SDIS v2 **train** negatives, at the exact HF revision recorded in the script.
Both runs use the same 600-image D-Fire validation subset. Source test images are
inventoried to check integrity, but never used for training or checkpoint selection.
The source validation split is **not proven scene-disjoint**. It is not the final replay test.

**416 pixels** reduces work relative to 512 and matches the baseline's input size;
this is a speed choice, not a claim of equal small-smoke accuracy. Both treatments
use the same image size, fixed batch 16, SGD, seed, learning-rate schedule and
augmentations. Color jitter/mosaic/mixup are disabled to simplify the experiment.
FP32 training avoids AMP-skipped updates; we check actual optimizer updates.
The expected update count is `epochs * ceil(train_images / batch)`.

First, one full pilot epoch runs for each variant (concurrently on two GPUs). Timing includes
validation; total pilot runtime also includes setup. Pilots are discarded. Both
final runs restart from a single downloaded COCO YOLO11n checkpoint. The slower
pilot sets the common epoch count on two GPUs; on one GPU we use their sum,
with a 35% timing margin and 10-minute export reserve.
No early stopping. Each process sees one GPU; this is two experiments, not DDP.

`--time` is **shared wall-clock hours for pilots, main training, and exports**, starting
after data preparation/checkpoint download. It is deliberately not passed as
Ultralytics `train(time=...)`: that option overrides epochs and can produce unequal
update budgets. At timeout both workers stop and `summary.json` marks the pair invalid.
Preparation/download time and quotas are additional. A time cap is not a GPU allocation guarantee.

Outputs:

- `main/{A,B}/weights/{best,last}.{pt,onnx}`, `main/{A,B}/results.csv`, logs and stats.
- `timing.json`, `summary.json`, `data_manifest.json` with source revisions, sample names,
  counts, hashes, exclusions, licenses and limitations; `pyro_audit.csv`.
- `best` is selected using the same validation criterion; prefer **last vs last** for
  a strict equal-update comparison. The exports are FP32, fixed `[1,3,416,416]`, batch 1,
  opset 17, no embedded NMS. Smoke-test checks runtime output shape and finiteness.
- YOLO11 input: RGB, 0–1, centred letterbox. Output: `[1,6,N]`, decoded xywh plus
  smoke/fire scores, **no objectness column**. Claude needs a separate adapter from Survany.

Empty Pyro **smoke** annotations alone do not prove no visible fire. For reviewed
backgrounds, run `--prepare-only`, inspect the selected images listed in `pyro_audit.csv`,
and mark `approved=1` only for confirmed backgrounds. Re-prepare in a fresh output
directory with `--pyro-approved-csv <csv>`; only approved examples are eligible.
For training an already prepared directory use `--prepared` (do not reuse a directory
that already has pilot/main runs). Unreviewed training is explicitly a provisional
experiment, not a clean two-class ground-truth claim.

Three seeds and differences between source domains limit causal claims. A failure to
improve is a valid result. Public distribution must include applicable AGPL source,
configuration and training scripts and retain third-party license notices. Dataset
licenses are publisher statements; this script does not redistribute source images.

Sources checked 2026-12-12:
[Pyro card](https://huggingface.co/datasets/pyronear/pyro-sdis/blob/ebfc02d0cba7f7dfe0623d13bcf0f0aa8a38e3ee/README.md),
[Ultralytics training options](https://docs.ultralytics.com/modes/train/).

## A note on the epoch counter

Ultralytics 8.4.236 fires `on_fit_epoch_end` once more after the final validation of `best.pt`,
and advances `trainer.epoch` before doing so. A counter driven by that callback reports 41 epochs
for 40. `EpochGate` counts an end only for an epoch that `on_train_epoch_start` opened. Runs made
before this fix trained correctly but marked themselves `invalid_pair`; for those, equal training
is checked from `optimizer_steps == batches == epochs * ceil(train_images / batch)` in
`stats.json` and from the number of rows in `results.csv`.

# Frame vs ConvGRU (`temporal/`)

One script, `train_temporal.py`, trains the same network twice per split: once judging every frame
alone and once with a ConvGRU state passed from frame to frame. It reads 36-frame 180x180 clips and
split files in the RISE format, so the same code runs on both video sets below.

## MmodalFire: the run in the main README

[MmodalFire](https://springernature.figshare.com/articles/dataset/MmodalFire_A_Multimodal_Dataset_Comprising_Video_and_Physical_Sensing_Data_for_Detecting_Indoor_Fires/28804448) (CC BY 4.0) is filmed in one room with a
fixed 1920x1080 camera: fires of cotton, n-heptane, polyurethane and wood, and dry ice, water mist
and an empty room as controls. `temporal/mmodalfire/build_clips.py` turns the raw recordings into
clips and by-day splits; its docstring states every rule. The CSV files next to it hold what was
read from the recordings and contain no video:

| File | Content |
|---|---|
| `recordings.csv` | clock range of each raw recording |
| `experiments.csv` | the authors' experiment list, mapped to recordings by clock time |
| `sources.csv` | a 540x540 box around the source of each experiment |
| `events.csv` | per experiment: last clean frame, first and last visible flame or smoke |
| `exclusions.csv` | parts left out, each with its reason |

```bash
cd training/temporal
python mmodalfire/build_clips.py cut OUT --videos <folder with the raw recordings>
python train_temporal.py --videos OUT/videos --splits-dir OUT/split --out RUN \
  --splits 0,1,2,3,4 --repeats 3 --epochs 8 --select last
python mmodalfire/report_groups.py OUT/clips.csv RUN groups.json groups.md
python score_videos.py prepare ../../data/test2/manifest.csv <datasets_root> CACHE
python score_videos.py score ../../data/test2/manifest.csv CACHE RUN ../../results/test2_cd
python mmodalfire/pair_table.py groups.json RUN ../../results/test2_cd/summary.json > pairs.md
```

`--select last` keeps the last epoch for both arms. On this data validation average precision
reaches 1.0 in the first epoch, so the default rule (best validation AP, first epoch wins a tie)
would keep a barely trained model. The validation part still fixes the alarm threshold.

The run in `results/temporal_mmodalfire/` took about 95 minutes on a laptop GPU with 4 GB. Its
`summary.json` says `invalid`: the strict budget check requires every planned optimizer step, and
the mixed-precision gradient scaler skipped 3 to 5 steps per run (the main README explains).

`score_videos.py` runs the trained models over whole videos from other places; its rules are in
[`data/test2/PROTOCOL.md`](../data/test2/PROTOCOL.md).

## RISE: the Kaggle run (appendix of the main README)

Records of the finished run: `results/temporal_rise/`.

Question: does information from earlier frames help to tell smoke from look-alikes?

- **Data:** [RISE](https://github.com/CMU-CREATE-Lab/deep-smoke-machine) (CC0), 12,567 clips of
  industrial smoke, 36 frames of 180x180 each, labelled smoke / no smoke per clip. The script uses
  the authors' camera-view splits S0, S1, S2 (no camera view is in both train and test) and their
  `label` key. Videos come from the authors' figshare archive (md5 checked), split files from
  their repository at a pinned commit.
- **Model:** MobileNetV3-small (ImageNet weights) to stride 16, 1x1 conv to 64 channels, one
  ConvGRU cell, global average pooling, linear. Clip score = mean of the 36 per-frame logits.
- **The one switch:** in the `gru` arm the ConvGRU state passes from frame to frame. In the
  `frame` arm the state input is the current frame's own features, so every weight is used but
  each frame is judged alone. Same parameters, optimiser, steps, frames and augmentation.
- **Selection:** checkpoint by validation average precision, threshold by best validation F1,
  then one pass over test. A second pass per split uses different seeds if the time budget allows.
- **Order check:** the trained `gru` arm scores test again with the frame order shuffled.
- **Edge form:** the script exports a streaming step, `(frame, state, first) -> (logit, new state)`,
  to ONNX, checks it against PyTorch and times it on CPU.

Limits: RISE is a timelapse (36 frames cover about six minutes), a different time scale from a
camera's 4–30 s verification window. RISE has no steam label; steam is among the negatives. A gain
of `gru` over `frame` shows that earlier frames carry useful information; it does not show that the
information is motion.

```bash
cd training/temporal
python -m unittest test_train_temporal      # numpy + torch (CPU), no data
python build_kernel_entry.py                # after any change to train_temporal.py
kaggle kernels push -p .                    # set your username in kernel-metadata.json first
```
