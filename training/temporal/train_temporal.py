#!/usr/bin/env python3
"""Does time help? One network, one switch, on RISE (industrial smoke, 12,567 clips, CC0).

Two arms share every layer, every hyper-parameter and every training step:
  gru    the ConvGRU state flows from frame to frame;
  frame  the state input of the same ConvGRU is the current frame's own features, so every
         weight is in use but each frame is judged alone.
Both arms start from the first frame's features, see all 36 frames of a clip and average the
per-frame logits, so the only difference is whether information passes between frames.
(A zero state in the frame arm would leave the recurrent weights unused: equal parameter
count, unequal capacity. Feeding the frame's own features avoids that.)

What this can and cannot show: a gain of gru over frame says that information from earlier
frames helps. It does not say which information (motion, or simply more evidence).

Extra check on the trained gru arm: score the test clips again with the frame order
shuffled. A model that uses motion should lose; the frame arm cannot change by construction.

Data: the authors' camera-view splits (S0, S1, S2 ...); no view is in both train and test.
Labels: the `label` key of the split files (smoke / no smoke per clip). RISE has no separate
steam label; steam is among the negatives.

Run one arm:      train_temporal.py --worker config.json
Run everything:   train_temporal.py --videos DIR --splits-dir DIR --out DIR --splits 0,1,2
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

FRAMES = 36
ARMS = ("frame", "gru")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


# ---------- metrics (numpy only, unit-tested) ----------

def average_precision(labels, scores):
    """Area under the precision-recall curve, step-wise; ties are processed as one group."""
    import numpy as np
    labels, scores = np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    labels, scores = labels[order], scores[order]
    ends = np.r_[np.nonzero(np.diff(scores))[0], len(scores) - 1]  # last index of every tie group
    tp = np.cumsum(labels)[ends]
    precision, recall = tp / (ends + 1), tp / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def auroc(labels, scores):
    """Probability that a random positive scores above a random negative (ties count half)."""
    import numpy as np
    labels, scores = np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    neg_sorted = np.sort(neg)
    below = np.searchsorted(neg_sorted, pos, side="left")
    ties = np.searchsorted(neg_sorted, pos, side="right") - below
    return float((below.sum() + 0.5 * ties.sum()) / (len(pos) * len(neg)))


def confusion(labels, scores, threshold):
    import numpy as np
    labels, predicted = np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64) >= threshold
    tp = int((predicted & (labels == 1)).sum())
    fp = int((predicted & (labels == 0)).sum())
    fn = int((~predicted & (labels == 1)).sum())
    tn = int((~predicted & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1, threshold=float(threshold))


def best_f1_threshold(labels, scores):
    """Threshold (a score value) with the highest F1; the lowest such threshold on ties."""
    import numpy as np
    candidates = np.unique(np.asarray(scores, dtype=np.float64))
    best = max(candidates, key=lambda t: (confusion(labels, scores, t)["f1"], -t))
    return float(best)


# ---------- data ----------

def read_split(splits_dir, part, index, excluded=()):
    """index 0..4 are the authors' by-camera splits; RISE names them S0, S1, S2, S4, S5."""
    rows = json.loads((Path(splits_dir) / f"metadata_{part}_split_{index}_by_camera.json").read_text())
    excluded = set(excluded)
    return [dict(id=r["id"], file_name=r["file_name"], label=int(r["label"]),
                 view=f"{r['camera_id']}-{r['view_id']}") for r in rows
            if r.get("label") in (0, 1) and r["file_name"] not in excluded]


def frame_count(path):
    import cv2
    capture = cv2.VideoCapture(str(path))
    count = 0
    while capture.grab():
        count += 1
    capture.release()
    return count


def verify_videos(videos, names, processes=4):
    """Decode-count every clip once. Returns {file_name: frames} for clips that are not exactly 36 frames
    (0 = missing or unreadable). They are excluded from every part, and the list is saved."""
    import multiprocessing
    paths = [str(Path(videos) / (n + ".mp4")) for n in names]
    with multiprocessing.Pool(processes) as pool:
        counts = pool.map(frame_count, paths, chunksize=64)
    return {n: c for n, c in zip(names, counts) if c != FRAMES}


def check_no_view_overlap(train, validation, test):
    views = [{r["view"] for r in part} for part in (train, validation, test)]
    if views[0] & views[1] or views[0] & views[2] or views[1] & views[2]:
        raise RuntimeError("A camera view appears in more than one of train/validation/test")
    return [sorted(v) for v in views]


def load_clip(path, size):
    """All 36 frames as uint8 RGB [T, H, W, 3]. A clip with a different frame count is an error."""
    import cv2
    import numpy as np
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[0] != size or frame.shape[1] != size:
            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if len(frames) != FRAMES:
        raise RuntimeError(f"{path}: {len(frames)} frames, expected {FRAMES}")
    return np.stack(frames)


def make_dataset(rows, videos, size, crop, train):
    import numpy as np
    import torch

    class Clips(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            row = rows[i]
            clip = load_clip(Path(videos) / (row["file_name"] + ".mp4"), size)
            if train:
                # One crop and one flip for the whole clip: augmentation must not create fake motion.
                # `random` is seeded per DataLoader worker by PyTorch (and in worker() for workers=0).
                y, x = random.randrange(size - crop + 1), random.randrange(size - crop + 1)
                clip = clip[:, y:y + crop, x:x + crop]
                if random.random() < 0.5:
                    clip = clip[:, :, ::-1]
            return torch.from_numpy(np.ascontiguousarray(clip)), row["label"], i

    return Clips()


# ---------- model ----------

def build_backbone(name):
    """Returns (module, channels). Stride 16: a 180 px frame gives a 12x12 feature map."""
    import torch.nn as nn
    if name == "mobilenet_v3_small":
        import torchvision
        net = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        return net.features[:9], 48
    if name == "tiny":  # no download, for the local smoke test only
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(4, o), nn.ReLU(inplace=True))
        return nn.Sequential(block(3, 8), block(8, 16), block(16, 24), block(24, 32)), 32
    raise ValueError(name)


def build_model(backbone_name, hidden):
    import torch
    import torch.nn as nn

    class ConvGRUCell(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.gates = nn.Conv2d(2 * channels, 2 * channels, 3, padding=1)
            self.candidate = nn.Conv2d(2 * channels, channels, 3, padding=1)

        def forward(self, x, h):
            update, reset = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
            candidate = torch.tanh(self.candidate(torch.cat([x, reset * h], 1)))
            return (1 - update) * h + update * candidate

    class SmokeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, channels = build_backbone(backbone_name)
            self.reduce = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GroupNorm(8, hidden), nn.ReLU(inplace=True))
            self.cell = ConvGRUCell(hidden)
            self.head = nn.Linear(hidden, 1)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

        def train(self, mode=True):
            super().train(mode)
            for module in self.backbone.modules():  # frames of one clip are correlated: keep ImageNet statistics
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
            return self

        def features(self, frames):
            """uint8 [N, H, W, 3] -> [N, hidden, h, w]"""
            x = (frames.permute(0, 3, 1, 2).float() - self.mean) / self.std
            return self.reduce(self.backbone(x))

        def step(self, feature, state):
            state = self.cell(feature, state)
            return self.head(state.mean((2, 3))).squeeze(1), state

        def forward(self, clips, carry_state):
            """clips uint8 [B, T, H, W, 3] -> per-frame logits [B, T]. carry_state=False is the frame arm."""
            b, t = clips.shape[:2]
            features = self.features(clips.flatten(0, 1))
            features = features.view(b, t, *features.shape[1:])
            state, logits = features[:, 0], []  # both arms start from the first frame's own features
            for i in range(t):
                logit, state = self.step(features[:, i], state if carry_state else features[:, i])
                logits.append(logit)
            return torch.stack(logits, 1)

    return SmokeNet()


# ---------- one arm ----------

def score(model, loader, device, carry_state, shuffle_seed=None):
    """Clip score = mean of per-frame logits. shuffle_seed permutes the frame order (one permutation per batch)."""
    import numpy as np
    import torch
    scores, labels, order = [], [], []
    generator = torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None
    model.eval()
    with torch.no_grad():
        for clips, label, index in loader:
            if generator is not None:
                clips = clips[:, torch.randperm(clips.shape[1], generator=generator)]
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(clips.to(device, non_blocking=True), carry_state)
            scores.append(logits.float().mean(1).cpu().numpy())
            labels.append(label.numpy())
            order.append(index.numpy())
    return np.concatenate(labels), np.concatenate(scores), np.concatenate(order)


def worker(config_path):
    import numpy as np
    import torch
    cfg = json.loads(Path(config_path).read_text())
    run = Path(cfg["run"])
    carry = cfg["arm"] == "gru"
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = {p: read_split(cfg["splits_dir"], p, cfg["split"], cfg.get("excluded", ())) for p in ("train", "validation", "test")}
    if cfg.get("limit"):
        parts = {p: rows[:cfg["limit"]] for p, rows in parts.items()}
    views = check_no_view_overlap(parts["train"], parts["validation"], parts["test"]) if not cfg.get("limit") else None

    # Python 3.14 starts workers with forkserver on Linux, which cannot pickle the dataset class
    # defined inside make_dataset; fork (the default up to 3.13) can.
    context = "fork" if cfg["workers"] > 0 and sys.platform.startswith("linux") else None

    def loader(part, train):
        dataset = make_dataset(parts[part], cfg["videos"], cfg["size"], cfg["crop"], train)
        return torch.utils.data.DataLoader(dataset, batch_size=cfg["batch"], shuffle=train, drop_last=train,
                                           num_workers=cfg["workers"], pin_memory=device.type == "cuda",
                                           multiprocessing_context=context,
                                           persistent_workers=train and cfg["workers"] > 0,
                                           generator=torch.Generator().manual_seed(cfg["seed"]))

    train_loader, val_loader, test_loader = loader("train", True), loader("validation", False), loader("test", False)
    model = build_model(cfg["backbone"], cfg["hidden"]).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    steps_total = cfg["epochs"] * len(train_loader)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg["lr"], total_steps=steps_total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history, best, started, steps, updates = [], dict(ap=-1.0), time.monotonic(), 0, [0]
    optimizer.register_step_post_hook(lambda *unused: updates.__setitem__(0, updates[0] + 1))
    for epoch in range(cfg["epochs"]):
        model.train()
        epoch_start, running, seen = time.monotonic(), 0.0, 0
        for clips, label, _ in train_loader:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(clips.to(device, non_blocking=True), carry)
            loss = loss_fn(logits.float().mean(1), label.float().to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            steps += 1
            running += loss.item() * len(label)
            seen += len(label)
        labels, scores, _ = score(model, val_loader, device, carry)
        ap = average_precision(labels, scores)
        entry = dict(epoch=epoch + 1, train_loss=running / max(seen, 1), val_ap=ap, val_auroc=auroc(labels, scores),
                     seconds=time.monotonic() - epoch_start)
        history.append(entry)
        print(json.dumps(dict(arm=cfg["arm"], split=cfg["split"], **entry)), flush=True)
        # The same selection rule for both arms. "val_ap": best validation average precision (the first epoch wins a
        # tie). "last": the final epoch, for data where validation AP reaches 1.0 at once and cannot rank epochs.
        if cfg.get("select", "val_ap") == "last" or ap > best["ap"]:
            best = dict(ap=ap, epoch=epoch + 1)
            torch.save(model.state_dict(), run / "best.pt")
        write_json(run / "history.json", history)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    val_labels, val_scores, _ = score(model, val_loader, device, carry)
    threshold = best_f1_threshold(val_labels, val_scores)  # fixed on validation, then applied to test
    test_labels, test_scores, order = score(model, test_loader, device, carry)

    def report(labels, scores):
        return dict(confusion(labels, scores, threshold), average_precision=average_precision(labels, scores),
                    auroc=auroc(labels, scores), clips=int(len(labels)), positives=int(labels.sum()))

    result = dict(status="complete", arm=cfg["arm"], split=cfg["split"], seed=cfg["seed"], parameters=parameters,
                  batches=steps, optimizer_steps=updates[0], expected_steps=steps_total, best_epoch=best["epoch"], best_val_ap=best["ap"],
                  threshold_from_validation=threshold, validation=report(val_labels, val_scores),
                  test=report(test_labels, test_scores), views=views, seconds=time.monotonic() - started,
                  device=str(device), config=cfg)
    shuffled = {}
    for shuffle_seed in (1, 2, 3):
        labels, scores, shuffled_order = score(model, test_loader, device, carry, shuffle_seed)
        assert (shuffled_order == order).all()
        shuffled[shuffle_seed] = scores
        result.setdefault("test_shuffled_frame_order", []).append(dict(shuffle_seed=shuffle_seed, **report(labels, scores)))
    rows = parts["test"]
    with (run / "test_scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "view", "label", "score", "score_shuffled_1", "score_shuffled_2", "score_shuffled_3"])
        for position, i in enumerate(order):
            writer.writerow([rows[i]["id"], rows[i]["view"], rows[i]["label"], f"{test_scores[position]:.5f}"]
                            + [f"{shuffled[s][position]:.5f}" for s in (1, 2, 3)])
    try:
        result["onnx_step"] = export_step(model, cfg, run)
    except Exception as exc:  # the comparison does not depend on the export
        result["onnx_step"] = dict(error=f"{type(exc).__name__}: {exc}")
    write_json(run / "result.json", result)


def export_step(model, cfg, run):
    """Streaming form for an edge device: (frame, state) -> (logit, new state). Checked against PyTorch."""
    import numpy as np
    import torch

    class Step(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, frame, state, first):
            # first = 1 on the first frame of a stream (state is ignored), 0 afterwards
            feature = self.net.features(frame)
            return self.net.step(feature, first * feature + (1 - first) * state)

    net = model.cpu().eval()
    size = cfg["size"]
    frame = torch.randint(0, 256, (1, size, size, 3), dtype=torch.uint8)
    with torch.no_grad():
        state = torch.randn_like(net.features(frame))
        first = torch.zeros(1)
        expected_logit, expected_state = Step(net)(frame, state, first)
    path = run / "step.onnx"
    torch.onnx.export(Step(net), (frame, state, first), str(path), input_names=["frame", "state", "first"],
                      output_names=["logit", "new_state"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    feed = dict(frame=frame.numpy(), state=state.numpy(), first=first.numpy())
    logit, new_state = session.run(None, feed)
    for _ in range(20):
        session.run(None, feed)
    timings = []
    for _ in range(100):
        start = time.perf_counter()
        session.run(None, feed)
        timings.append((time.perf_counter() - start) * 1000)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                state_shape=list(state.shape), max_abs_logit_difference=float(np.abs(logit - expected_logit.numpy()).max()),
                max_abs_state_difference=float(np.abs(new_state - expected_state.numpy()).max()),
                cpu_ms_per_frame_p50=float(np.percentile(timings, 50)), cpu_ms_per_frame_p95=float(np.percentile(timings, 95)),
                threads=2, note="timed on the training machine's CPU, not on the target device")


# ---------- orchestration ----------

def run_split(args, split, repeat, gpu_count, deadline):
    out = Path(args.out) / f"split{split}_r{repeat}"
    processes, logs = [], []
    try:
        for position, arm in enumerate(ARMS):
            run = out / arm
            run.mkdir(parents=True)
            cfg = dict(run=str(run), arm=arm, split=split, repeat=repeat, seed=args.seed + 10 * repeat + split,
                       videos=str(args.videos),
                       splits_dir=str(args.splits_dir), size=args.size, crop=args.crop, batch=args.batch,
                       epochs=args.epochs, lr=args.lr, hidden=args.hidden, backbone=args.backbone,
                       workers=args.workers, limit=args.limit, excluded=args.excluded, select=args.select)
            write_json(run / "config.json", cfg)
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            if gpu_count:
                env["CUDA_VISIBLE_DEVICES"] = str(position % gpu_count)
            log = (run / "train.log").open("w", encoding="utf-8")
            logs.append(log)
            processes.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker",
                                               str(run / "config.json")], stdout=log, stderr=subprocess.STDOUT, env=env))
            if gpu_count < 2:  # one device: run the arms one after another, still inside the budget
                try:
                    processes[-1].wait(timeout=max(1.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    raise TimeoutError(f"split {split}: time budget exhausted, pair incomplete") from None
        last = 0.0
        while any(p.poll() is None for p in processes):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"split {split}: time budget exhausted, pair incomplete")
            if time.monotonic() - last >= 60:
                tails = []
                for arm in ARMS:
                    history = out / arm / "history.json"
                    tails.append(f"{arm}: epoch {len(json.loads(history.read_text())) if history.exists() else 0}/{args.epochs}")
                print(f"split {split}: " + ", ".join(tails), flush=True)
                last = time.monotonic()
            time.sleep(5)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError(f"split {split}: a worker failed, see {out}/*/train.log")
        return [json.loads((out / arm / "result.json").read_text()) for arm in ARMS]
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for log in logs:
            log.close()


def paired_row(results):
    """One line per split: the same quantity for both arms and the shuffled-order gru."""
    frame, gru = results
    comparable = (all(r["optimizer_steps"] == r["batches"] == r["expected_steps"] for r in results)
                  and frame["expected_steps"] == gru["expected_steps"]
                  and frame["parameters"] == gru["parameters"] and frame["test"]["clips"] == gru["test"]["clips"])
    shuffled = gru["test_shuffled_frame_order"]
    mean = lambda key: sum(s[key] for s in shuffled) / len(shuffled)
    keys = ("f1", "precision", "recall", "fp", "fn", "average_precision", "auroc")
    return dict(split=frame["split"], repeat=frame["config"]["repeat"], seed=frame["seed"],
                comparable=comparable, parameters=frame["parameters"],
                test_clips=frame["test"]["clips"], test_positives=frame["test"]["positives"],
                frame={k: frame["test"][k] for k in keys}, gru={k: gru["test"][k] for k in keys},
                gru_shuffled_mean={k: mean(k) for k in keys},
                frame_shuffled_mean={k: sum(s[k] for s in frame["test_shuffled_frame_order"]) / 3 for k in keys})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--videos", type=Path, help="folder with the 180x180 RISE mp4 files")
    p.add_argument("--splits-dir", type=Path, help="folder with metadata_*_split_N_by_camera.json")
    p.add_argument("--out", type=Path)
    p.add_argument("--splits", default="0,1,2", help="authors' by-camera split indices, run in this order")
    p.add_argument("--time", type=float, default=3.0, help="hours for everything; a pair starts only if it should fit")
    p.add_argument("--repeats", type=int, default=1, help="passes over the splits, each with different seeds")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--size", type=int, default=180)
    p.add_argument("--crop", type=int, default=160)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--backbone", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "tiny"])
    p.add_argument("--select", default="val_ap", choices=["val_ap", "last"],
                   help="checkpoint kept for the test: best validation AP, or the last epoch")
    p.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N clips of each part")
    args = p.parse_args()
    if args.worker:
        worker(args.worker)
        return
    import torch
    gpu_count = min(torch.cuda.device_count(), 2)
    args.out.mkdir(parents=True, exist_ok=False)
    if gpu_count:
        build_backbone(args.backbone)  # download the ImageNet weights once, before two workers race for them
    deadline, rows, started = time.monotonic() + args.time * 3600, [], time.monotonic()
    split_indices = [int(s) for s in args.splits.split(",")]
    names = sorted({r["file_name"] for i in split_indices for part in ("train", "validation", "test")
                    for r in read_split(args.splits_dir, part, i)})
    if args.limit:
        names = sorted({r["file_name"] for i in split_indices for part in ("train", "validation", "test")
                        for r in read_split(args.splits_dir, part, i)[:args.limit]})
    bad = verify_videos(args.videos, names)
    write_json(args.out / "excluded_clips.json", bad)
    print(json.dumps(dict(clips_checked=len(names), excluded=len(bad))), flush=True)
    if len(bad) > 0.01 * len(names):
        raise RuntimeError(f"{len(bad)} of {len(names)} clips are missing or not {FRAMES} frames; refusing to train")
    args.excluded = sorted(bad)
    summary = dict(status="running", gpu_count=gpu_count, torch=torch.__version__, clips_checked=len(names),
                   clips_excluded=len(bad), arguments={k: str(v) for k, v in vars(args).items() if k != "excluded"})
    try:
        for repeat in range(args.repeats):
            for split in split_indices:
                split_start = time.monotonic()
                if rows and time.monotonic() + 1.2 * summary["last_split_seconds"] > deadline:
                    summary.setdefault("skipped_pairs", []).append(dict(split=split, repeat=repeat))
                    print(f"split {split} repeat {repeat}: skipped, would not fit the time budget", flush=True)
                    continue
                results = run_split(args, split, repeat, gpu_count, deadline)
                rows.append(paired_row(results))
                summary.update(last_split_seconds=time.monotonic() - split_start, pairs=rows)
                write_json(args.out / "summary.json", summary)
                print(json.dumps(rows[-1]), flush=True)
        if not rows or not all(r["comparable"] for r in rows):
            summary["status"] = "invalid"
        else:  # "partial" = every finished pair is valid, but the budget did not cover all planned pairs
            summary["status"] = "partial" if summary.get("skipped_pairs") else "complete"
    except Exception as exc:
        summary.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary["seconds"] = time.monotonic() - started
        write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
