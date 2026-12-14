#!/usr/bin/env python3
"""Paired D-Fire / Pyro-SDIS experiment. See README.md before running.

--time is a shared wall-clock budget in HOURS, including pilots and export,
starting after preparation. Incomplete pairs are NEVER marked comparable.
No package installation, login, or publication is performed by this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

DFIRE = "sayedgamal99/smoke-fire-detection-yolo"
PYRO = "pyronear/pyro-sdis"
PYRO_REV = "ebfc02d0cba7f7dfe0623d13bcf0f0aa8a38e3ee"
EXPECTED = {"fire": 1164, "smoke": 5867, "both": 4658, "negative": 9838}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
COUNT_TOLERANCE = 0.01  # share of the published image count that may be missing or unlabelled


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bad_geometry(row):
    """A well-formed row whose box cannot exist: zero size or outside the image."""
    return not all(0 <= v <= 1 for v in row[1:]) or row[3] <= 0 or row[4] <= 0


def parse_labels(text, allow_bad_geometry=False):
    """Reject malformed labels instead of silently turning them into backgrounds.

    D-Fire contains a few well-formed rows with a zero-size box. With allow_bad_geometry
    they are returned so the caller can count them and drop the whole image.
    """
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        if (len(values) != 5 or values[0] not in (0, 1)
                or not all(math.isfinite(v) for v in values)):
            raise ValueError(f"Invalid YOLO annotation: {line!r}")
        if bad_geometry(values) and not allow_bad_geometry:
            raise ValueError(f"Invalid YOLO annotation: {line!r}")
        rows.append(values)
    return rows


def dfire_inventory(root):
    records, counts, boxes = [], dict.fromkeys(EXPECTED, 0), [0, 0]
    public = 0
    stems, degenerate, unlabelled = set(), [], []
    for image in sorted(Path(root).rglob("*")):
        if image.suffix.lower() not in IMAGE_EXT or image.parent.name != "images":
            continue
        # This source preserves original AoF/WEB/PublicDataset names. Reject renamed mirrors.
        if not re.fullmatch(r"(?:AoF|WEB|PublicDataset)\d+", image.stem):
            raise ValueError(f"Unrecognised original D-Fire name: {image.name}")
        if image.stem in stems:
            raise ValueError(f"Duplicate D-Fire identifier: {image.stem}")
        stems.add(image.stem)
        split = image.parent.parent.name
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown source split: {image}")
        label = image.parent.parent / "labels" / (image.stem + ".txt")
        if not label.is_file():
            # Never a background: an image without a label file is unknown, so it is left out.
            unlabelled.append(image.name)
            continue
        rows = parse_labels(label.read_text(encoding="utf-8"), allow_bad_geometry=True)
        classes = {int(r[0]) for r in rows}
        kind = "both" if len(classes) == 2 else "smoke" if classes == {0} else "fire" if classes else "negative"
        counts[kind] += 1
        for row in rows:
            boxes[int(row[0])] += 1
        if image.name.startswith("PublicDataset"):
            public += 1
            continue
        if any(bad_geometry(r) for r in rows):
            degenerate.append(image.name)
            continue
        records.append(dict(path=str(image.resolve()), label=str(label.resolve()),
                            original_name=image.name, source="D-Fire", split=split, kind=kind))
    published = sum(EXPECTED.values())
    found = sum(counts.values()) + len(unlabelled)
    # A partial or renamed mirror is rejected. A drift of a few images is recorded, not fatal.
    slack = COUNT_TOLERANCE * published
    if public == 0 or abs(found - published) > slack or len(unlabelled) > slack:
        raise ValueError(f"Source failed provenance/count checks: {counts}, boxes={boxes}, "
                         f"excluded={public}, unlabelled={len(unlabelled)}")
    matches = counts == EXPECTED and boxes == [11865, 14692] and not unlabelled
    if not matches:
        print(f"WARNING: counts differ from the published D-Fire statistics: {counts}, boxes={boxes}, "
              f"unlabelled={len(unlabelled)}", flush=True)
    return records, dict(original_counts=counts, original_boxes=boxes, excluded_public=public,
                         matches_published_counts=matches,
                         excluded_bad_geometry=len(degenerate), bad_geometry_images=degenerate[:50],
                         excluded_unlabelled=len(unlabelled), unlabelled_images=unlabelled[:50],
                         retained_counts={k: sum(r['kind'] == k for r in records) for k in EXPECTED})


def pyro_negatives(output, count, seed, revision, approved_csv=None, seen=None):
    from datasets import Image, load_dataset
    from PIL import Image as PILImage
    approved = None
    if approved_csv:
        with open(approved_csv, newline="", encoding="utf-8") as f:
            approved = {r["image_name"] for r in csv.DictReader(f) if r.get("approved") == "1"}
    # Streaming with undecoded images avoids decoding every positive image.
    ds = load_dataset(PYRO, revision=revision, split="train", streaming=True)
    ds = ds.cast_column("image", Image(decode=False))
    rng, selected, candidates = random.Random(seed), [], 0
    seen = set() if seen is None else seen
    reservoir = count + max(20, count // 20)  # spare rows replace exact duplicates
    for row in ds:
        annotation = row["annotations"]
        if not isinstance(annotation, str):
            raise ValueError("Unexpected Pyro annotation schema; refusing silent conversion")
        if parse_labels(annotation, allow_bad_geometry=True):
            continue
        if approved is not None and row["image_name"] not in approved:
            continue
        candidates += 1
        if len(selected) < reservoir:
            selected.append(row)
        else:
            j = rng.randrange(candidates)
            if j < reservoir:
                selected[j] = row
    selected.sort(key=lambda x: x["image_name"])
    rng.shuffle(selected)  # the reservoir is a uniform sample; its order must not favour any name
    unique = []
    for row in selected:
        raw = row["image"]
        blob = raw["bytes"] if raw.get("bytes") is not None else Path(raw["path"]).read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append((row, blob, digest))
        if len(unique) == count:
            break
    if len(unique) != count:
        raise ValueError(f"Need {count} Pyro negatives, found {candidates} candidates, {len(unique)} unique")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for row, blob, digest in sorted(unique, key=lambda x: x[0]["image_name"]):
        name = hashlib.sha256(row["image_name"].encode()).hexdigest()[:20]
        with PILImage.open(io.BytesIO(blob)) as im:
            suffix = {"JPEG": ".jpg", "PNG": ".png"}.get(im.format)
            if suffix is None:
                raise ValueError(f"Unsupported Pyro image encoding: {im.format}")
            im.verify()
        path, label = output / f"{name}{suffix}", output / f"{name}.txt"
        path.write_bytes(blob)
        label.write_text("", encoding="utf-8")
        records.append(dict(path=str(path.resolve()), label=str(label.resolve()), source="Pyro-SDIS",
                            original_name=row["image_name"], split="train", kind="hard_negative",
                            sha256=digest,
                            scene_id=f"pyro:{row['partner']}:{row['camera']}:{str(row['date'])[:10]}",
                            manually_approved=approved is not None))
    return records, candidates


def pick(rows, count, rng, seen):
    """Random sample of `count` rows; a file whose bytes were already taken is skipped."""
    chosen = []
    ordered = sorted(rows, key=lambda r: r["original_name"])
    for row in rng.sample(ordered, len(ordered)):
        if len(chosen) == count:
            break
        digest = sha(row["path"])
        if digest in seen:
            continue
        seen.add(digest)
        chosen.append({**row, "sha256": digest})
    return chosen


def stage_split(rows, target):
    (target / "images").mkdir(parents=True)
    (target / "labels").mkdir()
    manifest = []
    for i, row in enumerate(rows):
        # Equal slot names keep dataset ordering aligned between the two treatments.
        name = f"slot_{i:06d}"
        image = target / "images" / (name + Path(row["path"]).suffix.lower())
        image.symlink_to(Path(row["path"]))
        (target / "labels" / (name + ".txt")).write_text(Path(row["label"]).read_text(), encoding="utf-8")
        manifest.append({**row, "slot": name, "sha256": row.get("sha256") or sha(row["path"]),
                         "staged": str(image)})
    return manifest


def prepare(args, out):
    import yaml
    if args.dfire_root:
        root = Path(args.dfire_root)
    else:
        import kagglehub
        root = Path(kagglehub.dataset_download(DFIRE))
    rows, audit = dfire_inventory(root)
    rng = random.Random(args.seed)
    seen = set()  # sha256 of every image already taken; validation goes first, so training avoids it
    # Validation is for checkpoint selection, NOT the external scene-held-out replay test.
    val_pool = [r for r in rows if r["split"] == "val"]
    if not val_pool:
        raise ValueError("A source validation split is required; never fall back to test")
    val = pick([r for r in val_pool if r["kind"] != "negative"], args.val_images // 2, rng, seen)
    val += pick([r for r in val_pool if r["kind"] == "negative"], args.val_images - len(val), rng, seen)
    if not any(r["kind"] in ("smoke", "both") for r in val):
        raise ValueError("Validation contains no smoke")
    positives = pick([r for r in rows if r["split"] == "train" and r["kind"] != "negative"], args.positives, rng, seen)
    negatives = pick([r for r in rows if r["split"] == "train" and r["kind"] == "negative"], args.negatives, rng, seen)
    if len(positives) != args.positives or len(negatives) != args.negatives:
        raise ValueError("Requested balanced subset exceeds the source train split")
    print(json.dumps({"dfire_audit": {k: v for k, v in audit.items() if not k.endswith("_images")}}), flush=True)
    hard_count = round(len(negatives) * args.hard_fraction)
    hard, candidates = pyro_negatives(out / "pyro", hard_count, args.seed, args.pyro_revision,
                                      args.pyro_approved_csv, seen)
    a_rows = positives + negatives
    b_rows = positives + negatives[:-hard_count] + hard
    manifests = {}
    for variant, train_rows in (("A", a_rows), ("B", b_rows)):
        base = out / "data" / variant
        train = stage_split(train_rows, base / "train")
        validation = stage_split(val, base / "val")
        train_hashes = {r["sha256"] for r in train}
        if train_hashes & {r["sha256"] for r in validation}:
            raise ValueError("Exact train/validation duplicate found. Fix source splits first.")
        if len(train_hashes) != len(train):
            raise ValueError("Exact duplicate in training subset; fix source before comparing")
        data_yaml = base / "data.yaml"
        data_yaml.write_text(yaml.safe_dump(dict(path=str(base), train="train/images", val="val/images",
                                                 names={0: "smoke", 1: "fire"})), encoding="utf-8")
        manifests[variant] = dict(train=train, val=validation)
    manifest = dict(sources={"D-Fire": dict(url=f"https://www.kaggle.com/datasets/{DFIRE}",
                    local_version_path=str(root), license="CC0 excluding PublicDataset*", **audit),
                    "Pyro-SDIS": dict(url=f"https://huggingface.co/datasets/{PYRO}", revision=args.pyro_revision,
                    license="Apache-2.0", eligible_train_negatives=candidates)},
                    variants=manifests, seed=args.seed,
                    counts=dict(positives=len(positives), negatives=len(negatives), hard_replacements=hard_count,
                                val=len(val), train=len(a_rows)),
                    limitations=["D-Fire source val is not proven scene-disjoint; replay test must use independent scenes.",
                                 "Pyro empty smoke labels do not establish absence of fire; inspect selected backgrounds.",
                                 "Source licenses are publisher statements, not independent rights clearance.",
                                 "A single seed is a pilot; source-domain differences confound hard-negative interpretation."])
    write_json(out / "data_manifest.json", manifest)
    with (out / "pyro_audit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "path", "scene_id", "approved"])
        writer.writeheader()
        for row in hard:
            writer.writerow(dict(image_name=row["original_name"], path=row["path"], scene_id=row["scene_id"],
                                 approved="1" if row["manually_approved"] else ""))
    print(json.dumps({"prepared": manifest["counts"], "output": str(out)}), flush=True)
    return manifest


def export_onnx(checkpoint, imgsz):
    """Export a fixed-shape FP32 ONNX and prove that ONNX Runtime can run it."""
    import numpy as np
    import onnxruntime as ort
    from ultralytics import YOLO
    exported = YOLO(str(checkpoint)).export(format="onnx", imgsz=imgsz, batch=1,
                 dynamic=False, simplify=False, opset=17, quantize=32, nms=False, device="cpu")
    session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    expected = [1, 3, imgsz, imgsz]
    if inp.shape != expected:
        raise ValueError(f"Export is not fixed shape: {inp.shape}")
    prediction = session.run(None, {inp.name: np.zeros(expected, dtype=np.float32)})[0]
    if prediction.shape[0:2] != (1, 6) or not np.isfinite(prediction).all():
        raise ValueError(f"Unexpected YOLO11 output: {prediction.shape}")
    return dict(path=str(exported), sha256=sha(exported),
                input_shape=inp.shape, output_shape=list(prediction.shape))


class EpochGate:
    """Ultralytics 8.4.236 fires on_fit_epoch_end once more after the final validation of best.pt,
    and advances trainer.epoch before doing so (seen in a real log: 40 epochs, callbacks 1..41).
    So the epoch index cannot tell the calls apart: count an end only if a training epoch was
    opened since the previous end."""

    def __init__(self):
        self.opened = False

    def start(self):
        self.opened = True

    def end(self):
        opened, self.opened = self.opened, False
        return opened


def worker(config_path):
    import torch
    from ultralytics import YOLO
    cfg = json.loads(Path(config_path).read_text())
    run = Path(cfg["run"])
    started, epoch_start, gate = time.monotonic(), [0.0], EpochGate()
    stats = dict(status="running", epochs_seconds=[], batches=0, optimizer_steps=0, skipped_amp_steps=0,
                 initial_checkpoint_sha256=sha(cfg["checkpoint"]), config=cfg)
    write_json(run / "stats.json", stats)
    model = YOLO(cfg["checkpoint"])

    def setup(trainer):
        # Count actual optimizer updates; GradScaler may skip a non-finite batch.
        trainer.optimizer.register_step_post_hook(lambda *unused: stats.__setitem__("optimizer_steps", stats["optimizer_steps"] + 1))

    def begin(trainer):
        gate.start()
        if trainer.device.type == "cuda":
            torch.cuda.synchronize()
        epoch_start[0] = time.monotonic()

    def batch_end(trainer):
        stats["batches"] += 1

    def epoch_end(trainer):
        if not gate.end():
            return
        if trainer.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.monotonic() - epoch_start[0]
        stats["epochs_seconds"].append(seconds)
        stats["elapsed_seconds"] = time.monotonic() - started
        write_json(run / "stats.json", stats)
        print(json.dumps({"variant": cfg["variant"], "phase": cfg["phase"], "epoch": trainer.epoch + 1,
                          "epoch_seconds_including_validation": seconds, "optimizer_steps": stats["optimizer_steps"]}), flush=True)

    model.add_callback("on_train_start", setup)
    model.add_callback("on_train_epoch_start", begin)
    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_fit_epoch_end", epoch_end)
    model.train(data=cfg["data"], device=cfg.get("device", 0), imgsz=cfg["imgsz"], epochs=cfg["epochs"],
                batch=cfg["batch"], nbs=cfg["batch"], workers=2, seed=cfg["seed"], deterministic=True,
                optimizer="SGD", lr0=0.01, lrf=0.1, momentum=0.937, weight_decay=0.0005,
                warmup_epochs=0, patience=0, time=None, amp=False, cache=False,
                hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=0.1, scale=0.25,
                shear=0, perspective=0, flipud=0, fliplr=0.5, mosaic=0, mixup=0,
                close_mosaic=0, cos_lr=False, multi_scale=0.0, fraction=1.0,
                project=str(run.parent), name=run.name, exist_ok=True,
                plots=False, save=True, val=True, verbose=False)
    stats["status"] = "trained"
    stats["elapsed_seconds"] = time.monotonic() - started
    stats["completed_epochs"] = len(stats["epochs_seconds"])
    weights = run / "weights"
    if cfg["phase"] == "main":
        # Both best and last: best uses common validation selection; last has equal update count.
        stats["exports"] = {c.stem: export_onnx(c, cfg["imgsz"]) for c in (weights / "best.pt", weights / "last.pt")}
        stats["status"] = "complete"
        stats["elapsed_seconds"] = time.monotonic() - started
    else:
        # Pilot timing above stays export-free: it is what the epoch plan is computed from.
        stats["export_check"] = export_onnx(weights / "last.pt", cfg["imgsz"])
    write_json(run / "stats.json", stats)


def device_groups(gpu_count):
    if gpu_count < 1:
        raise RuntimeError("No CUDA GPU available")
    return [[(0, "A"), (1, "B")]] if gpu_count >= 2 else [[(0, "A")], [(0, "B")]]


def run_pair(out, args, phase, epochs, checkpoint, deadline):
    processes, logs = [], []
    try:
        for group in device_groups(getattr(args, "gpu_count", 2)):
            if time.monotonic() >= deadline:
                raise TimeoutError("Shared --time exhausted before starting next worker group")
            for device, variant in group:
                run = out / phase / variant
                run.mkdir(parents=True)
                cfg = dict(run=str(run), data=str(out / "data" / variant / "data.yaml"),
                           checkpoint=str(checkpoint), variant=variant, phase=phase, epochs=epochs,
                           imgsz=args.imgsz, batch=args.batch, seed=args.seed)
                config = run / "config.json"
                write_json(config, cfg)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS="2",
                           OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", WANDB_MODE="disabled",
                           YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(run / "settings"),
                           PYTHONHASHSEED=str(args.seed), CUBLAS_WORKSPACE_CONFIG=":4096:8")
                log = (run / "train.log").open("w", encoding="utf-8")
                logs.append(log)
                processes.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                                   "--worker", str(config)], stdout=log, stderr=subprocess.STDOUT, env=env))
            last_report = 0.0
            while any(p.poll() is None for p in processes):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Shared --time exhausted; pair is incomplete, do not claim an ablation result")
                if any(p.poll() not in (None, 0) for p in processes):
                    raise RuntimeError(f"{phase} worker failed; inspect {out / phase}/*/train.log")
                if time.monotonic() - last_report >= 30:
                    print(f"{phase}: worker exit codes={[p.poll() for p in processes]}; logs: {out / phase}", flush=True)
                    last_report = time.monotonic()
                time.sleep(2)
            if any(p.returncode != 0 for p in processes):
                raise RuntimeError(f"{phase} failed; inspect train.log")
        return [json.loads((out / phase / v / "stats.json").read_text()) for v in ("A", "B")]
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()


def paired_epochs(pilot_seconds, remaining_seconds, cap, gpu_count=2):
    # Reserve 10 minutes for final validation/export and a 35% timing margin.
    cost = max(pilot_seconds) if gpu_count >= 2 else sum(pilot_seconds)
    return min(cap, math.floor((remaining_seconds - 600) / (cost * 1.35)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--out", default="/kaggle/working/ablation")
    p.add_argument("--dfire-root", help="Attached original-name Kaggle dataset; otherwise kagglehub downloads it")
    p.add_argument("--time", type=float, default=3, help="Shared HOURS for both pilots, both final runs and exports")
    p.add_argument("--epochs", type=int, default=20, help="Upper bound; reduced equally after pilot")
    p.add_argument("--imgsz", type=int, choices=[416, 512], default=416)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--positives", type=int, default=3000)
    p.add_argument("--negatives", type=int, default=1500)
    p.add_argument("--hard-fraction", type=float, default=0.5)
    p.add_argument("--val-images", type=int, default=600)
    p.add_argument("--pyro-revision", default=PYRO_REV)
    p.add_argument("--pyro-approved-csv", help="Optional reviewed image_name,approved CSV; 1 means no visible fire/smoke")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--prepared", action="store_true", help="Use data previously prepared in --out; no resampling")
    args = p.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if (args.time <= 0 or args.epochs < 1 or args.batch < 1 or args.positives < 1
            or args.negatives < 1 or args.val_images < 2 or not 0 < args.hard_fraction <= 1
            or round(args.negatives * args.hard_fraction) < 1):
        p.error("Invalid budget or dataset sizes")
    out = Path(args.out).resolve()
    if not args.prepare_only:
        import torch
        args.gpu_count = min(torch.cuda.device_count(), 2)
        if args.gpu_count == 0:
            raise RuntimeError("No CUDA GPU available. Enable GPU in Kaggle before starting.")
        print(f"GPU mode: {args.gpu_count}; {'parallel' if args.gpu_count == 2 else 'sequential A then B'}", flush=True)
    if args.prepared:
        manifest = json.loads((out / "data_manifest.json").read_text())
        if (out / "pilot").exists() or (out / "main").exists():
            p.error("Training output already exists; choose a fresh --out instead of overwriting")
    else:
        out.mkdir(parents=True, exist_ok=False)
        manifest = prepare(args, out)
    if args.prepare_only:
        return
    import torch
    from ultralytics import YOLO
    # Download once before spawning, preventing competing checkpoint downloads.
    model = YOLO("yolo11n.pt")
    checkpoint = out / "initial_yolo11n.pt"
    shutil.copy2(model.ckpt_path, checkpoint)
    del model
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "ultralytics", "datasets", "huggingface-hub", "onnx", "onnxruntime", "numpy")}
    summary = dict(status="running", comparable=False, versions=versions,
                   gpu=[torch.cuda.get_device_name(i) for i in range(args.gpu_count)],
                   execution_mode="parallel" if args.gpu_count == 2 else "sequential",
                   checkpoint_sha256=sha(checkpoint), budget_hours=args.time,
                   seed=args.seed, data_manifest_sha256=sha(out / "data_manifest.json"))
    write_json(out / "summary.json", summary)
    deadline = time.monotonic() + args.time * 3600
    try:
        pilot = run_pair(out, args, "pilot", 1, checkpoint, deadline)
        # Each pilot is discarded. Both main runs restart from exactly the same COCO checkpoint.
        pilot_seconds = [s["elapsed_seconds"] for s in pilot]
        epochs = paired_epochs(pilot_seconds, deadline - time.monotonic(), args.epochs, args.gpu_count)
        summary.update(pilot_seconds=pilot_seconds, epochs=epochs)
        write_json(out / "timing.json", dict(pilot=pilot, selected_epochs=epochs))
        print(json.dumps({"pilot_seconds": pilot_seconds, "selected_epochs": epochs}), flush=True)
        if epochs < 2:
            raise RuntimeError("Budget cannot fit two comparable epochs plus export; keep FP32 baseline")
        runs = run_pair(out, args, "main", epochs, checkpoint, deadline)
        expected_steps = epochs * math.ceil(manifest["counts"]["train"] / args.batch)
        comparable = all(s["status"] == "complete" and s["completed_epochs"] == epochs
                         and s["optimizer_steps"] == expected_steps and s["batches"] == expected_steps for s in runs)
        summary.update(status="complete" if comparable else "invalid_pair", comparable=comparable,
                       expected_steps=expected_steps, runs=runs)
        if not comparable:
            raise RuntimeError("Epoch/update counts differ from the paired design; do not report an ablation effect")
    except Exception as exc:
        summary.update(status="incomplete", comparable=False, error=str(exc))
        raise
    finally:
        write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
