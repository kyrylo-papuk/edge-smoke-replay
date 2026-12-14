#!/usr/bin/env python3
"""Independent check that A and B of every seed were trained under matched conditions.

  python eval/check_ablation_pairs.py <kaggle_output_dir> [--seeds 42 43 44] [--out FILE]

Reads the raw records under <dir>/ablation_s<seed>/, not the training script's own verdict:
main/{A,B}/{stats.json,results.csv,args.yaml,weights/last.onnx} and data_manifest.json.
A pair passes only if, for both arms:
  - status is complete and results.csv holds exactly epochs 1..N in order;
  - batches == optimizer_steps == N * ceil(train_images / batch), as positive integers;
  - the initial checkpoint SHA-256 is present and the same in A and B;
  - args.yaml differs between A and B only in data, name and save_dir;
  - last.onnx on disk has the SHA-256 recorded at export time.
A matched budget does not mean identical weight updates: the negatives differ on purpose.
Exit code 1 if any pair fails or a requested seed is missing. Standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ARM_SPECIFIC_ARGS = ("data:", "name:", "save_dir:")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def check_arm(folder, train_images):
    """Returns (facts, problems) for one arm."""
    problems = []
    stats = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
    config = stats.get("config") or {}
    epochs, batch = config.get("epochs"), config.get("batch")
    with (folder / "results.csv").open(newline="", encoding="utf-8") as handle:
        csv_epochs = [row.get("epoch", "").strip() for row in csv.DictReader(handle)]
    facts = {"status": stats.get("status"), "epochs": epochs, "batch": batch, "seed": config.get("seed"),
             "batches": stats.get("batches"), "optimizer_steps": stats.get("optimizer_steps"),
             "results_rows": len(csv_epochs), "initial_checkpoint_sha256": stats.get("initial_checkpoint_sha256")}
    if stats.get("status") != "complete":
        problems.append(f"status is {stats.get('status')!r}")
    if not (positive_int(epochs) and positive_int(batch)):
        problems.append("epochs or batch missing in stats.json config")
    else:
        if csv_epochs != [str(i) for i in range(1, epochs + 1)]:
            problems.append(f"results.csv does not hold epochs 1..{epochs} in order")
        expected = epochs * math.ceil(train_images / batch)
        facts["expected_steps"] = expected
        for key in ("batches", "optimizer_steps"):
            if not positive_int(stats.get(key)) or stats[key] != expected:
                problems.append(f"{key} is {stats.get(key)!r}, expected {expected}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(stats.get("initial_checkpoint_sha256"))):
        problems.append("initial checkpoint SHA-256 missing")
    recorded = ((stats.get("exports") or {}).get("last") or {}).get("sha256")
    onnx = folder / "weights" / "last.onnx"
    facts["last_onnx_sha256"] = sha256(onnx) if onnx.is_file() else None
    if not recorded or facts["last_onnx_sha256"] != recorded:
        problems.append("last.onnx is missing or does not match the SHA-256 recorded at export")
    return facts, problems


def shared_args(folder):
    lines = (folder / "args.yaml").read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not line.startswith(ARM_SPECIFIC_ARGS)]


def check_seed(seed_dir):
    manifest = json.loads((seed_dir / "data_manifest.json").read_text(encoding="utf-8"))
    train_images = (manifest.get("counts") or {}).get("train")
    if not positive_int(train_images):
        raise ValueError("data_manifest.json has no positive counts.train")
    item, problems = {"train_images": train_images}, []
    for arm in ("A", "B"):
        item[arm], arm_problems = check_arm(seed_dir / "main" / arm, train_images)
        problems += [f"{arm}: {text}" for text in arm_problems]
    for key in ("epochs", "batch", "seed", "initial_checkpoint_sha256"):
        if item["A"][key] != item["B"][key]:
            problems.append(f"{key} differs between A and B")
    if shared_args(seed_dir / "main" / "A") != shared_args(seed_dir / "main" / "B"):
        problems.append("args.yaml differs beyond data, name and save_dir")
    item["problems"], item["matched_training"] = problems, not problems
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", nargs="+", help="seeds that must be present")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = {}
    for seed_dir in sorted(args.folder.glob("ablation_s*")):
        seed = seed_dir.name.rsplit("_s", 1)[1]
        try:
            report[seed] = check_seed(seed_dir)
        except (OSError, ValueError, KeyError) as error:
            report[seed] = {"matched_training": False, "problems": [f"{type(error).__name__}: {error}"]}
    for seed in args.seeds or []:
        report.setdefault(seed, {"matched_training": False, "problems": ["seed folder missing"]})
    if not report:
        raise SystemExit(f"no ablation_s* folders in {args.folder}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for seed, item in sorted(report.items()):
        if item["matched_training"]:
            a = item["A"]
            print(f"seed {seed}: matched | {a['epochs']} epochs, {a['optimizer_steps']} optimizer steps in each arm, "
                  f"same initial checkpoint, same args, exported ONNX verified")
        else:
            print(f"seed {seed}: NOT MATCHED | " + "; ".join(item["problems"]))
    sys.exit(0 if all(item["matched_training"] for item in report.values()) else 1)


if __name__ == "__main__":
    main()
