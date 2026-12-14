#!/usr/bin/env python3
"""Static INT8 quantisation (QDQ) of a detector ONNX with ONNX Runtime.

Calibration frames come only from the calibration split of the evaluation (never from test clips),
sampled once per second and pre-processed exactly as cpp/src/preprocess.cpp does.

  python scripts/quantize_int8.py --model models/survany_yolox_tiny_416.onnx --kind yolox \
      --split results/baseline_survany/split_manifest.csv --manifest data/clips_manifest.csv \
      --clips-root data/clips --out models/survany_yolox_tiny_416.int8.onnx

Needs: onnx, onnxruntime, opencv-python, numpy.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

# The same two input conventions as cpp/src/detector.cpp.
KINDS = {"yolox": dict(bgr=True, scale=1.0, center=False), "yolo": dict(bgr=False, scale=1 / 255, center=True)}


def preprocess(frame, size, kind):
    """Letterbox with pad value 114; mirrors esr::preprocess (INTER_LINEAR, rounded size, NCHW float)."""
    spec = KINDS[kind]
    ratio = min(size / frame.shape[1], size / frame.shape[0])
    new_w = int(np.clip(round(frame.shape[1] * ratio), 1, size))
    new_h = int(np.clip(round(frame.shape[0] * ratio), 1, size))
    pad_x, pad_y = ((size - new_w) // 2, (size - new_h) // 2) if spec["center"] else (0, 0)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if not spec["bgr"]:
        canvas = canvas[:, :, ::-1]
    return (canvas.transpose(2, 0, 1).astype(np.float32) * spec["scale"])[None]


def calibration_frames(manifest, split, clips_root, size, kind, limit):
    """One frame per second from every calibration clip, then an even subsample down to `limit`."""
    with open(split, encoding="utf-8", newline="") as f:
        chosen = {r["clip_id"] for r in csv.DictReader(f) if r["split"] == "calibration"}
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["clip_id"] in chosen]
    if len(rows) != len(chosen) or not rows:
        raise SystemExit("calibration clips of the split file are not all in the manifest")
    frames, used = [], {}
    for row in sorted(rows, key=lambda r: r["clip_id"]):
        capture = cv2.VideoCapture(str(Path(clips_root) / row["local_path"]))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        step, index, count = max(1, round(fps)), 0, 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                frames.append(preprocess(frame, size, kind))
                count += 1
            index += 1
        capture.release()
        used[row["clip_id"]] = count
    if len(frames) > limit:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, limit).round().astype(int)]
    return frames, used


class Reader(CalibrationDataReader):
    def __init__(self, name, frames):
        self.name, self.frames = name, iter(frames)

    def get_next(self):
        frame = next(self.frames, None)
        return None if frame is None else {self.name: frame}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--kind", required=True, choices=sorted(KINDS))
    p.add_argument("--split", required=True, type=Path, help="split_manifest.csv written by eval/evaluate.py")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--clips-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"])
    p.add_argument("--exclude-from", default="", help="comma-separated tensor names: every node from them to the output stays float")
    args = p.parse_args()

    model = onnx.load(str(args.model))
    graph_input = model.graph.input[0]
    size = graph_input.type.tensor_type.shape.dim[2].dim_value
    frames, used = calibration_frames(args.manifest, args.split, args.clips_root, size, args.kind, args.frames)
    prepared = args.out.with_suffix(".prep.onnx")
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    source = args.model
    if opset < 13:
        # Per-channel QuantizeLinear/DequantizeLinear need the `axis` attribute, which exists from opset 13.
        source = args.out.with_suffix(".opset13.onnx")
        onnx.save(onnx.version_converter.convert_version(model, 13), str(source))
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    if source != args.model:
        source.unlink()

    excluded = []
    if args.exclude_from:
        # Keep the tail of the network in float: walk forward from the given tensors.
        graph = onnx.load(str(prepared)).graph
        frontier, seen = set(args.exclude_from.split(",")), set()
        changed = True
        while changed:
            changed = False
            for node in graph.node:
                if node.name not in seen and frontier & set(node.input):
                    seen.add(node.name)
                    frontier |= set(node.output)
                    changed = True
        excluded = sorted(seen)
        if not excluded:
            raise SystemExit("--exclude-from matched no node input")

    method = dict(minmax=CalibrationMethod.MinMax, percentile=CalibrationMethod.Percentile,
                  entropy=CalibrationMethod.Entropy)[args.method]
    quantize_static(str(prepared), str(args.out), Reader(graph_input.name, frames), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    calibrate_method=method, nodes_to_exclude=excluded)
    prepared.unlink()
    # The quantised file must load and run; compare its raw output with the float model on the calibration frames.
    sessions = [ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]) for path in (args.model, args.out)]
    differences = []
    for frame in frames[::max(1, len(frames) // 20)]:
        a, b = (session.run(None, {graph_input.name: frame})[0] for session in sessions)
        differences.append(float(np.abs(a - b).max()))
    report = dict(source=str(args.model), source_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  output=str(args.out), output_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                  source_opset=opset, raw_output_max_abs_difference_median=float(np.median(differences)),
                  raw_output_max_abs_difference_max=float(max(differences)),
                  source_bytes=args.model.stat().st_size, output_bytes=args.out.stat().st_size,
                  kind=args.kind, input_size=size, method=args.method, calibration_frames=len(frames),
                  calibration_clips=used, nodes_kept_float=len(excluded), exclude_from=args.exclude_from)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
