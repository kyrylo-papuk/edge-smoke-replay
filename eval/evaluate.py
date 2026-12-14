#!/usr/bin/env python3
"""Offline replay evaluation, Python 3 standard library only.

python evaluate.py --manifest clips_manifest.csv --logs A=logs_A --logs B=logs_B --out report
The first model (or --reference) selects ONE setting on calibration for every model.
Unannotated positive clips provide a clip-hit proxy, never onset-verified event recall.
--onsets FILE adds hand-marked smoke onset times; only then is detection delay reported.
The 20x12 grid, the same-cell rule and the mask cost need frame_w/frame_h in the log meta.
"""
import argparse
from collections import defaultdict, deque
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

THRESHOLDS = tuple(i / 100 for i in range(10, 71, 5))
RULES = ((1, 1), (3, 5))
VERIFICATION_RUNS = (1, 3, 5, 8, 20)  # 20 samples at 2 Hz = Bosch default smoke verification time (10 s)
STEP = 0.5
REARM = 10
GRID_COLS, GRID_ROWS = 20, 12  # AVIOTEC 8000i IR divides the picture into 20 x 12 cells
CELL_COVER = 0.5  # a cell counts when a box covers more than this share of it (Bosch mask rule: "more than 50%")
SLICES = ("steam", "cloud", "general_negative", "smoke", "white_smoke", "fog", "exhaust")
FULL_REVIEW = {"reviewed", "fully_reviewed", "full_reviewed", "full_video_reviewed", "verified"}


class EvaluationError(ValueError):
    pass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value, name, minimum=None, maximum=None):
    if isinstance(value, bool):
        raise EvaluationError(f"{name}: boolean is not a number")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise EvaluationError(f"{name}: not numeric") from None
    if not math.isfinite(result) or (minimum is not None and result < minimum) or (maximum is not None and result > maximum):
        raise EvaluationError(f"{name}: invalid value {value!r}")
    return result


def category(row):
    kind = row["type"].strip().lower()
    return {"clouds": "cloud", "cloud_and_vegetation": "cloud", "negative_unclassified": "general_negative",
            "white_smoke_bright_background": "white_smoke", "geothermal_steam": "steam"}.get(kind, kind)


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"clip_id", "scene_id", "type", "label", "duration_seconds"}
        if not required <= set(reader.fieldnames or []):
            raise EvaluationError(f"Manifest requires {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise EvaluationError("Empty manifest")
    seen, hashes = set(), {}
    for row in rows:
        cid = row["clip_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cid) or cid in seen:
            raise EvaluationError(f"Unsafe or duplicate clip_id: {cid!r}")
        seen.add(cid)
        if not row["scene_id"] or row["label"] not in ("positive", "negative"):
            raise EvaluationError(f"{cid}: scene_id and positive/negative label required")
        row["duration_seconds"] = finite(row["duration_seconds"], f"{cid}: duration", 0.000001)
        row["category"] = category(row)
        raw_onset = (row.get("smoke_onset_seconds") or "").strip()
        row["onset_seconds"] = finite(raw_onset, f"{cid}: smoke_onset_seconds", 0) if raw_onset else None
        row["onset_uncertain"], row["onset_source"] = False, "manifest" if raw_onset else None
        if row["onset_seconds"] is not None and (row["label"] != "positive" or row["onset_seconds"] >= row["duration_seconds"]):
            raise EvaluationError(f"{cid}: onset needs a positive clip and must lie inside the clip")
        h = row.get("sha256", "")
        if h and h in hashes and hashes[h] != row["scene_id"]:
            raise EvaluationError("Identical source hashes assigned different scene_ids")
        if h:
            hashes[h] = row["scene_id"]
    return sorted(rows, key=lambda x: x["clip_id"])


def read_onsets(path):
    """Hand-marked onset file: `clip.avi (17 s) = 3.5`, text after # is a comment.

    `0` = smoke visible from the first frame; `4?` = used, flagged uncertain;
    `none` = the annotator saw no smoke at all; empty = not annotated yet.
    Returns {file stem: (seconds or None, uncertain, status)}.
    """
    result = {}
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line or not line.split("=", 1)[0].strip():
            raise EvaluationError(f"{path}:{line_no}: expected '<clip file> = <seconds>'")
        name, value = line.split("=", 1)
        key = Path(name.split()[0]).stem
        value = value.strip().replace(",", ".")
        uncertain = value.endswith("?")
        value = value.rstrip("?").strip()
        if key in result:
            raise EvaluationError(f"{path}:{line_no}: duplicate clip {key!r}")
        if not value:
            result[key] = (None, False, "not_annotated")
        elif value.lower() == "none":
            result[key] = (None, uncertain, "no_smoke_seen")
        else:
            result[key] = (finite(value, f"{path}:{line_no}: onset", 0), uncertain, "annotated")
    return result


def apply_onsets(rows, onsets):
    """Onset file entries override the manifest column; names match local_path stem or clip_id."""
    by_name = {}
    for row in rows:
        for key in {row["clip_id"], Path(row.get("local_path") or row["clip_id"]).stem}:
            by_name[key] = row
    notes = []
    for key, (seconds, uncertain, status) in sorted(onsets.items()):
        if key not in by_name:
            raise EvaluationError(f"Onset file names an unknown clip: {key!r}")
        row = by_name[key]
        if status == "not_annotated":
            continue
        if row["label"] != "positive":
            raise EvaluationError(f"{row['clip_id']}: onset given for a negative clip")
        if status == "no_smoke_seen":
            row["onset_seconds"], row["onset_uncertain"], row["onset_source"] = None, uncertain, "onsets_file:none"
            notes.append(f"{row['clip_id']}: annotator saw no smoke; clip keeps its positive label, delay not measured")
            continue
        if seconds >= row["duration_seconds"]:
            raise EvaluationError(f"{row['clip_id']}: onset {seconds} s is not inside the clip")
        row["onset_seconds"], row["onset_uncertain"], row["onset_source"] = seconds, uncertain, "onsets_file"
    return notes


def split_scenes(rows, seed=42):
    """Mixed-category scenes form a joint stratum; a scene is never split twice.

    Within each category/signature, sort SHA256(seed:scene_id), take rounded n/3.
    Singleton strata stay test-only and are explicitly descriptive.
    """
    scene_categories = defaultdict(set)
    for row in rows:
        scene_categories[row["scene_id"]].add(row["category"])
    strata = defaultdict(list)
    for scene, categories in scene_categories.items():
        strata["|".join(sorted(categories))].append(scene)
    assignments, diagnostics = {}, []
    for name, scenes in sorted(strata.items()):
        scenes.sort(key=lambda s: (hashlib.sha256(f"{seed}:{s}".encode()).hexdigest(), s))
        count = min(len(scenes) - 1, max(1, (len(scenes) + 1) // 3)) if len(scenes) > 1 else 0
        for i, scene in enumerate(scenes):
            assignments[scene] = "calibration" if i < count else "test"
        diagnostics.append(dict(stratum=name, scenes=len(scenes), calibration_scenes=count,
                                test_scenes=len(scenes) - count, descriptive_only=len(scenes) < 3))
    for row in rows:
        declared = row.get("split", "").strip()
        if declared not in ("", "unassigned", assignments[row["scene_id"]]):
            raise EvaluationError(f"{row['clip_id']}: declared split conflicts with frozen hash split")
    return {r["clip_id"]: assignments[r["scene_id"]] for r in rows}, diagnostics


def box_cells(box, frame_w, frame_h):
    """Grid cells (row * GRID_COLS + col) a detection stands for.

    box = [x, y, w, h], top-left corner, source-frame pixels (cpp/include/esr/types.hpp).
    A cell counts when the box covers more than CELL_COVER of its area. A box too small
    for that still marks the one cell that holds its centre, so no detection is lost.
    """
    x, y, w, h = box
    cw, ch = frame_w / GRID_COLS, frame_h / GRID_ROWS
    x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(frame_w, x + w), min(frame_h, y + h)
    cells = set()
    if x2 > x1 and y2 > y1:
        for col in range(min(GRID_COLS - 1, int(x1 // cw)), min(GRID_COLS - 1, int(x2 // cw)) + 1):
            ox = min(x2, (col + 1) * cw) - max(x1, col * cw)
            for row in range(min(GRID_ROWS - 1, int(y1 // ch)), min(GRID_ROWS - 1, int(y2 // ch)) + 1):
                oy = min(y2, (row + 1) * ch) - max(y1, row * ch)
                if ox > 0 and oy > 0 and ox * oy > CELL_COVER * cw * ch:
                    cells.add(row * GRID_COLS + col)
    if not cells:
        col = min(GRID_COLS - 1, max(0, int((x + w / 2) // cw)))
        row = min(GRID_ROWS - 1, max(0, int((y + h / 2) // ch)))
        cells.add(row * GRID_COLS + col)
    return frozenset(cells)


def load_log(path, row):
    meta, summary, frames, warnings, frame_size = None, None, [], [], None
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationError(f"{path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise EvaluationError(f"{path}:{line_no}: expected JSON object")
            kind = record.get("type")
            if summary is not None:
                raise EvaluationError(f"{path}: record after summary")
            if kind == "meta":
                if meta is not None or frames:
                    raise EvaluationError(f"{path}: duplicate or misplaced meta")
                meta = record
                if abs(finite(meta.get("proc_fps"), "proc_fps", 0.001) - 2) > 0.001:
                    raise EvaluationError(f"{path}: protocol requires 2 Hz")
                if finite(meta.get("floor"), "floor", 0, 1) > THRESHOLDS[0]:
                    raise EvaluationError(f"{path}: logged score floor exceeds the threshold grid")
                if "nms_iou" in meta and abs(finite(meta["nms_iou"], "nms_iou") - 0.45) > 0.0001:
                    raise EvaluationError(f"{path}: NMS IoU differs from 0.45")
                if "nms_iou" not in meta:
                    warnings.append("NMS IoU absent from meta; assumes C++ class-aware 0.45, not log-verifiable")
                if "frame_w" in meta or "frame_h" in meta:
                    frame_size = (finite(meta.get("frame_w"), "frame_w", 1), finite(meta.get("frame_h"), "frame_h", 1))
                else:
                    warnings.append("Frame size absent from meta; grid cells cannot be computed")
            elif kind == "frame":
                if meta is None:
                    raise EvaluationError(f"{path}: frame before meta")
                idx = record.get("idx")
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                    raise EvaluationError(f"{path}: invalid frame idx")
                t = finite(record.get("t"), "frame time", 0)
                if t >= row["duration_seconds"] + 0.05:
                    raise EvaluationError(f"{path}: frame beyond manifest duration")
                if frames and (idx <= frames[-1]["idx"] or t <= frames[-1]["t"]):
                    raise EvaluationError(f"{path}: duplicate or nonmonotone frames")
                slot = math.floor((t + 0.002) / STEP)
                if frames and slot == frames[-1]["slot"]:
                    raise EvaluationError(f"{path}: multiple frames in one 2 Hz sampling slot")
                if not isinstance(record.get("dets"), list):
                    raise EvaluationError(f"{path}: missing detection list")
                smoke_score, smoke = 0.0, []
                for det in record["dets"]:
                    if not isinstance(det, dict):
                        raise EvaluationError(f"{path}: malformed detection")
                    score = finite(det.get("score"), "detection score", 0, 1)
                    cls = det.get("cls")
                    if isinstance(cls, int) and not isinstance(cls, bool):
                        classes = meta.get("classes", [])
                        if cls < 0 or cls >= len(classes):
                            raise EvaluationError(f"{path}: class index has no class-name mapping")
                        cls = classes[cls]
                    if not isinstance(cls, str):
                        raise EvaluationError(f"{path}: invalid class")
                    box = det.get("box")
                    if not isinstance(box, list) or len(box) != 4:
                        raise EvaluationError(f"{path}: invalid xywh box")
                    values = [finite(v, "box coordinate") for v in box]
                    if min(values[2:]) <= 0:
                        raise EvaluationError(f"{path}: nonpositive box size")
                    if cls == "smoke":
                        smoke_score = max(smoke_score, score)
                        smoke.append((score, box_cells(values, *frame_size) if frame_size else None))
                # Deliberately ignore logged max_score/positive/alarm values.
                frames.append(dict(idx=idx, t=t, slot=slot, smoke_score=smoke_score, smoke=smoke))
            elif kind == "alarm":
                if meta is None:
                    raise EvaluationError(f"{path}: alarm before meta")
            elif kind == "summary":
                summary = record
            else:
                raise EvaluationError(f"{path}: unexpected record type {kind!r}")
    if meta is None or summary is None or not frames:
        raise EvaluationError(f"{path}: incomplete log (meta, frames and final summary required)")
    if summary.get("frames_processed") != len(frames):
        raise EvaluationError(f"{path}: summary frame count mismatch")
    source_fps = finite(meta.get("src_fps"), "src_fps", 0.001)
    tolerance = max(0.005, 1 / source_fps + 0.002)
    missing_slots = sum(max(0, b["slot"] - a["slot"] - 1) for a, b in zip(frames, frames[1:]))
    complete = (frames[0]["t"] <= tolerance and missing_slots == 0
                and frames[-1]["t"] + STEP + tolerance >= row["duration_seconds"])
    if not complete:
        warnings.append("Incomplete sampled coverage: no formal alarms/hour for this clip")
    # This is logged video/playback time, not an assertion of physical observation time.
    exposure = sum(max(0, min(STEP, row["duration_seconds"] - f["t"])) for f in frames)
    return dict(meta=meta, summary=summary, frames=frames, complete=complete,
                missing_slots=missing_slots, playback_seconds=exposure, warnings=warnings,
                frame_size=frame_size, sha256=digest(path))


def events(frames, threshold, k, n):
    window, active, negative_run, last = deque(), False, 0, None
    starts, resets = [], 0
    for frame in frames:
        if last is not None:
            if frame["t"] - last["t"] > 1.0 + 0.002:
                window.clear()
                active, negative_run = False, 0
                resets += 1
            elif frame["slot"] - last["slot"] > 1:
                negative_run = 0  # missing observations are not negative evidence
        while window and frame["slot"] - window[0][0] >= n:
            window.popleft()
        positive = frame["smoke_score"] >= threshold
        window.append((frame["slot"], positive))
        negative_run = 0 if positive else negative_run + 1
        if active:
            if negative_run >= REARM:
                active = False
        elif sum(value for _, value in window) >= k:
            active = True
            starts.append(frame["t"])
        last = frame
    return dict(alarm_events=len(starts), alarm_start_times=starts, gap_resets=resets,
                positive_frames=sum(f["smoke_score"] >= threshold for f in frames))


def cell_events(frames, threshold, m):
    """Same-cell rule: alarm when ONE grid cell is positive in m consecutive 2 Hz samples.

    A cell is positive in a sample when a smoke detection with score >= threshold maps to it
    (box_cells). Everything else mirrors events() with k = n = m, so the two curves differ
    only in "same cell" versus "any detection in the frame":
      - one alarm state per clip; an alarm starts when any cell reaches a run of m;
      - re-arm after REARM consecutive samples with no positive cell at all;
      - a missing sampling slot breaks every run and is not counted as negative evidence;
      - a gap over 1 s clears runs and the alarm state.
    Our variant, not Bosch's algorithm: Bosch documents per-cell alarms and a global
    verification time, not how the counter resets.
    """
    runs, active, negative_run, last = {}, False, 0, None
    starts, resets, positive_frames, ever = [], 0, 0, set()
    for frame in frames:
        if last is not None:
            if frame["t"] - last["t"] > 1.0 + 0.002:
                runs, active, negative_run = {}, False, 0
                resets += 1
            elif frame["slot"] - last["slot"] > 1:
                runs, negative_run = {}, 0
        cells = set()
        for score, det_cells in frame["smoke"]:
            if score >= threshold:
                cells |= det_cells
        ever |= cells
        positive_frames += bool(cells)
        runs = {cell: runs.get(cell, 0) + 1 for cell in cells}
        negative_run = 0 if cells else negative_run + 1
        if active:
            if negative_run >= REARM:
                active = False
        elif runs and max(runs.values()) >= m:
            active = True
            starts.append(frame["t"])
        last = frame
    return dict(alarm_events=len(starts), alarm_start_times=starts, gap_resets=resets,
                positive_frames=positive_frames, cells_ever_positive=sorted(ever))


def onset_fields(row, starts):
    """Delay = first alarm that starts at or after the marked onset, minus the onset.

    An alarm that starts before the onset is counted as "before visible smoke" and is never a
    detection, even if it is still active when smoke appears. No tolerance is applied.
    """
    onset = row.get("onset_seconds")
    if row["label"] != "positive" or onset is None:
        return dict(onset_seconds=None, onset_uncertain=bool(row.get("onset_uncertain")),
                    pre_onset_alarm_events=None, first_alarm_after_onset=None, delay_seconds=None)
    valid = [t for t in starts if t >= onset]
    return dict(onset_seconds=onset, onset_uncertain=bool(row.get("onset_uncertain")),
                pre_onset_alarm_events=len(starts) - len(valid),
                first_alarm_after_onset=valid[0] if valid else None,
                delay_seconds=valid[0] - onset if valid else None)


def rate_exclusions(row, log):
    reasons = []
    if row.get("timebase", "").lower() != "realtime":
        reasons.append("physical timebase not verified realtime")
    if row.get("visual_status", "").lower() not in FULL_REVIEW:
        reasons.append("full clip review not confirmed")
    status = row.get("download_status", "").lower()
    if status.startswith("failed") or "not_checked" in status:
        reasons.append("download not verified")
    if not log["complete"]:
        reasons.append("incomplete frame coverage")
    return reasons


def measure(rows, logs, setting, rule="frame"):
    """rule="frame": K-of-N on frames (events); rule="cell": same cell m = k = n times in a row."""
    per_clip = []
    for row in rows:
        log = logs[row["clip_id"]]
        if rule == "cell":
            if setting["k"] != setting["n"] or log["frame_size"] is None:
                raise EvaluationError("Same-cell rule needs k = n and frame size in the log meta")
            ev = cell_events(log["frames"], setting["threshold"], setting["k"])
        else:
            ev = events(log["frames"], **setting)
        per_clip.append(dict(clip_id=row["clip_id"], scene_id=row["scene_id"], category=row["category"],
                             label=row["label"], **ev, **onset_fields(row, ev["alarm_start_times"]),
                             duration_seconds=row["duration_seconds"],
                             playback_seconds=log["playback_seconds"], rate_exclusions=rate_exclusions(row, log)))
    return per_clip


def mask_cost(rows, logs, setting):
    """Cells one would mask to silence each negative clip that alarms under the common setting.

    Counted: every cell that was positive at the common threshold in any sample. Masking all of
    them silences the clip for certain; it is an upper bound, a smaller mask may also do.
    """
    result = []
    for clip in measure(rows, logs, setting):
        log = logs[clip["clip_id"]]
        if clip["label"] != "negative" or not clip["alarm_events"] or log["frame_size"] is None:
            continue
        cells = cell_events(log["frames"], setting["threshold"], 1)["cells_ever_positive"]
        result.append(dict(clip_id=clip["clip_id"], category=clip["category"], alarm_events=clip["alarm_events"],
                           cells=len(cells), grid_cells=GRID_COLS * GRID_ROWS,
                           frame_percent=100 * len(cells) / (GRID_COLS * GRID_ROWS), cell_indices=cells))
    return result


def aggregate(clips):
    negatives = [c for c in clips if c["label"] == "negative"]
    positives = [c for c in clips if c["label"] == "positive"]
    timed = [c for c in negatives if not c["rate_exclusions"]]
    hours = sum(c["duration_seconds"] for c in timed) / 3600
    detected = sum(c["alarm_events"] > 0 for c in positives)
    negative_hit = sum(c["alarm_events"] > 0 for c in negatives)
    timed_events = sum(c["alarm_events"] for c in timed)
    with_onset = [c for c in positives if c.get("onset_seconds") is not None]
    delays = sorted(c["delay_seconds"] for c in with_onset if c["delay_seconds"] is not None)
    return dict(clips=len(clips), scenes=len({c["scene_id"] for c in clips}),
                alarm_events=sum(c["alarm_events"] for c in clips),
                negative_clips=len(negatives), false_alarm_events=sum(c["alarm_events"] for c in negatives),
                negative_clips_with_alarm=negative_hit,
                negative_alarm_fraction=negative_hit / len(negatives) if negatives else None,
                positive_clips=len(positives), positive_clips_with_alarm=detected,
                misses_clip_proxy=len(positives) - detected,
                event_recall=None, event_recall_status="не измерено: нет интервалов событий/onset",
                event_recall_clip_proxy=detected / len(positives) if positives else None,
                event_recall_proxy_basis="one positive clip = one assumed event; pre-onset alarms may count",
                verified_negative_hours=hours, timed_negative_clips=len(timed),
                timed_false_alarm_events=timed_events,
                false_alarms_per_hour=timed_events / hours if hours > 0 else None,
                rate_excluded_negative_clips=len(negatives) - len(timed),
                onset_clips=len(with_onset), onset_uncertain_clips=sum(c["onset_uncertain"] for c in with_onset),
                detected_after_onset=len(delays),
                pre_onset_alarm_clips=sum(c["pre_onset_alarm_events"] > 0 for c in with_onset),
                pre_onset_alarm_events=sum(c["pre_onset_alarm_events"] for c in with_onset),
                delay_seconds=statistics.median(delays) if delays else None,
                delay_max_seconds=delays[-1] if delays else None, delay_values=delays,
                delay_status=("не измерено" if not with_onset else
                              "median over positive clips with a hand-marked onset and an alarm at or after it"),
                labels_status="publisher/manifest clip labels; event-level ground truth unverified")


def select_setting(rows, logs):
    if not any(r["label"] == "positive" for r in rows) or not any(r["label"] == "negative" for r in rows):
        raise EvaluationError("Calibration needs both positive and negative clips; do not choose on test")
    grid = []
    for threshold in THRESHOLDS:
        for k, n in RULES:
            setting = dict(threshold=threshold, k=k, n=n)
            metrics = aggregate(measure(rows, logs, setting))
            grid.append(dict(setting=setting, metrics=metrics))
    feasible = [g for g in grid if g["metrics"]["event_recall_clip_proxy"] >= 0.90]
    def tie(g):
        s = g["setting"]
        # Delay tie-break unavailable; skip it explicitly rather than inventing latency.
        return (g["metrics"]["false_alarm_events"], s["threshold"], s["k"], s["n"])
    if feasible:
        chosen = min(feasible, key=tie)
    else:
        chosen = min(grid, key=lambda g: (-g["metrics"]["event_recall_clip_proxy"],) + tie(g))
    return dict(setting=chosen["setting"], calibration=chosen["metrics"], grid=grid,
                target_recall=0.90, target_met=bool(feasible),
                recall_basis="clip-hit proxy, not onset-verified event recall",
                objective="min negative alarm event count at clip-proxy recall >=0.90; otherwise max proxy recall, min alarms",
                tie_break="delay unavailable; lower threshold, then 1/1 before 3/5")


def report_slices(clips):
    return {kind: aggregate([c for c in clips if c["category"] == kind])
            for kind in dict.fromkeys(SLICES + tuple(sorted({c["category"] for c in clips})))}


def evaluate(manifest, model_dirs, reference=None, seed=42, allow_partial=False, onsets=None):
    rows = read_manifest(manifest)
    onset_notes = apply_onsets(rows, read_onsets(onsets)) if onsets else []
    splits, strata = split_scenes(rows, seed)
    reference = reference or next(iter(model_dirs))
    if reference not in model_dirs:
        raise EvaluationError("Unknown reference model")
    missing = {name: [r["clip_id"] for r in rows if not (folder / (r["clip_id"] + ".jsonl")).is_file()]
               for name, folder in model_dirs.items()}
    missing_union = set(cid for ids in missing.values() for cid in ids)
    if missing_union and not allow_partial:
        raise EvaluationError("Missing logs (names must be <clip_id>.jsonl): " + json.dumps(missing))
    included = [r for r in rows if r["clip_id"] not in missing_union]
    if not included:
        raise EvaluationError("No common clips across all models")
    logs = {name: {r["clip_id"]: load_log(folder / (r["clip_id"] + ".jsonl"), r) for r in included}
            for name, folder in model_dirs.items()}
    for row in included:
        ref_frames = logs[reference][row["clip_id"]]["frames"]
        for name in model_dirs:
            actual = logs[name][row["clip_id"]]["frames"]
            if len(actual) != len(ref_frames) or any(a["idx"] != b["idx"] or abs(a["t"] - b["t"]) > 0.002
                                                    for a, b in zip(actual, ref_frames)):
                raise EvaluationError(f"{name}/{row['clip_id']}: frame/PTS sequence differs from reference")
    calibration = [r for r in included if splits[r["clip_id"]] == "calibration"]
    test = [r for r in included if splits[r["clip_id"]] == "test"]
    if not test:
        raise EvaluationError("No test clips")
    selection = select_setting(calibration, logs[reference])
    # Freeze all secondary settings using calibration before evaluating any test rows.
    individual = {name: selection if name == reference else select_setting(calibration, logs[name])
                  for name in model_dirs}
    setting = selection["setting"]
    grid_ready = all(log["frame_size"] is not None for model_logs in logs.values() for log in model_logs.values())
    config = dict(seed=seed, sampling_hz=2, rearm_negative_frames=10, gap_reset_seconds=1,
                  reference=reference, setting=setting, splits=splits, manifest_sha256=digest(manifest),
                  verification_runs=list(VERIFICATION_RUNS),
                  grid=dict(cols=GRID_COLS, rows=GRID_ROWS, cell_cover=CELL_COVER, available=grid_ready,
                            rule="same cell positive in M consecutive samples; re-arm as the frame rule"),
                  onsets_sha256=digest(onsets) if onsets else None,
                  onsets={r["clip_id"]: dict(seconds=r["onset_seconds"], uncertain=r["onset_uncertain"],
                                             source=r["onset_source"])
                          for r in rows if r["onset_source"]},
                  individual_settings={name: sel["setting"] for name, sel in individual.items()})
    output = dict(schema_version=2, created_utc=datetime.now(timezone.utc).isoformat(), config=config,
                  config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                  incomplete=bool(missing_union), missing_logs=missing, strata=strata,
                  selection=selection, models={}, warnings=[
                      "Exploratory pilot: clip labels do not establish event intervals or onset.",
                      "event_recall is null; event_recall_clip_proxy is descriptive only and drives provisional calibration.",
                      "Unknown/unreviewed timebases excluded from formal alarms/hour; delay is not measured.",
                      "Single model-reference calibration shared by all models; no model-specific tuning on test.",
                      "Secondary individual calibration uses the same calibration rows/rule; both threshold and K/N may differ.",
                      "Consecutive-positive curves are descriptive only, not a reconstruction of Bosch verification logic.",
                      "M/2 is nominal sample-window duration; first-to-last positive sample span is (M-1)/2, not detection delay.",
                      "Cross-category scenes use joint strata to avoid leakage; singleton strata are test-only.",
                      "Fewer than three scene groups in a slice is descriptive, not generalisable.",
                      "NMS cannot be undone from filtered detections; presence-of-smoke uses strongest retained score.",
                      "Times are taken from the log; actual source PTS/acquisition speed cannot be independently verified here.",
                      "Same-cell rule is our variant: Bosch documents per-cell alarms and a global verification time, not the counter reset.",
                      "Mask cost counts every cell ever positive at the common threshold: sufficient to silence the clip, not minimal.",
                      "Onsets are hand-marked visible-smoke times; alarms before the onset are not detections; no tolerance applied.",
                      "Calibration still uses the clip-hit proxy, also when onsets are present."] + onset_notes)
    for name in model_dirs:
        clips = measure(test, logs[name], setting)
        comparisons = []
        for k, n in RULES:
            s = dict(threshold=setting["threshold"], k=k, n=n)
            comparisons.append(dict(setting=s, aggregate=aggregate(measure(test, logs[name], s))))
        verification, same_cell = [], []
        for m in VERIFICATION_RUNS:
            s = dict(threshold=setting["threshold"], k=m, n=m)
            curve_clips = measure(test, logs[name], s)
            verification.append(dict(m=m, nominal_window_seconds=m * STEP,
                                     first_to_last_sample_seconds=(m - 1) * STEP,
                                     setting=s, aggregate=aggregate(curve_clips),
                                     slices=report_slices(curve_clips)))
            if grid_ready:
                cell_clips = measure(test, logs[name], s, rule="cell")
                same_cell.append(dict(m=m, nominal_window_seconds=m * STEP,
                                      first_to_last_sample_seconds=(m - 1) * STEP,
                                      setting=s, aggregate=aggregate(cell_clips),
                                      slices=report_slices(cell_clips), clips=cell_clips))
        individual_clips = measure(test, logs[name], individual[name]["setting"])
        output["models"][name] = dict(test=aggregate(clips), slices=report_slices(clips), clips=clips,
                                      fixed_threshold_temporal_comparisons=comparisons,
                                      verification_time_curve=verification,
                                      same_cell_verification_curve=same_cell if grid_ready else None,
                                      mask_cost=mask_cost(test, logs[name], setting) if grid_ready else None,
                                      secondary_individual_calibration=dict(
                                          selection=individual[name], test=aggregate(individual_clips),
                                          slices=report_slices(individual_clips), clips=individual_clips),
                                      calibration_at_common_setting=aggregate(measure(calibration, logs[name], setting)),
                                      input_logs={cid: dict(sha256=log["sha256"], meta=log["meta"],
                                                           warnings=log["warnings"], complete=log["complete"],
                                                           missing_slots=log["missing_slots"])
                                                  for cid, log in logs[name].items()})
    return output


NAMES = {"steam": "пар (proxy)", "cloud": "облака", "general_negative": "общие негативы",
         "smoke": "дым", "white_smoke": "белый дым", "fog": "туман", "exhaust": "выхлоп"}


def delay_text(m):
    if not m["onset_clips"]:
        return "не измерено"
    if m["delay_seconds"] is None:
        return "нет обнаружений"
    return f"{m['delay_seconds']:.1f} / {m['delay_max_seconds']:.1f}"


def curve_table(points):
    """One row per M. The slice column lists false events as steam/fog/cloud/general."""
    lines = ["| M | Окно, с | Интервал отсчётов, с | Ложные события | Негативы с тревогой | Ложные: пар/туман/облака/общие | "
             "Positive hits / n | Misses proxy | После onset x/n | До видимого дыма, клипы | Задержка медиана / макс, с | Alarms/hour |",
             "|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for point in points:
        m = point["aggregate"]
        rate = "не измерено" if m["false_alarms_per_hour"] is None else f"{m['false_alarms_per_hour']:.2f}"
        by_slice = "/".join(str(point["slices"][k]["false_alarm_events"]) for k in ("steam", "fog", "cloud", "general_negative"))
        onset = f"{m['detected_after_onset']}/{m['onset_clips']}" if m["onset_clips"] else "не измерено"
        early = str(m["pre_onset_alarm_clips"]) if m["onset_clips"] else "не измерено"
        lines.append(f"| {point['m']} | {point['nominal_window_seconds']:.1f} | {point['first_to_last_sample_seconds']:.1f} | "
                     f"{m['false_alarm_events']} | {m['negative_clips_with_alarm']}/{m['negative_clips']} | {by_slice} | "
                     f"{m['positive_clips_with_alarm']}/{m['positive_clips']} | {m['misses_clip_proxy']} | "
                     f"{onset} | {early} | {delay_text(m)} | {rate} |")
    return lines


def markdown(result):
    cfg, sel = result["config"], result["selection"]
    s = sel["setting"]
    names = NAMES
    onset_total = sum(1 for v in cfg.get("onsets", {}).values() if v["seconds"] is not None)
    if onset_total:
        delay_note = [f"**Задержка: измерена там, где вручную размечено начало видимого дыма (onset): {onset_total} клип(ов) "
                      "во всём манифесте, в таблицах ниже — только test. Event recall: не измерено (нет интервалов событий).**",
                      "Задержка = время первой тревоги, начавшейся не раньше onset, минус onset. Тревога, начавшаяся до onset, "
                      "считается отдельно («до видимого дыма») и обнаружением не считается. Допуск не применяется."]
    else:
        delay_note = ["**Задержка: не измерено. Event recall: не измерено без интервалов событий/onset.**"]
    lines = ["# Пилотная оценка replay", "",
             f"Reference: `{cfg['reference']}`. Общий threshold **{s['threshold']:.2f}**, K/N **{s['k']}/{s['n']}**; 2 Hz, re-arm 10.",
             f"Config SHA-256: `{result['config_sha256']}`.", "",
             *delay_note,
             "В таблице recall proxy = доля положительных клипов хотя бы с одной тревогой. "
             "Тревога до появления дыма может дать ложный успех этого proxy. Misses также относятся к клипам.", "",
             f"Calibration target proxy recall ≥0.90: {'достигнут' if sel['target_met'] else 'НЕ достигнут; выбран максимальный recall proxy'}.",
             "При равенстве числа ложных событий выбран меньший threshold; tie-break по задержке пропущен.",
             "Настройка общая для всех моделей, выбрана только по calibration reference.", "",
             "Alarms/hour рассчитаны только на полностью просмотренных realtime-негативах с полным логом. "
             "Число допустимых клипов и часов приведено рядом; это может быть подмножество строки.", ""]
    if result["incomplete"]:
        lines += ["**НЕПОЛНОЕ ПОКРЫТИЕ:** использовано только пересечение доступных клипов; пропуски в results.json.", ""]
    for name, model in result["models"].items():
        lines += [f"## {name} — test", "", "| Срез | Клипы / группы сцен | Ложные события | Негативы с тревогой | Positive hits / n | Recall proxy | Misses proxy | Alarms/hour | Допущено негативов / часы |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for kind, m in [("all", model["test"])] + list(model["slices"].items()):
            if not m["clips"] and kind not in SLICES:
                continue
            rate = "не измерено" if m["false_alarms_per_hour"] is None else f"{m['false_alarms_per_hour']:.2f}"
            recall = "—" if m["event_recall_clip_proxy"] is None else f"{m['event_recall_clip_proxy']:.3f}"
            label = "Все" if kind == "all" else names.get(kind, kind)
            if m["scenes"] < 3:
                label += " (описательно)"
            lines.append(f"| {label} | {m['clips']} / {m['scenes']} | {m['false_alarm_events']} | "
                         f"{m['negative_clips_with_alarm']}/{m['negative_clips']} | {m['positive_clips_with_alarm']}/{m['positive_clips']} | "
                         f"{recall} | {m['misses_clip_proxy']} | {rate} | {m['timed_negative_clips']} / {m['verified_negative_hours']:.5f} |")
        lines += ["", "Фиксированное сравнение временного фильтра при общем threshold (test, без выбора по test):", "",
                  "| K/N | Ложные события | Positive hits / n | Misses proxy |", "|---|---:|---:|---:|"]
        for comparison in model["fixed_threshold_temporal_comparisons"]:
            m, s2 = comparison["aggregate"], comparison["setting"]
            lines.append(f"| {s2['k']}/{s2['n']} | {m['false_alarm_events']} | {m['positive_clips_with_alarm']}/{m['positive_clips']} | {m['misses_clip_proxy']} |")
        lines += ["", "Описательная кривая M подряд при общем threshold; пропуск/отрицательный кадр прерывает серию.",
                  "M/2 — номинальное окно; (M−1)/2 — интервал между первым и последним отсчётом. Это не задержка обнаружения.",
                  "Алгоритм Bosch не воспроизводится: Smoke Verification time в AVIOTEC 8000i IR User manual (F.01U.414.168, 2023.10), стр. 44 — 4–30 с, по умолчанию 10 с. Короткие ролики (<10 с) при M=20 тревогу дать не могут.", ""]
        lines += curve_table(model["verification_time_curve"])
        lines += ["", f"Та же ячейка, M подряд (сетка {GRID_COLS}×{GRID_ROWS}): тревога, когда ОДНА И ТА ЖЕ ячейка положительна в M отсчётах подряд.",
                  "Ячейка положительна, если бокс дыма со score ≥ threshold закрывает больше 50 % её площади; "
                  "слишком маленький бокс отмечает одну ячейку со своим центром. Повторное взведение — как у покадрового правила.",
                  "Bosch документирует, что каждая ячейка может вызвать тревогу и что время подтверждения стартует, "
                  "когда хотя бы одна ячейка в тревоге (Planning manual F.01U.414.169, стр. 19). Как сбрасывается счётчик, "
                  "не описано, поэтому правило «та же ячейка» — наш вариант, а не алгоритм Bosch.", ""]
        if model["same_cell_verification_curve"] is None:
            lines += ["Не измерено: в логах нет размера кадра (frame_w, frame_h).", ""]
        else:
            lines += curve_table(model["same_cell_verification_curve"]) + [""]
            lines += ["Цена маски: негативные клипы test с тревогой при общей настройке. Ячейки — все, что хоть раз были "
                      "положительны при общем threshold. Замаскировать их достаточно, чтобы клип замолчал; это оценка сверху, не минимум. "
                      "Маска — документированное Bosch средство от пара (User manual F.01U.414.168, стр. 45).", "",
                      "| Клип | Срез | Ложные события | Ячеек к маскированию / 240 | Доля кадра, % |", "|---|---|---:|---:|---:|"]
            for item in model["mask_cost"]:
                lines.append(f"| {item['clip_id']} | {names.get(item['category'], item['category'])} | {item['alarm_events']} | "
                             f"{item['cells']} / {item['grid_cells']} | {item['frame_percent']:.0f} |")
            if not model["mask_cost"]:
                lines.append("| — | — | 0 | 0 / 240 | 0 |")
            lines.append("")
        t = model["test"]
        if t["onset_clips"]:
            lines += [f"Задержка при общей настройке (test): обнаружено после onset {t['detected_after_onset']}/{t['onset_clips']}, "
                      f"клипов с тревогой до видимого дыма {t['pre_onset_alarm_clips']}, задержка медиана / макс, с: {delay_text(t)}"
                      + (f"; onset с пометкой «?»: {t['onset_uncertain_clips']}" if t["onset_uncertain_clips"] else "") + ".", ""]
    lines += ["## Вторичный отчёт: индивидуальная calibration", "",
              "Для каждой модели та же calibration, сетка и правило выбора. Настройки зафиксированы до test. "
              "Основное сравнение выше сохраняет общие threshold и K/N. Здесь могут изменяться оба параметра; "
              "этот отчёт сам по себе не доказывает улучшение различающей способности.", "",
              "| Модель | Threshold | K/N | Cal target ≥0.90 | Test FA | Negative x/n | Positive x/n | Misses proxy | Alarms/hour |",
              "|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for name, model in result["models"].items():
        secondary = model["secondary_individual_calibration"]
        chosen, m = secondary["selection"], secondary["test"]
        s2 = chosen["setting"]
        rate = "не измерено" if m["false_alarms_per_hour"] is None else f"{m['false_alarms_per_hour']:.2f}"
        lines.append(f"| {name} | {s2['threshold']:.2f} | {s2['k']}/{s2['n']} | {chosen['target_met']} | "
                     f"{m['false_alarm_events']} | {m['negative_clips_with_alarm']}/{m['negative_clips']} | "
                     f"{m['positive_clips_with_alarm']}/{m['positive_clips']} | {m['misses_clip_proxy']} | {rate} |")
    lines += ["", "Индивидуальная calibration — test по срезам (малые группы описательные):", "",
              "| Модель | Срез | Клипы / сцены | FA | Negative x/n | Positive x/n | Misses proxy | Alarms/hour |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, model in result["models"].items():
        for kind, m in model["secondary_individual_calibration"]["slices"].items():
            rate = "не измерено" if m["false_alarms_per_hour"] is None else f"{m['false_alarms_per_hour']:.2f}"
            lines.append(f"| {name} | {names.get(kind, kind)} | {m['clips']} / {m['scenes']} | "
                         f"{m['false_alarm_events']} | {m['negative_clips_with_alarm']}/{m['negative_clips']} | "
                         f"{m['positive_clips_with_alarm']}/{m['positive_clips']} | {m['misses_clip_proxy']} | {rate} |")
    lines.append("")
    lines += ["## Ограничения", ""] + ["- " + w for w in result["warnings"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--logs", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--reference")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Explicit exploratory common-clip subset; never silently drop missing logs")
    parser.add_argument("--onsets", type=Path, help="Hand-marked onset file: '<clip file> = <seconds>' per line")
    args = parser.parse_args()
    models = {}
    for value in args.logs:
        if "=" not in value:
            parser.error("--logs must be NAME=DIR")
        name, folder = value.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in models:
            parser.error("Model names must be distinct ASCII letters/numbers/underscore/dot/hyphen")
        models[name] = Path(folder)
    if args.out.exists():
        parser.error("Output directory exists. Use a fresh path to preserve the frozen result.")
    try:
        result = evaluate(args.manifest, models, args.reference, args.seed, args.allow_partial, args.onsets)
    except (EvaluationError, OSError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (args.out / "results.md").write_text(markdown(result), encoding="utf-8")
    with (args.out / "split_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "scene_id", "category", "split"])
        for row in read_manifest(args.manifest):
            writer.writerow([row["clip_id"], row["scene_id"], row["category"], result["config"]["splits"][row["clip_id"]]])
    print(json.dumps({"output": str(args.out), "selection": result["selection"]["setting"],
                      "incomplete": result["incomplete"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
