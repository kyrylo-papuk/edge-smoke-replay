import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import evaluate as e


def log_file(path, scores, fire=False, time_shift=0, size=None, boxes=None):
    """size=(w, h) adds the frame size to meta; boxes[i] replaces the default box of sample i."""
    meta = dict(type="meta", proc_fps=2, src_fps=30, floor=0.05, nms_iou=0.45, classes=["fire", "smoke"])
    if size:
        meta.update(frame_w=size[0], frame_h=size[1])
    lines = [meta]
    for i, score in enumerate(scores):
        box = boxes[i] if boxes else [0, 0, 10, 10]
        dets = [dict(cls="fire" if fire else "smoke", score=score, box=box)] if score >= 0.05 else []
        lines.append(dict(type="frame", idx=i * 15, t=i * 0.5 + time_shift,
                          max_score=1, positive=True, dets=dets))
    # These logged alarms are intentionally nonsense: evaluation must ignore them.
    lines += [dict(type="alarm", t=0), dict(type="summary", frames_processed=len(scores), alarms=999)]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")


def fixture(root):
    rows = []
    for label, kind in (("positive", "smoke"), ("negative", "general_negative")):
        for i in range(6):
            cid = f"{label}_{i}"
            rows.append(dict(clip_id=cid, scene_id=cid, type=kind, label=label, duration_seconds=6,
                             timebase="realtime", visual_status="full_video_reviewed", split="unassigned"))
    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    folders = {name: root / name for name in ("A", "B")}
    for name, folder in folders.items():
        folder.mkdir()
        for row in rows:
            score = 0.4 if row["label"] == "positive" else 0.2
            if name == "B" and row["label"] == "positive":
                score = 0.1
            log_file(folder / (row["clip_id"] + ".jsonl"), [score] * 12)
    return manifest, folders


class EvaluationTests(unittest.TestCase):
    def test_hash_split_is_stable_and_scene_atomic(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, _ = fixture(Path(td))
            rows = e.read_manifest(manifest)
            assignments, _ = e.split_scenes(rows)
            self.assertEqual(assignments, e.split_scenes(list(reversed(rows)))[0])
            for kind in ("smoke", "general_negative"):
                subset = [r for r in rows if r["category"] == kind]
                ordered = sorted(subset, key=lambda r: e.hashlib.sha256(f"42:{r['scene_id']}".encode()).hexdigest())
                self.assertTrue(all(assignments[r["clip_id"]] == "calibration" for r in ordered[:2]))
            rows[0]["scene_id"] = rows[-1]["scene_id"]
            mixed, _ = e.split_scenes(rows)
            self.assertEqual(mixed[rows[0]["clip_id"]], mixed[rows[-1]["clip_id"]])

    def test_kofn_early_trigger_and_ten_negative_rearm(self):
        scores = [1] * 3 + [0] * 10 + [1] * 3
        frames = [dict(slot=i, t=i * 0.5, smoke_score=s) for i, s in enumerate(scores)]
        result = e.events(frames, 0.4, 3, 5)
        self.assertEqual(result["alarm_start_times"], [1.0, 7.5])
        # Nine negatives do not rearm the alarm.
        shorter = [1] * 3 + [0] * 9 + [1] * 3
        self.assertEqual(e.events([dict(slot=i, t=i * 0.5, smoke_score=s) for i, s in enumerate(shorter)], 0.4, 3, 5)["alarm_events"], 1)

    def test_gap_resets_and_missing_slots_are_not_negatives(self):
        frames = [dict(slot=i, t=i * 0.5, smoke_score=1) for i in (0, 1, 5)]
        self.assertEqual(e.events(frames, 0.4, 3, 5)["alarm_events"], 0)
        self.assertEqual(e.events(frames, 0.4, 3, 5)["gap_resets"], 1)

    def test_consecutive_curve_timing_interruptions_and_missing_samples(self):
        frames = [dict(slot=i, t=i * 0.5, smoke_score=1) for i in range(max(e.VERIFICATION_RUNS) + 4)]
        for m in e.VERIFICATION_RUNS:
            self.assertEqual(e.events(frames, 0.4, m, m)["alarm_start_times"], [(m - 1) * 0.5])
        frames[2]["smoke_score"] = 0
        self.assertEqual(e.events(frames, 0.4, 3, 3)["alarm_start_times"], [2.5])
        del frames[2]  # Missing slot also breaks a series, even without >1 s reset.
        self.assertEqual(e.events(frames, 0.4, 3, 3)["alarm_start_times"], [2.5])

    def test_individual_calibration_is_secondary_and_never_uses_test(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, folders = fixture(Path(td))
            result = e.evaluate(manifest, folders)
            primary = result["selection"]
            b = result["models"]["B"]
            self.assertEqual(b["test"]["positive_clips_with_alarm"], 0)
            secondary = b["secondary_individual_calibration"]
            self.assertEqual(secondary["selection"]["setting"], dict(threshold=0.1, k=1, n=1))
            self.assertEqual(secondary["test"]["positive_clips_with_alarm"], 4)
            self.assertEqual(secondary["test"]["false_alarm_events"], 4)
            for name in folders:
                points = result["models"][name]["verification_time_curve"]
                self.assertEqual([p["m"] for p in points], list(e.VERIFICATION_RUNS))
                self.assertEqual([p["nominal_window_seconds"] for p in points], [m * 0.5 for m in e.VERIFICATION_RUNS])
                self.assertTrue(all(p["setting"]["threshold"] == 0.25 for p in points))
                self.assertEqual(points[0]["aggregate"], result["models"][name]["test"])
                for cid, split in result["config"]["splits"].items():
                    if split == "test":
                        log_file(folders[name] / (cid + ".jsonl"), [0.9] * 12)
            changed = e.evaluate(manifest, folders)
            self.assertEqual(changed["selection"], primary)
            for name in folders:
                self.assertEqual(changed["models"][name]["secondary_individual_calibration"]["selection"],
                                 result["models"][name]["secondary_individual_calibration"]["selection"])

    def test_ignores_logged_positive_and_fire_detections(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fire.jsonl"
            log_file(path, [0.99] * 6, fire=True)
            log = e.load_log(path, {"duration_seconds": 3})
            self.assertEqual(e.events(log["frames"], 0.1, 1, 1)["alarm_events"], 0)

    def test_reference_calibration_shared_and_test_not_used(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, folders = fixture(Path(td))
            result = e.evaluate(manifest, folders)
            setting = dict(threshold=0.25, k=1, n=1)
            self.assertEqual(result["selection"]["setting"], setting)
            self.assertEqual(result["models"]["A"]["test"]["event_recall_clip_proxy"], 1)
            self.assertEqual(result["models"]["B"]["test"]["event_recall_clip_proxy"], 0)
            self.assertIsNone(result["models"]["A"]["test"]["event_recall"])
            for cid, split in result["config"]["splits"].items():
                if split == "test":
                    log_file(folders["A"] / (cid + ".jsonl"), [0.9] * 12)
            changed = e.evaluate(manifest, folders)
            self.assertEqual(changed["selection"]["setting"], setting)
            self.assertEqual(changed["models"]["A"]["test"]["false_alarm_events"], 4)
            self.assertEqual(changed["models"]["A"]["test"]["false_alarms_per_hour"], 600)

    def test_unknown_timebase_cannot_produce_formal_rate(self):
        row = dict(timebase="unverified_realtime", visual_status="four_sampled_frames_reviewed_full_annotation_pending")
        reasons = e.rate_exclusions(row, dict(complete=True))
        clips = [dict(clip_id="x", scene_id="s", label="negative", alarm_events=2,
                      duration_seconds=60, rate_exclusions=reasons)]
        result = e.aggregate(clips)
        self.assertIsNone(result["false_alarms_per_hour"])
        self.assertEqual(result["false_alarm_events"], 2)

    def test_unreachable_recall_target_is_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, folders = fixture(Path(td))
            rows = e.read_manifest(manifest)
            for r in rows:
                if r["label"] == "positive":
                    log_file(folders["A"] / (r["clip_id"] + ".jsonl"), [0] * 12)
            result = e.evaluate(manifest, folders)
            self.assertFalse(result["selection"]["target_met"])
            self.assertEqual(result["selection"]["calibration"]["event_recall_clip_proxy"], 0)

    def test_missing_truncated_and_unaligned_logs_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, folders = fixture(Path(td))
            path = folders["A"] / "positive_0.jsonl"
            original = path.read_text()
            path.unlink()
            with self.assertRaisesRegex(e.EvaluationError, "Missing logs"):
                e.evaluate(manifest, folders)
            path.write_text("\n".join(original.splitlines()[:-1]))
            with self.assertRaisesRegex(e.EvaluationError, "incomplete log"):
                e.evaluate(manifest, folders)
            path.write_text(original)
            log_file(folders["B"] / "positive_0.jsonl", [0.4] * 12, time_shift=0.01)
            with self.assertRaisesRegex(e.EvaluationError, "differs from reference"):
                e.evaluate(manifest, folders)

    def test_box_maps_to_cells_covered_over_half_or_to_its_centre_cell(self):
        # Frame 200 x 120 -> cells of 10 x 10 px; index = row * 20 + col.
        self.assertEqual(e.box_cells([0, 0, 200, 120], 200, 120), frozenset(range(240)))
        # Covers cell (0,0) fully, 60 % of (1,0), 40 % of (0,1), 24 % of (1,1).
        self.assertEqual(e.box_cells([0, 0, 16, 14], 200, 120), frozenset({0, 1}))
        # Exactly half of a cell is not "more than 50 %": falls back to the centre cell.
        self.assertEqual(e.box_cells([10, 0, 5, 10], 200, 120), frozenset({1}))
        # Tiny box: only the cell with its centre; boxes at the far edge stay inside the grid.
        self.assertEqual(e.box_cells([57, 33, 2, 2], 200, 120), frozenset({3 * 20 + 5}))
        self.assertEqual(e.box_cells([198, 118, 2, 2], 200, 120), frozenset({239}))

    def test_same_cell_rule_needs_one_cell_and_rearms_like_the_frame_rule(self):
        def frames(cells_per_sample, slots=None):
            slots = slots or range(len(cells_per_sample))
            return [dict(slot=i, t=i * 0.5, smoke_score=1 if c else 0, smoke=[(0.9, frozenset(c))] if c else [])
                    for i, c in zip(slots, cells_per_sample)]
        moving = frames([{1}, {2}, {3}, {4}])
        self.assertEqual(e.events(moving, 0.4, 3, 3)["alarm_events"], 1)   # frame rule: any detection
        self.assertEqual(e.cell_events(moving, 0.4, 3)["alarm_events"], 0)  # no single cell persists
        steady = frames([{1, 7}, {1}, {1, 9}])
        result = e.cell_events(steady, 0.4, 3)
        self.assertEqual(result["alarm_start_times"], [1.0])
        self.assertEqual(result["cells_ever_positive"], [1, 7, 9])
        self.assertEqual(e.cell_events(steady, 0.95, 3)["alarm_events"], 0)  # below threshold: no cell
        # Ten samples without any positive cell re-arm; nine do not.
        for quiet, expected in ((10, 2), (9, 1)):
            self.assertEqual(e.cell_events(frames([{1}] * 3 + [set()] * quiet + [{1}] * 3), 0.4, 3)["alarm_events"], expected)
        # A missing sampling slot breaks the run.
        self.assertEqual(e.cell_events(frames([{1}] * 3, slots=(0, 1, 3)), 0.4, 3)["alarm_events"], 0)
        # Never more alarms than the frame rule on the same samples.
        mixed = frames([{1}, {1}, {2}, {2}, {2}, set(), {5}, {5}, {6}, {6}, {6}])
        for m in (1, 2, 3):
            self.assertLessEqual(e.cell_events(mixed, 0.4, m)["alarm_events"], e.events(mixed, 0.4, m, m)["alarm_events"])

    def test_onset_file_parsing_and_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "onsets.txt"
            path.write_text("# comment\n\na.avi (17 s)  = 3.5\nb.avi (9 s) = 0   # from frame one\n"
                            "c.avi = 4?\nd.avi (5 s) = none\ne.avi (5 s) =\nf.avi = 2,5\n", encoding="utf-8")
            self.assertEqual(e.read_onsets(path), {
                "a": (3.5, False, "annotated"), "b": (0.0, False, "annotated"), "c": (4.0, True, "annotated"),
                "d": (None, False, "no_smoke_seen"), "e": (None, False, "not_annotated"), "f": (2.5, False, "annotated")})
            for bad in ("a.avi 3", "a.avi = soon", "a.avi = -1", "a.avi = 1\na.avi = 2"):
                path.write_text(bad + "\n", encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(e.EvaluationError):
                    e.read_onsets(path)

    def test_delay_counts_only_alarms_at_or_after_onset(self):
        row = dict(label="positive", onset_seconds=4.0, onset_uncertain=True)
        late = e.onset_fields(row, [1.0, 6.5, 9.0])
        self.assertEqual((late["pre_onset_alarm_events"], late["first_alarm_after_onset"], late["delay_seconds"]), (1, 6.5, 2.5))
        early_only = e.onset_fields(row, [1.0])
        self.assertEqual((early_only["pre_onset_alarm_events"], early_only["delay_seconds"]), (1, None))
        self.assertEqual(e.onset_fields(row, [4.0])["delay_seconds"], 0.0)
        self.assertIsNone(e.onset_fields(dict(label="positive", onset_seconds=None), [1.0])["delay_seconds"])
        self.assertIsNone(e.onset_fields(dict(label="negative", onset_seconds=None), [1.0])["pre_onset_alarm_events"])
        clips = [dict(clip_id=str(i), scene_id=str(i), label="positive", alarm_events=1, duration_seconds=10,
                      rate_exclusions=[], **e.onset_fields(row, starts)) for i, starts in enumerate(([4.5], [7.0], [1.0], [9.0]))]
        result = e.aggregate(clips)
        self.assertEqual((result["onset_clips"], result["detected_after_onset"], result["pre_onset_alarm_clips"]), (4, 3, 1))
        self.assertEqual((result["delay_seconds"], result["delay_max_seconds"], result["onset_uncertain_clips"]), (3.0, 5.0, 4))

    def test_grid_curve_mask_cost_and_delay_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest, folders = fixture(root)
            size = (200, 120)
            for name, folder in folders.items():
                for cid, label in [(f"{l}_{i}", l) for l in ("positive", "negative") for i in range(6)]:
                    if label == "positive":
                        # Smoke from sample 4 (t = 2.0 s), always in the same two cells.
                        scores, boxes = [0] * 4 + [0.9] * 8, [[0, 0, 20, 10]] * 12
                    else:
                        # A detection that jumps to a new cell every sample: frame rule alarms, same-cell rule does not.
                        scores, boxes = [0.9] * 12, [[10 * i, 50, 10, 10] for i in range(12)]
                    log_file(folder / (cid + ".jsonl"), scores, size=size, boxes=boxes)
            onsets = root / "onsets.txt"
            onsets.write_text("".join(f"positive_{i}.avi = {'1.0?' if i == 0 else '1.0'}\n" for i in range(6)), encoding="utf-8")
            result = e.evaluate(manifest, folders, onsets=onsets)
            self.assertTrue(result["config"]["grid"]["available"])
            self.assertEqual(result["config"]["onsets"]["positive_0"], dict(seconds=1.0, uncertain=True, source="onsets_file"))
            model = result["models"]["A"]
            frame_curve = {p["m"]: p["aggregate"] for p in model["verification_time_curve"]}
            cell_curve = {p["m"]: p["aggregate"] for p in model["same_cell_verification_curve"]}
            self.assertEqual((frame_curve[3]["negative_clips_with_alarm"], cell_curve[3]["negative_clips_with_alarm"]), (4, 0))
            self.assertEqual((frame_curve[3]["positive_clips_with_alarm"], cell_curve[3]["positive_clips_with_alarm"]), (4, 4))
            # Smoke scores start at t = 2.0 s, onset marked at 1.0 s: delay = 1.0 s + (m - 1) * 0.5 s.
            self.assertEqual([cell_curve[m]["delay_seconds"] for m in (1, 3, 5, 8)], [1.0, 2.0, 3.0, 4.5])
            self.assertEqual(cell_curve[8]["detected_after_onset"], 4)
            self.assertEqual(cell_curve[20]["detected_after_onset"], 0)  # 6 s clips cannot hold 20 samples
            # Every alarming negative needs its whole track masked: 12 cells of 240.
            self.assertEqual([(c["cells"], c["grid_cells"]) for c in model["mask_cost"]], [(12, 240)] * 4)
            report = e.markdown(result)
            for text in ("Та же ячейка, M подряд", "Цена маски", "12 / 240", "не алгоритм Bosch", "Задержка при общей настройке"):
                self.assertIn(text, report)
            # Onset rejected for a negative clip, an unknown clip, or a time outside the clip.
            for bad in ("negative_0.avi = 1", "nobody.avi = 1", "positive_1.avi = 60"):
                onsets.write_text(bad + "\n", encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(e.EvaluationError):
                    e.evaluate(manifest, folders, onsets=onsets)
            # "none" keeps the label, measures no delay for that clip and leaves a note.
            onsets.write_text("positive_0.avi = none\n", encoding="utf-8")
            noted = e.evaluate(manifest, folders, onsets=onsets)
            self.assertTrue(any("positive_0" in w for w in noted["warnings"]))
            self.assertEqual(noted["models"]["A"]["test"]["onset_clips"], 0)

    def test_logs_without_frame_size_report_grid_as_not_measured(self):
        with tempfile.TemporaryDirectory() as td:
            manifest, folders = fixture(Path(td))
            result = e.evaluate(manifest, folders)
            self.assertFalse(result["config"]["grid"]["available"])
            self.assertIsNone(result["models"]["A"]["same_cell_verification_curve"])
            self.assertIsNone(result["models"]["A"]["mask_cost"])
            self.assertEqual(result["models"]["A"]["test"]["delay_status"], "не измерено")
            self.assertIn("в логах нет размера кадра", e.markdown(result))

    def test_stdlib_cli_writes_both_reports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest, folders = fixture(root)
            run = subprocess.run([sys.executable, "-I", str(Path(e.__file__).resolve()),
                                  "--manifest", str(manifest), "--logs", f"A={folders['A']}",
                                  "--logs", f"B={folders['B']}", "--out", str(root / "report")],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = (root / "report/results.md").read_text(encoding="utf-8")
            self.assertIn("не измерено", report)
            self.assertIn("белый дым", report)
            self.assertIn("Индивидуальная calibration", report)
            self.assertIn("M подряд", report)
            self.assertTrue((root / "report/results.json").is_file())
            self.assertTrue((root / "report/split_manifest.csv").is_file())


if __name__ == "__main__":
    unittest.main()
