"""Small integrity tests; no network, datasets or GPU required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import train_ablation as m


class IntegrityTests(unittest.TestCase):
    def test_bad_labels_never_become_background(self):
        self.assertEqual(m.parse_labels("\n "), [])
        self.assertEqual(m.parse_labels("0 .5 .5 .2 .3")[0][0], 0)
        for label in ["2 .5 .5 .2 .2", "0 .5 .5 0 .2", "0 nan .5 .2 .2", "not json", "0 .5 .5 .2"]:
            with self.subTest(label=label), self.assertRaises(ValueError):
                m.parse_labels(label)

    def test_zero_size_box_is_returned_only_on_request(self):
        rows = m.parse_labels("0 .6 .5 0 0\n1 .5 .5 .2 .2", allow_bad_geometry=True)
        self.assertEqual([m.bad_geometry(r) for r in rows], [True, False])
        self.assertTrue(m.bad_geometry([0, .5, .5, 1.2, .2]))
        for label in ["2 .5 .5 0 0", "0 nan .5 0 0", "0 .5 .5 0"]:
            with self.subTest(label=label), self.assertRaises(ValueError):
                m.parse_labels(label, allow_bad_geometry=True)

    def test_inventory_drops_bad_geometry_and_unlabelled_images(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "train"
            (base / "images").mkdir(parents=True)
            (base / "labels").mkdir()
            samples = [("AoF00001", "1 .5 .5 .2 .2"), ("WEB00002", "0 .6 .5 0 0"), ("WEB00003", None),
                       ("WEB00004", ""), ("PublicDataset00005", "")]
            for name, label in samples:
                (base / "images" / f"{name}.jpg").write_bytes(name.encode())
                if label is not None:
                    (base / "labels" / f"{name}.txt").write_text(label)
            with patch.object(m, "EXPECTED", {"fire": 1, "smoke": 1, "both": 0, "negative": 3}), \
                    patch.object(m, "COUNT_TOLERANCE", 0.5):
                records, audit = m.dfire_inventory(td)
            self.assertEqual(sorted(r["original_name"] for r in records), ["AoF00001.jpg", "WEB00004.jpg"])
            self.assertEqual(audit["bad_geometry_images"], ["WEB00002.jpg"])
            self.assertEqual(audit["unlabelled_images"], ["WEB00003.jpg"])
            self.assertEqual((audit["excluded_public"], audit["matches_published_counts"]), (1, False))

    def test_pick_skips_exact_duplicates(self):
        import random
        with tempfile.TemporaryDirectory() as td:
            rows = []
            for i, content in enumerate([b"a", b"a", b"b", b"c"]):
                path = Path(td) / f"WEB{i:05d}.jpg"
                path.write_bytes(content)
                rows.append(dict(path=str(path), original_name=path.name))
            seen = {m.sha(rows[3]["path"])}  # "c" is already used, for example by validation
            chosen = m.pick(rows, 4, random.Random(42), seen)
            self.assertEqual(len(chosen), 2)
            self.assertEqual(len({r["sha256"] for r in chosen}), 2)
            self.assertEqual(len(m.pick(rows, 1, random.Random(42), set())), 1)

    def test_epoch_end_without_a_new_epoch_is_not_counted(self):
        # Real sequence from Ultralytics 8.4.236 with epochs=3: start, end, start, end, start, end, end.
        # The extra end follows the final validation; its epoch index is a new one, so indices do not help.
        gate, counted = m.EpochGate(), 0
        for event in ("start", "end", "start", "end", "start", "end", "end"):
            if event == "start":
                gate.start()
            else:
                counted += gate.end()
        self.assertEqual(counted, 3)
        self.assertFalse(m.EpochGate().end())  # an end before any epoch is not an epoch

    def test_time_plan_uses_slower_pilot_and_reserve(self):
        self.assertEqual(m.paired_epochs([60, 120], 2220, 20), 10)
        self.assertLess(m.paired_epochs([120, 120], 600, 20), 2)
        self.assertEqual(m.paired_epochs([120, 120], 3840, 40, gpu_count=1), 10)
        self.assertEqual(m.paired_epochs([120, 120], 3840, 40, gpu_count=2), 20)

    def test_device_groups(self):
        self.assertEqual(m.device_groups(1), [[(0, "A")], [(0, "B")]])
        self.assertEqual(m.device_groups(2), [[(0, "A"), (1, "B")]])
        with self.assertRaises(RuntimeError):
            m.device_groups(0)

    def test_inventory_excludes_public_and_refuses_renamed_source(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "train"
            (base / "images").mkdir(parents=True)
            (base / "labels").mkdir()
            samples = [("AoF00001", "1 .5 .5 .2 .2"), ("WEB00002", "0 .5 .5 .2 .2"), ("PublicDataset00003", "")]
            for name, label in samples:
                (base / "images" / f"{name}.jpg").write_bytes(b"not decoded in inventory")
                (base / "labels" / f"{name}.txt").write_text(label)
            # Real totals must reject a partial/renamed Kaggle mirror.
            with self.assertRaisesRegex(ValueError, "provenance"):
                m.dfire_inventory(td)
            (base / "images" / "renamed.jpg").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Unrecognised"):
                m.dfire_inventory(td)

    def test_timeout_marks_no_success_and_terminates_both_workers(self):
        from types import SimpleNamespace
        class FakeProcess:
            returncode = None
            def poll(self): return self.returncode
            def terminate(self): self.returncode = -15
            def wait(self, timeout=None): return self.returncode
        with tempfile.TemporaryDirectory() as td:
            procs = [FakeProcess(), FakeProcess()]
            args = SimpleNamespace(imgsz=416, batch=16, seed=42)
            with patch.object(m.subprocess, "Popen", side_effect=procs), \
                    patch.object(m.time, "monotonic", side_effect=[0, 1]), self.assertRaises(TimeoutError):
                m.run_pair(Path(td), args, "pilot", 1, Path("model.pt"), deadline=0.5)
            self.assertTrue(all(p.returncode == -15 for p in procs))

    def test_sequential_workers_use_gpu_zero_and_finish_in_order(self):
        from types import SimpleNamespace
        calls = []
        class Done:
            returncode = 0
            def poll(self): return 0
            def wait(self, timeout=None): return 0
        def launch(command, **kwargs):
            cfg = json.loads(Path(command[-1]).read_text())
            calls.append((cfg["variant"], kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
            m.write_json(Path(cfg["run"]) / "stats.json", {"variant": cfg["variant"]})
            return Done()
        with tempfile.TemporaryDirectory() as td, patch.object(m.subprocess, "Popen", side_effect=launch):
            result = m.run_pair(Path(td), SimpleNamespace(imgsz=416, batch=16, seed=42, gpu_count=1),
                                "pilot", 1, Path("model.pt"), float("inf"))
            self.assertEqual(calls, [("A", "0"), ("B", "0")])
            self.assertEqual([r["variant"] for r in result], ["A", "B"])

    def test_kernel_payload_matches_reviewed_source(self):
        import base64
        import hashlib
        import zlib
        import kernel_entry
        source = zlib.decompress(base64.b64decode(kernel_entry.TRAIN_B64))
        self.assertEqual(source, Path(m.__file__).read_bytes())
        self.assertEqual(hashlib.sha256(source).hexdigest(), kernel_entry.TRAIN_SHA256)
        self.assertEqual(kernel_entry.REQUIREMENTS, Path(m.__file__).with_name("requirements.txt").read_text())

    def test_kernel_finds_nested_kaggle_attachment(self):
        import kernel_entry
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "datasets" / "owner" / "smoke-fire-detection-yolo" / "2"
            (base / "data/train/images").mkdir(parents=True)
            (base / "data/train/labels").mkdir()
            (base / "data.yaml").write_text("names: [smoke, fire]")
            self.assertEqual(kernel_entry.find_dfire(td), base)


if __name__ == "__main__":
    unittest.main()
