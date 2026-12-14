import json
import tempfile
import unittest
from pathlib import Path

import check_ablation_pairs as cap


def make_arm(folder, *, epochs=2, batch=4, steps=6, rows=None, status="complete", lr="0.01", onnx=b"model"):
    (folder / "weights").mkdir(parents=True)
    (folder / "weights" / "last.onnx").write_bytes(onnx)
    recorded = cap.sha256(folder / "weights" / "last.onnx")
    (folder / "stats.json").write_text(json.dumps({
        "status": status, "batches": steps, "optimizer_steps": steps, "initial_checkpoint_sha256": "a" * 64,
        "config": {"epochs": epochs, "batch": batch, "seed": 1}, "exports": {"last": {"sha256": recorded}}}), encoding="utf-8")
    rows = list(range(1, epochs + 1)) if rows is None else rows
    (folder / "results.csv").write_text("epoch,loss\n" + "".join(f"{r},0.1\n" for r in rows), encoding="utf-8")
    (folder / "args.yaml").write_text(f"data: {folder}\nname: {folder.name}\nsave_dir: {folder}\nlr0: {lr}\n", encoding="utf-8")


def make_seed(root, **b_overrides):
    seed = root / "ablation_s1"
    seed.mkdir(parents=True)
    (seed / "data_manifest.json").write_text(json.dumps({"counts": {"train": 10}}), encoding="utf-8")   # ceil(10/4) = 3 steps per epoch
    make_arm(seed / "main" / "A")
    make_arm(seed / "main" / "B", **b_overrides)
    return seed


class CheckAblationPairs(unittest.TestCase):
    def run_seed(self, **b_overrides):
        with tempfile.TemporaryDirectory() as tmp:
            return cap.check_seed(make_seed(Path(tmp), **b_overrides))

    def test_matched_pair_passes(self):
        self.assertEqual(self.run_seed()["problems"], [])

    def test_wrong_step_count_fails_even_when_both_arms_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = make_seed(Path(tmp), steps=5)
            stats = seed / "main" / "A" / "stats.json"
            data = json.loads(stats.read_text(encoding="utf-8"))
            data["batches"] = data["optimizer_steps"] = 5
            stats.write_text(json.dumps(data), encoding="utf-8")
            self.assertFalse(cap.check_seed(seed)["matched_training"])

    def test_missing_numbers_fail(self):
        self.assertFalse(self.run_seed(steps=None)["matched_training"])

    def test_non_consecutive_epochs_fail(self):
        self.assertFalse(self.run_seed(rows=[1, 1])["matched_training"])

    def test_extra_epoch_row_fails(self):
        self.assertFalse(self.run_seed(rows=[1, 2, 3])["matched_training"])

    def test_different_hyperparameter_fails(self):
        self.assertFalse(self.run_seed(lr="0.02")["matched_training"])

    def test_incomplete_status_fails(self):
        self.assertFalse(self.run_seed(status="failed")["matched_training"])

    def test_onnx_changed_after_export_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = make_seed(Path(tmp))
            (seed / "main" / "B" / "weights" / "last.onnx").write_bytes(b"other")
            self.assertFalse(cap.check_seed(seed)["matched_training"])


if __name__ == "__main__":
    unittest.main()
