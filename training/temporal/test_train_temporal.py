"""Tests for the temporal experiment: metrics and the one-switch property of the two arms.

No network, no dataset, no GPU. Needs numpy and torch (CPU).
Run from this folder:  python -m unittest test_train_temporal
"""
import json
from pathlib import Path
import tempfile
import unittest

import torch

import train_temporal as m


class MetricTests(unittest.TestCase):
    def test_average_precision_known_values(self):
        self.assertAlmostEqual(m.average_precision([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        # ranking: pos, neg, pos -> precision 1 at recall 0.5, 2/3 at recall 1
        self.assertAlmostEqual(m.average_precision([1, 0, 1], [0.9, 0.8, 0.7]), 0.5 * 1 + 0.5 * 2 / 3)

    def test_average_precision_treats_ties_as_one_group(self):
        # all scores equal: one group, precision = share of positives
        self.assertAlmostEqual(m.average_precision([1, 0, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_auroc_known_values_and_ties(self):
        self.assertAlmostEqual(m.auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(m.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(m.auroc([1, 0], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(m.auroc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]), 0.75)

    def test_confusion_counts(self):
        c = m.confusion([1, 1, 0, 0, 0], [0.9, 0.2, 0.8, 0.1, 0.5], 0.5)
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (1, 2, 1, 1))
        self.assertAlmostEqual(c["precision"], 1 / 3)
        self.assertAlmostEqual(c["recall"], 0.5)

    def test_threshold_is_chosen_for_best_f1(self):
        labels, scores = [1, 1, 1, 0, 0], [0.9, 0.8, 0.4, 0.5, 0.1]
        t = m.best_f1_threshold(labels, scores)
        self.assertEqual(t, 0.4)  # catching the third positive costs one false positive: F1 6/7 > 4/5
        self.assertAlmostEqual(m.confusion(labels, scores, t)["f1"], 6 / 7)


class SplitTests(unittest.TestCase):
    def test_split_reader_keeps_labelled_rows_and_honours_exclusions(self):
        rows = [dict(id=1, file_name="a", label=1, camera_id=0, view_id=2),
                dict(id=2, file_name="b", label=0, camera_id=0, view_id=2),
                dict(id=3, file_name="c", label=None, camera_id=0, view_id=2)]
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "metadata_train_split_0_by_camera.json").write_text(json.dumps(rows))
            self.assertEqual([r["file_name"] for r in m.read_split(td, "train", 0)], ["a", "b"])
            self.assertEqual([r["file_name"] for r in m.read_split(td, "train", 0, excluded=["a"])], ["b"])
            self.assertEqual(m.read_split(td, "train", 0)[0]["view"], "0-2")

    def test_shared_camera_view_is_refused(self):
        a, b, c = [dict(view="0-1")], [dict(view="0-2")], [dict(view="0-1")]
        with self.assertRaises(RuntimeError):
            m.check_no_view_overlap(a, b, c)
        self.assertEqual(m.check_no_view_overlap(a, b, [dict(view="1-0")]), [["0-1"], ["0-2"], ["1-0"]])


class ArmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = m.build_model("tiny", 16).eval()
        self.clips = torch.randint(0, 256, (2, 6, 64, 64, 3), dtype=torch.uint8)
        self.order = torch.tensor([3, 0, 5, 1, 4, 2])

    def test_frame_arm_judges_every_frame_alone(self):
        with torch.no_grad():
            straight = self.model(self.clips, carry_state=False)
            shuffled = self.model(self.clips[:, self.order], carry_state=False)
        # the same frame gets the same logit wherever it stands, so the clip mean cannot depend on order
        self.assertTrue(torch.allclose(straight[:, self.order], shuffled, atol=1e-5))
        self.assertTrue(torch.allclose(straight.mean(1), shuffled.mean(1), atol=1e-5))

    def test_gru_arm_depends_on_frame_order(self):
        with torch.no_grad():
            straight = self.model(self.clips, carry_state=True)
            shuffled = self.model(self.clips[:, self.order], carry_state=True)
        self.assertFalse(torch.allclose(straight[:, self.order], shuffled, atol=1e-5))

    def test_arms_agree_on_the_first_frame_and_share_all_parameters(self):
        with torch.no_grad():
            frame = self.model(self.clips, carry_state=False)
            gru = self.model(self.clips, carry_state=True)
        # frame 0 has no history in either arm; later frames differ only through the carried state
        self.assertTrue(torch.allclose(frame[:, 0], gru[:, 0], atol=1e-6))
        self.assertFalse(torch.allclose(frame[:, 1:], gru[:, 1:], atol=1e-5))

    def test_every_weight_receives_gradient_in_both_arms(self):
        # A zero state would switch off the recurrent weights in the frame arm (equal count, unequal capacity).
        for carry in (False, True):
            self.model.zero_grad()
            self.model(self.clips, carry_state=carry).mean().backward()
            dead = [name for name, p in self.model.named_parameters()
                    if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
            self.assertEqual(dead, [], f"carry_state={carry}")

    def test_streaming_step_matches_the_clip_forward(self):
        with torch.no_grad():
            expected = self.model(self.clips[:1], carry_state=True)
            state, logits = None, []
            for i in range(self.clips.shape[1]):
                feature = self.model.features(self.clips[0, i:i + 1])
                logit, state = self.model.step(feature, feature if state is None else state)
                logits.append(logit)
        self.assertTrue(torch.allclose(torch.stack(logits, 1), expected, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
