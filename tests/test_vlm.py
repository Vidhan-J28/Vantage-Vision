from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from evaluation.mismatch import CONFIRMATION, load_cases
from src.vlm import answer_ids
from evaluation.vlm_benchmark import measure, report, shortlist, verify
from evaluation.vlm_report import decision


class TestVLM(unittest.TestCase):
    def setUp(self):
        self.row = dict(split="evaluation", first=26, query="a man bowling",
                        top10="26 25 28 27 29 30 31 32 33 34")

    def test_confirmation_gallery_has_new_queries_and_sources(self):
        path = Path(__file__).resolve().parents[1] / "evaluation" / "mismatch_confirmation.psv"
        extra = load_cases(path, CONFIRMATION)
        self.assertEqual(len(extra), 100)
        self.assertEqual({c["family"] for c in extra}, set(range(50, 75)))
        self.assertEqual(len({c["query"] for c in load_cases() + extra}), 300)

    def test_reject_invalid_candidate_lists(self):
        self.assertEqual(shortlist(self.row), [26, 25, 28])
        for bad in ("26 25", "26 25 28 27 29 30 31 32 33 0",
                    "26 25 28 27 29 30 31 32 33 33", "25 26 28 27 29 30 31 32 33 34"):
            with self.assertRaises(ValueError):
                shortlist(dict(self.row, top10=bad))

    def test_answer_token_contract(self):
        tokenizer = Mock()
        tokenizer.encode.side_effect = [[1], [2]]
        self.assertEqual(answer_ids(tokenizer), [1, 2])
        for ids in ([[1], [1]], [[1, 2], [3]]):
            tokenizer.encode.side_effect = ids
            with self.assertRaises(ValueError):
                answer_ids(tokenizer)

    @patch("builtins.print")
    def test_frozen_decisions_and_gallery_errors(self, _):
        rows = []
        for split in ("calibration", "evaluation", "confirmation"):
            for kind, score in (("present", 3), ("present", 2), ("hard", 0)):
                if split == "confirmation":
                    score += 10
                rows.append(dict(split=split, kind=kind, top=score, top5=score,
                                 margin=score, z=score, single=score, triple=score,
                                 ms1=10, ms3=20, peak1=None, peak3=None))
        report(rows)
        for key in ("single", "triple", "clip"):
            self.assertTrue(rows[5][key + "_warning"])
            self.assertFalse(rows[-1][key + "_warning"])
            self.assertIn("error", decision({"kind": "hard", key + "_warning": "False"}, key))
            self.assertNotIn("error", decision({"kind": "present", key + "_warning": "False"}, key))

    @patch("evaluation.vlm_benchmark.open_photo")
    def test_independent_measurements_keep_order_and_use_best_evidence(self, open_photo):
        verifier = Mock(device="cpu")
        verifier.score.side_effect = [[-4.0], [-3.9, 1.0, -1.0]]
        row = verify(self.row, verifier, list(range(50)))
        self.assertEqual([call.args[0] for call in open_photo.call_args_list], [26, 26, 25, 28])
        self.assertEqual((row["single"], row["triple"]), (-4.0, 1.0))
        self.assertEqual(row["first"], 26)
        self.assertIsNone(row["peak1"])
        self.assertEqual(verifier.score.call_args.args[0], self.row["query"])

    @patch("evaluation.vlm_benchmark.open_photo")
    def test_invalid_output_does_not_silently_accept(self, _):
        verifier = Mock(device="cpu")
        for scores in ([], [float("nan")], [float("inf")]):
            verifier.score.return_value = scores
            with self.assertRaises(ValueError):
                measure(verifier, "a dog", ["one.jpg"])
