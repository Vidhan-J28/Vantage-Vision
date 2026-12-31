from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from evaluation.mismatch import (
    KINDS, SPLITS, check_parts, evaluate_case, load_cases, score_stats, split_query,
)
from evaluation.mismatch_report import calibrate, metrics


class TestMismatch(unittest.TestCase):
    def test_disjoint_galleries_and_balanced_query_families(self):
        cases = load_cases()
        self.assertEqual(len(cases), 200)
        self.assertEqual(len({c["query"] for c in cases}), 200)
        self.assertTrue(set(SPLITS["calibration"]).isdisjoint(SPLITS["evaluation"]))
        for split, gallery in SPLITS.items():
            group = [c for c in cases if c["split"] == split]
            self.assertEqual(Counter(c["kind"] for c in group), {k: 25 for k in KINDS})
            self.assertEqual(Counter(c["family"] for c in group), {i: 4 for i in gallery})

    def test_invalid_manifest_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.psv"
            path.write_text("row|subject|present|partial|hard|absent\n0|a|b|c|d|e\n")
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_calibration_excludes_evaluation_and_keeps_threshold_ties(self):
        rows = [dict(kind=kind, split="calibration", top=score) for kind, score in
                [("present", .3), ("present", .3), ("hard", .3), ("absent", .1)]]
        name, threshold = calibrate(rows, ("top",))
        self.assertEqual((name, threshold), ("top", .3))
        summary = metrics(rows, lambda r: r[name] < threshold)
        self.assertEqual((summary["far"], summary["frr"]), (.5, 0))
        self.assertAlmostEqual(summary["precision"], 2/3)
        self.assertEqual(summary["recall"], 1)
        rows[0]["split"] = "evaluation"
        with self.assertRaises(ValueError):
            calibrate(rows)

    def test_clauses_must_agree_on_one_shortlisted_photo(self):
        parts = split_query("a cyclist jumping above a wooden beam")
        self.assertEqual(parts, ("a cyclist jumping", "above a wooden beam"))
        self.assertEqual(split_query("a blue bus"), ())
        model = Mock()
        model.search.side_effect = [[.9, .2] + [0.] * 8, [.1, .9] + [0.] * 8]
        scores = [.95] * 11
        value = check_parts(model, torch.arange(11), scores, list(reversed(range(11))), parts)
        self.assertEqual(value, .2)
        for call in model.search.call_args_list:
            self.assertEqual(call.args[0].tolist(), list(range(10, 0, -1)))

    def test_negative_has_no_source_and_scores_only_its_gallery(self):
        model = Mock()
        model.search.return_value = [0.3] * 25
        rows = [dict(id=i, class_counts={}) for i in range(50)]
        case = dict(split="evaluation", family=25, kind="hard", query="a blue bus")
        result = evaluate_case(case, model, list(range(50)), rows, ["bus"])
        model.search.assert_called_once_with(list(range(25, 50)), "a blue bus")
        self.assertIsNone(result["rank"])
        self.assertEqual(result["first"], 25)
        self.assertTrue(result["notice"])
        self.assertEqual(result["z"], 0)
        self.assertEqual(result["margin"], 0)

    def test_count_preference_and_absent_detections(self):
        model = Mock()
        model.search.return_value = list(reversed(range(25)))
        rows = [dict(id=i, class_counts={}) for i in range(25)]
        case = dict(split="calibration", family=20, kind="present", query="two dogs")
        missing = evaluate_case(case, model, list(range(25)), rows, ["dog"])
        self.assertEqual((missing["notice"], missing["rank"]), ("count", 21))
        rows[20]["class_counts"]["dog"] = 2
        found = evaluate_case(case, model, list(range(25)), rows, ["dog"])
        self.assertEqual((found["notice"], found["rank"]), ("", 1))
        self.assertEqual(score_stats(model.search.return_value)["top5"], 22)
