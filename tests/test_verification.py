import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from PIL import Image

from evaluation.agreement import GALLERY, choose
from src.verification import CLIP_CUTOFF, VLM_CUTOFF, agreement, check_first, verdict_message


class TestAgreement(unittest.TestCase):
    def test_frozen_boundaries_and_nonfinite_scores(self):
        self.assertEqual(agreement(CLIP_CUTOFF, VLM_CUTOFF), "strong")
        self.assertEqual(agreement(CLIP_CUTOFF - .01, VLM_CUTOFF), "possible")
        self.assertEqual(agreement(CLIP_CUTOFF, VLM_CUTOFF - .01), "possible")
        self.assertEqual(agreement(CLIP_CUTOFF - .01, VLM_CUTOFF - .01), "unclear")
        for invalid in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                agreement(invalid, 0)
            with self.assertRaises(ValueError):
                agreement(.3, invalid)

    def test_conflicting_detection_and_disabled_states(self):
        self.assertIn("Possible", verdict_message("strong", conflict=True))
        self.assertIn("Strong", verdict_message("strong"))
        self.assertIn("first photo", verdict_message("unclear"))
        self.assertIn("unavailable", verdict_message("unavailable"))
        self.assertEqual(verdict_message(""), "")

    def test_check_uses_original_bytes_and_does_not_edit_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            photo = root / "first.png"
            Image.new("RGBA", (1100, 100), "blue").save(photo)
            key = hashlib.sha256(photo.read_bytes()).digest()
            row = {"image_path": str(photo), "_clip_score": .4}
            original = row.copy()
            load = Mock()
            load.return_value.score.return_value = [0.2]
            query = "a blue wall without people"
            self.assertEqual(check_first(query, row, root, key, load), "strong")
            text, images = load.return_value.score.call_args.args
            self.assertEqual(text, query)
            self.assertEqual((images[0].size, images[0].mode), ((1100, 100), "RGB"))
            self.assertEqual(row, original)
            with self.assertRaises(ValueError):
                check_first(query, row, root / "different", key, load)
            photo.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_first(query, row, root, key, load)
            load.assert_called_once()

    def test_leave_one_out_masks_source_and_preserves_ties(self):
        scores = [0.2] * len(GALLERY)
        scores[3] = .4
        self.assertEqual(choose(scores, 103, False), (103, 1))
        self.assertEqual(choose(scores, 103, True), (100, None))
        self.assertEqual(choose(scores, 100, False), (103, 2))
        with self.assertRaises(ValueError):
            choose(scores, 99, False)
