import unittest
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import torch

from src.library import PhotoIndex, detect_changes, prepare_uploads


def progress_bar(label, count):
    return nullcontext(Mock())


class TestIncrementalLibrary(unittest.TestCase):
    def test_visual_search_reuses_reference_and_preserves_duplicate_order(self):
        vectors = torch.zeros(2, 5, 2)
        vectors[:, 0] = torch.eye(2)
        vectors[:, 1:] = 1
        index = PhotoIndex((), ("a", "b"), vectors)
        encode = Mock(return_value=torch.tensor([0.6, 0.8]))
        self.assertEqual(index.similar(["b", "a", "b"], "a", encode), [0., 1., 0.])
        encode.assert_not_called()
        scores = index.similar(["b", "a", "b"], "outside", encode)
        torch.testing.assert_close(torch.tensor(scores), torch.tensor([0.8, 0.6, 0.8]))
        encode.assert_called_once_with()
        self.assertEqual(index.keys, ("a", "b"))

    def test_rename_duplicate_and_same_name_edit(self):
        files = []
        for name, content in [("a.jpg", b"one"), ("copy.jpg", b"one"), ("a.jpg", b"two")]:
            upload = BytesIO(content)
            upload.name = name
            files.append(upload)
        with TemporaryDirectory() as tmp:
            entries = prepare_uploads(files, Path(tmp), Mock())
            factory = Mock()
            factory.return_value.analyze_image.side_effect = [{"total_obj": 1}, {"total_obj": 2}]
            keys, rows, calls = detect_changes(entries, {}, factory, progress_bar)
            self.assertEqual(calls, 2)
            self.assertEqual([r["total_obj"] for r in rows], [1, 1, 2])
            self.assertEqual([r["image_path"] for r in rows], [p for _, p in entries])
            renamed = [(keys[0], "renamed.jpg")]
            _, reused, calls = detect_changes(renamed, dict(zip(keys, rows)), factory, progress_bar)
            factory.assert_called_once()
            self.assertEqual(calls, 0)
            self.assertEqual(reused[0]["image_path"], "renamed.jpg")
            self.assertNotEqual(rows[0]["image_path"], "renamed.jpg")

    def test_skipped_file_does_not_shift_other_keys(self):
        factory = Mock()
        factory.return_value.analyze_image.side_effect = [ValueError, {"total_obj": 2}]
        with self.assertLogs(level="ERROR"):
            keys, rows, _ = detect_changes([("bad", "a"), ("ok", "b")], {}, factory, progress_bar)
        self.assertEqual(keys, ["ok"])
        self.assertEqual(rows[0]["image_path"], "b")

    def test_reorder_remove_append_and_expand_duplicates(self):
        first = torch.tensor([1., 2., 3.]).view(3, 1, 1).expand(3, 5, 1)
        original = PhotoIndex(("model",), ("a", "b", "c"), first)
        model = Mock()
        model.encode_images.return_value = torch.full((1, 5, 1), 4.)
        model.search.side_effect = lambda vectors, query: vectors[:, 0, 0].tolist()
        keys = ["c", "d", "a", "d"]
        rows = [{"image_path": key} for key in keys]
        index = original.retain(keys, original.settings).extend(keys, rows, model, progress_bar)
        self.assertEqual(index.keys, ("a", "c", "d"))
        self.assertEqual(index.search(keys, model, "dog"), [3., 4., 1., 4.])
        self.assertIs(index.extend(keys, rows, model, progress_bar), index)
        self.assertEqual(model.encode_images.call_args.args[0], ["d"])
        model.encode_images.assert_called_once()
        self.assertEqual(original.keys, ("a", "b", "c"))

    def test_empty_selection_incompatible_model_and_legacy_shape(self):
        index = PhotoIndex(("one",), ("a",), torch.zeros(1, 5, 2))
        self.assertIsNone(index.retain([], index.settings).vectors)
        self.assertIsNone(index.retain(["a"], ("two",)).vectors)
        old = PhotoIndex(("one",), ("a",), torch.zeros(1, 6, 2))
        self.assertIsNone(old.retain(["a"], old.settings).vectors)
