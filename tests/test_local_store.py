import hashlib
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from src.library import PhotoIndex
from src.local_store import check_pending, index_path, read_index, save_index, scan_folder


class TestLocalStore(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.library = self.root / "library"
        self.library.mkdir()
        self.photo = self.library / "test.jpg"
        self.photo.write_bytes(b"sample")
        self.path = self.root / "index.npz"
        self.key = hashlib.sha256(b"sample").digest()
        self.rows = [{"image_path": str(self.photo), "class_counts": {"dog": 1}}]
        self.index = PhotoIndex(("five",), (self.key,), torch.randn(1, 5, 512))

    def save(self):
        save_index(self.path, ("detector",), [self.key], self.rows, self.index)

    def test_restore_exact_data_with_no_stored_path(self):
        self.save()
        rows, index = read_index(self.path, ("detector",), ("five",))
        self.assertEqual(rows, {self.key: {"class_counts": {"dog": 1}}})
        self.assertEqual(index.keys, (self.key,))
        self.assertTrue(torch.equal(index.vectors, self.index.vectors))
        self.assertNotEqual(index_path(self.library), index_path(self.root))

    def test_invalidate_only_changed_model(self):
        self.save()
        rows, index = read_index(self.path, ("different",), ("five",))
        self.assertFalse(rows)
        self.assertEqual(index.keys, (self.key,))
        rows, index = read_index(self.path, ("detector",), ("different",))
        self.assertIn(self.key, rows)
        self.assertIsNone(index.vectors)

    def test_failed_replace_preserves_saved_index(self):
        self.save()
        before = self.path.read_bytes()
        with patch("src.local_store.os.replace", side_effect=OSError), self.assertRaises(OSError):
            self.save()
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(set(self.root.iterdir()), {self.library, self.path})

    def test_corrupt_file_and_missing_folder(self):
        self.path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "unreadable"):
            read_index(self.path, (), ())
        with self.assertRaises(FileNotFoundError):
            scan_folder(self.root / "unavailable", Mock())
        self.assertEqual(self.path.read_bytes(), b"damaged")

    def test_recursive_scan_rename_and_edit_before_search(self):
        nested = self.library / "subfolder"
        nested.mkdir()
        moved = self.photo.rename(nested / "renamed.JPG")
        (nested / "ignore.txt").write_text("ignored")
        entries = scan_folder(self.library, lambda *_: nullcontext(Mock()))
        self.assertEqual(entries, [(self.key, str(moved))])
        rows = [{"image_path": str(moved)}]
        check_pending(self.library, [self.key], rows, PhotoIndex(()))
        moved.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            check_pending(self.library, [self.key], rows, PhotoIndex(()))
