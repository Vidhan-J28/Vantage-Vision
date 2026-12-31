import io
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from src.exports import original_photos, result_json


class TestExports(unittest.TestCase):
    def test_preserves_original_bytes_and_duplicate_names_in_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = [root / "3_beach_day.jpg", root / "0_beach_day.jpg"]
            paths[0].write_bytes(b"first")
            paths[1].write_bytes(b"second")
            self.assertEqual(original_photos(paths[:1], root, False), b"first")
            with zipfile.ZipFile(io.BytesIO(original_photos(paths, root, False))) as archive:
                self.assertEqual(archive.namelist(), ["0001_beach_day.jpg", "0002_beach_day.jpg"])
                self.assertEqual([archive.read(n) for n in archive.namelist()], [b"first", b"second"])

    def test_json_keeps_scores_without_parent_paths(self):
        rows = [{"image_path": "private/sub/5_IMG_42.jpg", "_clip_score": 0.25}]
        self.assertEqual(json.loads(result_json(rows, False)),
                         [{"image_path": "IMG_42.jpg", "_clip_score": 0.25}])
        self.assertEqual(json.loads(result_json(rows, True))[0]["image_path"], "5_IMG_42.jpg")
        self.assertEqual(rows[0]["image_path"], "private/sub/5_IMG_42.jpg")

    def test_download_rejects_files_outside_active_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            outside = root / "outside.jpg"
            outside.write_bytes(b"unrelated")
            with self.assertRaises(ValueError):
                original_photos([outside], root / "library", True)
