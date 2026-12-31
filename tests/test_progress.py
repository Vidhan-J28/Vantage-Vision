import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import torch
from PIL import Image

from src.clip_search import CLIPEmbedder
from src.inference import YOLOv11Inference
from src.progress import photo_progress


class TestProgress(unittest.TestCase):
    @patch("src.progress.st.progress")
    def test_eta_excludes_warmup_and_clears_on_error(self, create):
        with patch("src.progress.perf_counter", side_effect=[0, 5, 6, 6.1]):
            with self.assertRaises(RuntimeError), photo_progress("Checking", 62) as update:
                update(1, 62)
                update(2, 62)
                update(3, 62)
                raise RuntimeError
        bar = create.return_value
        self.assertEqual(bar.progress.call_count, 2)
        self.assertIn("About 1m 0s left", bar.progress.call_args.kwargs["text"])
        bar.empty.assert_called_once()

    def test_clip_reports_final_partial_batch(self):
        embedder = CLIPEmbedder.__new__(CLIPEmbedder)
        embedder.device = "cpu"
        embedder.preprocess = lambda image: torch.ones(3)
        embedder.model = Mock()
        embedder.model.encode_image.side_effect = lambda batch: batch
        progress = Mock()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            Image.new("RGB", (16, 16)).save(path)
            index = embedder.encode_images([path] * 5, progress=progress)
        self.assertEqual(index.shape, (5, 5, 3))
        self.assertEqual(progress.call_args_list, [call(4, 5), call(5, 5)])

    def test_detection_counts_skipped_files(self):
        detector = YOLOv11Inference.__new__(YOLOv11Inference)
        detector.valid_ext = [".jpg"]
        detector.analyze_image = Mock(side_effect=[ValueError, "ok"])
        progress = Mock()
        with TemporaryDirectory() as tmp, self.assertLogs(level="ERROR"):
            for name in ("a.jpg", "b.jpg"):
                (Path(tmp) / name).touch()
            self.assertEqual(detector.analyze_dir(tmp, progress=progress), ["ok"])
        self.assertEqual(progress.call_args_list, [call(1, 2), call(2, 2)])
