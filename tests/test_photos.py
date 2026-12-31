import io
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from PIL import Image

from src.evidence import match_notice
from src.exports import original_photos
from src.inference import YOLOv11Inference
from src.local_store import scan_folder
from src.photos import open_photo


class TestPhotos(unittest.TestCase):
    def test_mixed_folder_and_heif_originals(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            (folder / "movie.MOV").write_bytes(b"skip")
            (folder / "clip.mp4").write_bytes(b"skip")
            photo = folder / "phone.HEIC"
            Image.new("RGB", (80, 120), "blue").save(photo, format="HEIF")
            data = photo.read_bytes()
            (folder / "copy.heif").write_bytes(data)
            entries = scan_folder(folder, lambda *_: nullcontext(Mock()))
            self.assertEqual({Path(p).name for _, p in entries}, {"phone.HEIC", "copy.heif"})
            self.assertEqual(open_photo(io.BytesIO(data)).size, (80, 120))
            detector = YOLOv11Inference.__new__(YOLOv11Inference)
            detector.model, detector.conf, detector.device = Mock(), 0.65, "cpu"
            detector.model.predict.return_value = []
            row = detector.analyze_image(photo)
            self.assertEqual(row["image_path"], str(photo))
            self.assertEqual(detector.model.predict.call_args.kwargs["source"].mode, "RGB")
            self.assertEqual(original_photos([photo], folder, True), data)

    def test_color_is_checked_inside_box_only(self):
        preview = Image.new("RGB", (100, 50), "blue")
        preview.paste("red", (0, 0, 50, 50))
        load = Mock(return_value=(preview, (200, 100)))
        row = {"class_counts": {"bus": 1}, "image_path": "bus.jpg",
               "detections": [{"class": "bus", "coord": [0, 0, 100, 100]}]}
        self.assertIn("closest", match_notice([row], {"dog": None}, load))
        load.assert_not_called()
        self.assertIn("blue bus", match_notice([row], {"bus": "blue"}, load))
        self.assertEqual(match_notice([row], {"bus": "red"}, load), "")
        load.reset_mock()
        match_notice([row] * 10, {"bus": "blue"}, load)
        self.assertEqual(load.call_count, 5)
