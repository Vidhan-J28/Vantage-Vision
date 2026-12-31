import logging
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT

from src.config import load_config
from src.photos import PHOTO_TYPES, open_photo


@lru_cache(maxsize=1)
def coco_labels():
    """Include supported objects even when none were detected in this library."""
    path = ROOT / "cfg" / "datasets" / "coco.yaml"
    if not path.is_file():
        return frozenset()
    return frozenset(yaml.safe_load(path.read_text(encoding="utf-8"))["names"].values())


class YOLOv11Inference:
    def __init__(self, model_name, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = YOLO(model_name)
        self.model.to(device)
        config = load_config()
        self.conf = config["model"]["conf_threshold"]

    def analyze_image(self, image_path):
        source = image_path
        if Path(image_path).suffix.lower() in {".heic", ".heif"}:
            source = open_photo(image_path).convert("RGB")
        results = self.model.predict(source=source, conf=self.conf, device=self.device)
        detections = []
        for result in results:
            for box in result.boxes:
                detections.append(
                    {
                        "class": result.names[int(box.cls)],
                        "confidence": float(box.conf),
                        "coord": box.xyxy[0].tolist(),
                    }
                )

        counts = Counter(det["class"] for det in detections)
        for det in detections:
            det["count"] = counts[det["class"]]
        return {
            "image_path": str(image_path),
            "detections": detections,
            "total_obj": len(detections),
            "unique_classes": list(counts),
            "class_counts": dict(counts),
        }

    def analyze_dir(self, dir_path, *, progress=None):
        data = []
        paths = [path for path in Path(dir_path).iterdir()
                 if path.suffix.lower() in PHOTO_TYPES and path.is_file()]
        for done, path in enumerate(paths, 1):
            try:
                data.append(self.analyze_image(path))
            except Exception:
                logging.exception("Could not analyze %s", path.name)
            if progress:
                progress(done, len(paths))
        return data
