import logging
from collections import Counter
from pathlib import Path

import torch
from ultralytics import YOLO

from src.config import load_config


class YOLOv11Inference:
    def __init__(self, model_name, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = YOLO(model_name)
        self.model.to(device)
        config = load_config()
        self.conf = config["model"]["conf_threshold"]
        self.valid_ext = config["data"]["img_ext"]

    def analyze_image(self, image_path):
        results = self.model.predict(source=image_path, conf=self.conf, device=self.device)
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

    def analyze_dir(self, dir_path):
        data = []
        for extension in self.valid_ext:
            for path in Path(dir_path).glob(f"*{extension}"):
                try:
                    data.append(self.analyze_image(path))
                except Exception:
                    logging.exception("Could not analyze %s", path.name)
        return data
