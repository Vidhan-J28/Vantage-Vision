"""Pool the first five results of six count queries with and without filtering."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ultralytics.utils import LOGGER

from evaluation.benchmark import load_split
from src.clip_search import CLIPEmbedder
from src.config import load_config
from src.hybrid import parse_rules
from src.inference import YOLOv11Inference


def main():
    folder = Path(".venv")
    cfg = load_config()
    torch.set_num_threads(2)
    LOGGER.setLevel("ERROR")
    detector = YOLOv11Inference(cfg["model"]["yolo"])
    with TemporaryDirectory() as tmp:
        paths, _ = load_split(folder / "flickr8k-validation.parquet", Path(tmp))
        counts = []
        for path in paths:
            counts.append(detector.analyze_image(path)["class_counts"])
            if len(counts) % 250 == 0:
                print("Analyzed", len(counts), flush=True)
        clip = cfg["clip"]
        model = CLIPEmbedder(clip["model"], clip["pretrained"], clip["device"])
        with np.load(folder / "five-view-validation.npz", allow_pickle=False) as data:
            index = torch.from_numpy(data["images"])
        if len(index) != len(paths):
            raise ValueError("Index and validation split differ")
        with (folder / "count-results.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["query", "label", "target", "mode", "rank", "row", "detected"])
            for label, plural in [("dog", "dogs"), ("person", "people")]:
                for number in ("one", "two", "three"):
                    query = f"exactly {number} {label if number == 'one' else plural}"
                    text, _, (rule,) = parse_rules(query, [label])
                    scores = model.search(index, text)
                    order = sorted(range(len(paths)), key=scores.__getitem__, reverse=True)
                    strict = [i for i in order if rule.matches(counts[i])]
                    for mode, rows in [("ordinary", order), ("strict", strict)]:
                        for rank, row in enumerate(rows[:5], 1):
                            writer.writerow([query, label, rule.amount, mode, rank, row,
                                             counts[row].get(label, 0)])
                            (folder / f"count-{row}.jpg").write_bytes(paths[row].read_bytes())
                    print(query, len(strict), "eligible", flush=True)


if __name__ == "__main__":
    main()
