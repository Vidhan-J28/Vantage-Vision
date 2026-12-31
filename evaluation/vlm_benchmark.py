"""Compare single and three-candidate verification without changing retrieval."""

import csv
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from ultralytics.utils import LOGGER

from evaluation.mismatch import (
    CONFIRMATION, GALLERIES, LOCAL, evaluate_case, load_cases, validation_photos,
)
from evaluation.mismatch_report import calibrate, metrics, read_results
from src.vlm import Verifier
from src.clip_search import CLIPEmbedder
from src.config import load_config
from src.inference import YOLOv11Inference, coco_labels
from src.photos import open_photo


def shortlist(row):
    ids = [int(x) for x in row["top10"].split()]
    if (len(ids) != 10 or len(set(ids)) != 10 or ids[0] != int(row["first"])
            or not set(ids).issubset(GALLERIES[row["split"]])):
        raise ValueError("Invalid candidate list. Rerun evaluation.mismatch.")
    return ids[:3]


def measure(verifier, query, paths):
    if verifier.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    photos = [open_photo(p).convert("RGB") for p in paths]
    scores = verifier.score(query, photos)
    # score returns CPU values, so all forward-pass work has completed.
    elapsed = 1000 * (perf_counter() - start)
    if len(scores) != len(paths) or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid verifier output")
    peak = torch.cuda.max_memory_allocated() if verifier.device == "cuda" else None
    return scores, elapsed, peak


def verify(row, verifier, paths):
    candidates = [paths[i] for i in shortlist(row)]
    single, ms1, peak1 = measure(verifier, row["query"], candidates[:1])
    triple, ms3, peak3 = measure(verifier, row["query"], candidates)
    return dict(**row, single=single[0], triple=max(triple),
                three_scores=" ".join(map(str, triple)),
                ms1=ms1, ms3=ms3, peak1=peak1, peak3=peak3)


def report(rows):
    calibration = [r for r in rows if r["split"] == "calibration"]
    feature, threshold = calibrate(calibration)
    for row in rows:
        row["clip_warning"] = row[feature] < threshold
    for split in GALLERIES:
        subset = [r for r in rows if r["split"] == split]
        print(split, "CLIP", metrics(subset, lambda r: r["clip_warning"]))
    for key, n in (("single", 1), ("triple", 3)):
        _, cutoff = calibrate(calibration, (key,))
        timings = sorted(r[f"ms{n}"] for r in rows)
        print(key, "cutoff", cutoff, "median ms", median(timings),
              "p95 ms", timings[math.ceil(.95 * len(rows)) - 1])
        if rows[0][f"peak{n}"] is not None:
            print("Peak allocated MiB", max(r[f"peak{n}"] for r in rows) / 2**20)
        for split in GALLERIES:
            subset = [r for r in rows if r["split"] == split]
            print(split, metrics(subset, lambda r: r[key] < cutoff))
        for row in rows:
            row[key + "_warning"] = row[key] < cutoff


def main():
    torch.set_num_threads(2)
    LOGGER.setLevel("ERROR")
    rows = read_results(LOCAL / "mismatch-results.csv")
    for row in rows:
        shortlist(row)
    cfg = load_config()
    with TemporaryDirectory() as tmp:
        paths = validation_photos(Path(tmp), GALLERIES)
        # Hold both warmed app models in memory during the entire verifier run.
        detector = YOLOv11Inference(cfg["model"]["yolo"])
        settings = cfg["clip"]
        clip = CLIPEmbedder(settings["model"], settings["pretrained"], settings["device"])
        confirm = load_cases(Path(__file__).with_name("mismatch_confirmation.psv"), CONFIRMATION)
        gallery = CONFIRMATION["confirmation"]
        metadata = {i: dict(detector.analyze_image(paths[i]), id=i) for i in gallery}
        # The first two galleries have persisted shortlists. Only encode the new photos.
        extra = clip.encode_images([paths[i] for i in gallery])
        vectors = torch.zeros(len(paths), *extra.shape[1:])
        vectors[gallery.start:gallery.stop] = extra
        print("Preparing confirmation candidates", flush=True)
        rows.extend(evaluate_case(c, clip, vectors, metadata, coco_labels()) for c in confirm)
        if clip.device == "cuda":
            torch.cuda.synchronize()
            print("App resident MiB", torch.cuda.memory_allocated() / 2**20, flush=True)
        start = perf_counter()
        verifier = Verifier(clip.device)
        if clip.device == "cuda":
            torch.cuda.synchronize()
            print("With verifier MiB", torch.cuda.memory_allocated() / 2**20, flush=True)
        print("Verifier load including checksum (s)", perf_counter() - start, flush=True)
        for count in (1, 3):
            measure(verifier, "a photograph of people", paths[:count])
        results = []
        for row in rows:
            results.append(verify(row, verifier, paths))
            if len(results) % 50 == 0:
                print("Checked", len(results), flush=True)
    report(results)
    with (LOCAL / "vlm-results.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
