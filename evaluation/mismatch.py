"""Evaluate description mismatch on two disjoint, visually reviewed validation galleries."""

import csv
import hashlib
import re
from pathlib import Path
from statistics import mean, median, pstdev
from tempfile import TemporaryDirectory
from time import perf_counter

import pyarrow.parquet as pq
import torch
from ultralytics.utils import LOGGER

from src.clip_search import CLIPEmbedder
from src.config import load_config
from src.evidence import match_notice
from src.hybrid import parse_rules, prioritize_counts, requested_objects
from src.inference import YOLOv11Inference, coco_labels
from src.photos import open_photo


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".venv"
VALIDATION = LOCAL / "flickr8k-validation.parquet"
VALIDATION_SHA = "2470e49d96fb37e19c8a1d29056623c84ed41c3760a12747e120695aa0c44ad4"
SPLITS = {"calibration": range(25), "evaluation": range(25, 50)}
CONFIRMATION = {"confirmation": range(50, 75)}
GALLERIES = {**SPLITS, **CONFIRMATION}
KINDS = ("present", "absent", "partial", "hard")


def load_cases(path=Path(__file__).with_name("mismatch_queries.psv"), splits=SPLITS):
    with path.open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="|"))
    ids = [i for gallery in splits.values() for i in gallery]
    if [int(r["row"]) for r in rows] != ids:
        raise ValueError("Expected one ordered prompt family per validation row")
    by_id = dict(zip(ids, rows, strict=True))
    cases = []
    for split, gallery in splits.items():
        for i in gallery:
            row = by_id[i]
            if None in row or any(not (row.get(k) or "").strip() for k in ("subject", *KINDS)):
                raise ValueError(f"Malformed prompt family {i}")
            for kind in KINDS:
                query = row[kind] if kind == "absent" else f'{row["subject"]} {row[kind]}'
                cases.append(dict(split=split, family=i, kind=kind, query=query))
    if len({c["query"].casefold() for c in cases}) != len(cases):
        raise ValueError("Duplicate mismatch query")
    return cases


def validation_photos(folder, splits=SPLITS):
    # Row numbers are meaningful only for this frozen validation file.
    with VALIDATION.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != VALIDATION_SHA:
            raise ValueError("Expected the pinned Flickr8k validation parquet")
    count = sum(map(len, splits.values()))
    rows = pq.ParquetFile(VALIDATION).iter_batches(batch_size=count, columns=["image"])
    paths = []
    seen = set()
    for i, row in enumerate(next(rows).to_pylist()):
        data = row["image"]["bytes"]
        key = hashlib.sha256(data).digest()
        if key in seen:
            raise ValueError("Duplicate photo in mismatch galleries")
        seen.add(key)
        path = folder / f"{i}.jpg"
        path.write_bytes(data)
        paths.append(path)
    return paths


def score_stats(scores):
    ordered = sorted(scores, reverse=True)
    spread = pstdev(scores)
    return dict(top=ordered[0], top5=mean(ordered[:5]), average=mean(scores),
                margin=ordered[0] - ordered[1],
                z=(ordered[0] - mean(scores)) / spread if spread else 0.0)


def preview(path):
    image = open_photo(path)
    return image, image.size


def split_query(text):
    """Experimental two-part check using the text alone, never annotated boundaries."""
    for match in re.finditer(r"\s+(?=with\b|wearing\b|holding\b|under\b|beside\b|"
                             r"behind\b|next to\b|in front of\b|surrounded by\b|"
                             r"on\b|in\b|above\b|below\b|at\b)", text, re.I):
        subject, detail = text[:match.start()], text[match.end():]
        if len(subject.split()) >= 3 and len(detail.split()) >= 3:
            return subject, detail
    return ()


def check_parts(model, vectors, scores, order, parts):
    """Best weakest-clause score, with all clauses evaluated on the same photo."""
    if not parts:
        return max(scores)
    shortlist = order[:10]
    layers = [[scores[i] for i in shortlist]]
    layers.extend(model.search(vectors[shortlist], part) for part in parts)
    return max(min(values) for values in zip(*layers, strict=True))


def evaluate_case(case, model, vectors, metadata, labels):
    gallery = GALLERIES[case["split"]]
    text, excluded, rules = parse_rules(case["query"], labels)
    if excluded or text != case["query"]:
        raise ValueError("This experiment requires unmodified positive queries")
    candidates = vectors[gallery.start:gallery.stop]
    gpu = model.device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    scores = model.search(candidates, text)
    elapsed = 1000 * (perf_counter() - start)
    peak = torch.cuda.max_memory_allocated() if gpu else None
    order = sorted(range(len(gallery)), key=scores.__getitem__, reverse=True)
    start = perf_counter()
    parts = split_query(text)
    weakest = check_parts(model, candidates, scores, order, parts)
    extra_ms = 1000 * (perf_counter() - start)
    layered_peak = torch.cuda.max_memory_allocated() if gpu else None
    ranked = [metadata[gallery[i]] for i in order]
    counts = [r for r in rules if r.explicit_count]
    if counts:
        ranked, matches = prioritize_counts(ranked, counts)
    else:
        matches = None
    objects = requested_objects(text, labels, rules)
    notice = "count" if matches == 0 else match_notice(ranked, objects, preview)
    row_ids = [row["id"] for row in ranked]
    # A negative has no correct source, even if it resembles the paired photo.
    rank = row_ids.index(case["family"]) + 1 if case["kind"] == "present" else None
    return dict(**case, **score_stats(scores), clip_ms=elapsed, notice=notice,
                weakest=weakest, parts=" | ".join(parts), extra_ms=extra_ms,
                peak_bytes=peak, layered_peak_bytes=layered_peak,
                rank=rank, first=row_ids[0], top10=" ".join(map(str, row_ids[:10])))


def report(rows):
    for split in SPLITS:
        group = [r for r in rows if r["split"] == split]
        hits = [r["rank"] for r in group if r["kind"] == "present"]
        print(split, "present rank 1 / 5 / 10", [sum(r <= k for r in hits) for k in (1, 5, 10)])
        for kind in KINDS:
            subset = [r for r in group if r["kind"] == kind]
            notices = sum(bool(r["notice"]) for r in subset)
            print(f"  {kind:8} notices {notices:2}/{len(subset)}  "
                  f"median best cosine {median(r['top'] for r in subset):.4f}")
    print(f"Warm CLIP median {median(r['clip_ms'] for r in rows):.2f} ms")
    split = [r for r in rows if r["parts"]]
    if split:
        print(len(split), "queries split. Median additional ms", median(r["extra_ms"] for r in split))
        if split[0]["peak_bytes"] is not None:
            for key in ("peak_bytes", "layered_peak_bytes"):
                print(key, max(r[key] for r in split) / 2**20, "MiB")


def main():
    cases = load_cases()
    cfg = load_config()
    torch.set_num_threads(2)
    LOGGER.setLevel("ERROR")
    with TemporaryDirectory() as tmp:
        paths = validation_photos(Path(tmp))
        detector = YOLOv11Inference(cfg["model"]["yolo"])
        labels = coco_labels()
        if not labels:
            raise ValueError("Missing detector label vocabulary")
        metadata = [dict(detector.analyze_image(p), id=i) for i, p in enumerate(paths)]
        clip = cfg["clip"]
        model = CLIPEmbedder(clip["model"], clip["pretrained"], clip["device"])
        vectors = model.encode_images(paths)
        model.search(vectors[:25], "warm up")
        print("Indexed", len(paths), "on", model.device, flush=True)
        rows = [evaluate_case(c, model, vectors, metadata, labels) for c in cases]
    with (LOCAL / "mismatch-results.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report(rows)


if __name__ == "__main__":
    main()
