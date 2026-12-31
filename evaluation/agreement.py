"""Phase 6E. Frozen CLIP and first-photo VLM decisions on a larger gallery."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import torch

from evaluation.mismatch import LOCAL, VALIDATION, validation_photos
from src.vlm import Verifier
from evaluation.vlm_benchmark import measure
from src.clip_search import CLIPEmbedder
from src.config import load_config
from src.hybrid import parse_rules
from src.inference import coco_labels
from src.verification import agreement


GALLERY = range(100, 200)
KINDS = ("present", "removed", "edited")


def prompts():
    captions = next(pq.ParquetFile(VALIDATION).iter_batches(
        batch_size=GALLERY.stop, columns=[f"caption_{i}" for i in range(5)]
    )).to_pylist()
    with Path(__file__).with_name("agreement_edits.psv").open(encoding="utf8") as source:
        edits = list(csv.DictReader(source, delimiter="|"))
    ids = [int(e["row"]) for e in edits]
    if len(ids) != 30 or len(set(ids)) != 30 or not set(ids).issubset(GALLERY):
        raise ValueError("Expected 30 distinct gallery rows")
    for i, edit in zip(ids, edits, strict=True):
        text = captions[i]["caption_" + edit["caption"]].strip().removesuffix(" .")
        if text.count(edit["original"]) != 1 or edit["original"] == edit["replacement"]:
            raise ValueError(f"Invalid edit for row {i}")
        yield i, text, text.replace(edit["original"], edit["replacement"])


def choose(scores, source, removed):
    """Mask the source without disturbing row IDs or tie order."""
    if len(scores) != len(GALLERY) or source not in GALLERY:
        raise ValueError("Unexpected gallery")
    candidates = [i for i in GALLERY if not removed or i != source]
    order = sorted(candidates, key=lambda i: scores[i - GALLERY.start], reverse=True)
    return order[0], None if removed else order.index(source) + 1


def main():
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        paths = validation_photos(Path(tmp), {"prefix": range(GALLERY.stop)})
        families = list(prompts())
        labels = coco_labels()
        for _, original, edited in families:
            for q in (original, edited):
                text, excluded, rules = parse_rules(q, labels)
                if text != q or excluded or any(rule.explicit_count for rule in rules):
                    raise ValueError(f"Expected unfiltered CLIP ranking for {q}")
        cfg = load_config()["clip"]
        clip = CLIPEmbedder(cfg["model"], cfg["pretrained"], cfg["device"])
        vectors = clip.encode_images(paths[GALLERY.start:GALLERY.stop])
        verifier = Verifier(clip.device)
        measure(verifier, "a photograph", [paths[GALLERY.start]])
        results = []
        for source, original, edited in families:
            full_scores = clip.search(vectors, original)
            for kind in KINDS:
                query = edited if kind == "edited" else original
                scores = clip.search(vectors, edited) if kind == "edited" else full_scores
                first, rank = choose(scores, source, kind == "removed")
                similarity = scores[first - GALLERY.start]
                (support,), ms, _ = measure(verifier, query, [paths[first]])
                results.append(dict(source=source, kind=kind, query=query, first=first,
                                    rank=rank if kind == "present" else None,
                                    similarity=similarity, support=support, ms=ms,
                                    decision=agreement(similarity, support)))
            if len(results) % 30 == 0:
                print(len(results), "cases", flush=True)
    with (LOCAL / "agreement.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for kind in KINDS:
        print(kind, Counter(r["decision"] for r in results if r["kind"] == kind))
    print("Median verification ms", median(r["ms"] for r in results))


if __name__ == "__main__":
    main()
