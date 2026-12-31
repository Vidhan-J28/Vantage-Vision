"""Evaluate the fixed five-view candidate, optionally checking saved ranks."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.benchmark import load_split, metrics, rank
from src.clip_search import BACKGROUND_WORDS, CLIPEmbedder
from src.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    cfg = load_config()["clip"]
    model = CLIPEmbedder(cfg["model"], cfg["pretrained"], cfg["device"])
    if model.device == "cuda":
        torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        photos, queries = load_split(args.parquet, Path(tmp))
        reference = []
        if args.compare:
            with args.compare.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if [(int(r["image_row"]), r["caption"]) for r in rows] != queries:
                raise ValueError("Reference captions or image order differ")
            reference = [int(r["Center + corner 30%"]) for r in rows]
        print(f"Indexing {len(photos)} photos on {model.device}", flush=True)
        index = model.encode_images(photos)
    print("Index shape", tuple(index.shape), flush=True)
    ranks, keywords = [], []
    original, blended_center = [], []
    for expected, caption in queries:
        raw, blended = model.encode_query(caption)
        candidate = model.score(index, blended)
        original.append(rank(index[:, 0] @ raw, expected))
        blended_center.append(rank(index[:, 0] @ blended, expected))
        value = rank(candidate, expected)
        ranks.append(value)
        if BACKGROUND_WORDS.search(caption):
            keywords.append(value)
        if len(ranks) % 1000 == 0:
            print("Ranked", len(ranks), flush=True)
    for name, values in [("Original center", original), ("Blended center", blended_center),
                         ("Five views", ranks), ("Five views keyword", keywords)]:
        if values:
            print(name, len(values), metrics(values))
    if args.compare:
        changes = [(i, a, b) for i, (a, b) in enumerate(zip(reference, ranks)) if a != b]
        print("Rank differences", len(changes), changes[:10])
        if changes:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
