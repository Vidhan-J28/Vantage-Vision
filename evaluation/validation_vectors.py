"""Prepare local Flickr8k vectors for repeated CPU retrieval experiments."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from evaluation.benchmark import load_split
from src.clip_search import CLIPEmbedder
from src.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    cfg = load_config()["clip"]
    model = CLIPEmbedder(cfg["model"], cfg["pretrained"], cfg["device"])
    if model.device == "cuda":
        torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        photos, queries = load_split(args.parquet, Path(tmp))
        print(f"Encoding {len(photos)} photos on {model.device}", flush=True)
        index = model.encode_images(photos)
    print("Image vectors", tuple(index.shape), flush=True)
    texts = []
    for _, caption in queries:
        texts.append(model.encode_query(caption)[1])
        if len(texts) % 1000 == 0:
            print("Encoded", len(texts), "captions", flush=True)
    with args.output.open("xb") as out:
        np.savez(out, images=index.numpy(), texts=torch.stack(texts).numpy(),
                 expected=[row for row, _ in queries])


if __name__ == "__main__":
    main()
