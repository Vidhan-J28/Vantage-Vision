"""Measure indexing and warm text-to-score cost in a fresh process per layout."""

import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from evaluation.benchmark import LegacySixViews, load_split
from src.clip_search import CLIPEmbedder
from src.config import load_config


class CenterOnly(CLIPEmbedder):
    @staticmethod
    def views(image):
        return [image]


@torch.inference_mode()
def main():
    layouts = {"center": CenterOnly, "app": CLIPEmbedder, "legacy": LegacySixViews}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("layout", choices=layouts)
    args = parser.parse_args()
    config = load_config()["clip"]
    model = layouts[args.layout](config["model"], config["pretrained"], config["device"])
    if model.device == "cuda":
        torch.set_num_threads(2)
        torch.cuda.synchronize()
    with TemporaryDirectory() as tmp:
        photos, captions = load_split(args.parquet, Path(tmp))
        start = perf_counter()
        index = model.encode_images(photos)
        print(args.layout, model.device, tuple(index.shape),
              f"{perf_counter()-start:.2f}s, {index.nbytes / 2**20:.2f} MiB", flush=True)

    def search(text):
        if args.layout != "center":
            return model.search(index, text)
        _, blended = model.encode_query(text)
        scores = index @ blended
        center = scores[:, 0]
        return center.tolist()

    for _, text in captions[:5]:
        search(text)
    times = []
    for _, text in captions[:100]:
        start = perf_counter()
        search(text)
        times.append((perf_counter() - start) * 1000)
    print(f"{len(times)} queries, median {median(times):.2f} ms")
    if model.device == "cuda":
        print(f"Peak CUDA tensors {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")
    try:
        import psutil
    except ImportError:
        return
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    if peak:
        print(f"Peak process working set {peak/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
