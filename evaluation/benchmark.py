"""Caption-to-image evaluation on the Flickr8k validation split."""

import argparse
import csv
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import pyarrow.parquet as pq
import torch

from PIL import ImageOps

from src.clip_search import BACKGROUND_WORDS, CLIPEmbedder
from src.config import load_config


class LegacySixViews(CLIPEmbedder):
    """Reproduce the original padded index for historical comparisons."""

    @staticmethod
    def views(image):
        full = ImageOps.pad(image, (max(image.size),) * 2, color=(123, 117, 104))
        return [full, *CLIPEmbedder.views(image)]

    @torch.inference_mode()
    def search(self, index, query):
        _, target = self.encode_query(query)
        return combine_views(index @ target, query).tolist()


def combine_views(scores: torch.Tensor, query: str) -> torch.Tensor:
    """Balance whole-scene relevance against the strongest matching detail."""
    scene = 0.6 * scores[:, 0] + 0.4 * scores[:, 1]
    detail = scores[:, 2:].max(dim=1).values
    detail_weight = 0.5 if BACKGROUND_WORDS.search(query) else 0.3
    return scene.lerp(detail, detail_weight)


def rank(scores, expected):
    """One-based rank of the source photo, with ties ordered by dataset row."""
    target = scores[expected]
    return 1 + int((scores > target).sum()) + int((scores[:expected] == target).sum())


def metrics(ranks):
    return (
        mean(r == 1 for r in ranks),
        mean(r <= 5 for r in ranks),
        mean(1 / r for r in ranks),
    )


def load_split(path, folder):
    images, queries = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            i = len(images)
            image = folder / f"{i}.jpg"
            image.write_bytes(row["image"]["bytes"])
            images.append(image)
            queries.extend((i, row[f"caption_{j}"]) for j in range(5))
    return images, queries


def view_scores(scores):
    """Vary image evidence with the same blended text for every variant."""
    full = scores[:, 0]
    scene = 0.6 * full + 0.4 * scores[:, 1]
    corner = scores[:, 2:].max(dim=1).values
    yield "Full padded", full
    yield "Scene", scene
    for percent in (10, 20, 30, 50):
        yield f"Corner {percent}%", scene.lerp(corner, percent / 100)
        yield f"Center + corner {percent}%", scores[:, 1].lerp(corner, percent / 100)


@torch.inference_mode()
def evaluate(embedder, index, queries):
    ranks = {"Single view": [], "Center blended": [], "Before fix": [], "After fix": []}
    keyword_rows = []
    for i, (expected, caption) in enumerate(queries):
        raw, blended = embedder.encode_query(caption)
        # View 1 is OpenCLIP's normal center crop of the same resized RGB image.
        baseline = index[:, 1] @ raw
        scores = index @ blended
        before = combine_views(scores, "")  # The old regex always selected 30%.
        after = combine_views(scores, caption)
        ranks["Single view"].append(rank(baseline, expected))
        ranks["Center blended"].append(rank(index[:, 1] @ blended, expected))
        for name, values in view_scores(scores):
            ranks.setdefault(name, []).append(rank(values, expected))
        ranks["Before fix"].append(rank(before, expected))
        ranks["After fix"].append(rank(after, expected))
        if BACKGROUND_WORDS.search(caption):
            keyword_rows.append(i)
        if (i + 1) % 1000 == 0:
            print(f"Ranked {i + 1} captions", flush=True)

    for group, rows in [("All", range(len(queries))), ("Keyword", keyword_rows)]:
        if not rows:
            continue
        print(f"\n{group} queries ({len(rows)})    R@1      R@5      MRR")
        for name, values in ranks.items():
            r1, r5, mrr = metrics([values[i] for i in rows])
            print(f"{name:22} {r1:7.2%}  {r5:7.2%}  {mrr:.4f}")
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--ranks", type=Path, help="Write per-caption ranks to CSV")
    args = parser.parse_args()
    config = load_config()["clip"]
    embedder = LegacySixViews(config["model"], config["pretrained"], config["device"])
    # Small CPU dot products are faster without a large thread pool.
    if embedder.device == "cuda":
        torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        images, queries = load_split(args.parquet, Path(tmp))
        print(
            f"{config['model']} on {embedder.device}: {len(images)} images, {len(queries)} captions",
            flush=True,
        )
        start = perf_counter()
        index = embedder.encode_images(images)
        print(f"Indexed in {perf_counter() - start:.1f}s", flush=True)
    print(f"CPU index: {index.nbytes / 2**20:.2f} MiB")
    start = perf_counter()
    ranks = evaluate(embedder, index, queries)
    print(f"All methods together: {perf_counter() - start:.1f}s")
    if embedder.device == "cuda":
        print(f"Peak CUDA tensors including model: {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")
    if args.ranks:
        with args.ranks.open("x", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["image_row", "caption", "keyword", *ranks])
            for i, (expected, caption) in enumerate(queries):
                writer.writerow([expected, caption, bool(BACKGROUND_WORDS.search(caption)),
                                 *(values[i] for values in ranks.values())])


if __name__ == "__main__":
    main()
