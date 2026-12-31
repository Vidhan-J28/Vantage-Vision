"""Compare exact CPU retrieval on shared five-view validation embeddings."""

import argparse
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import torch

from evaluation.benchmark import metrics
from src.clip_search import CLIPEmbedder


class FlatViews:
    """Store five consecutive normalized vectors per photo in upload order."""

    def __init__(self, images):
        if images.ndim != 3 or images.shape[1] != 5 or not len(images):
            raise ValueError("Expected nonempty five-view index")
        self.index = faiss.IndexFlatIP(images.shape[-1])
        self.index.add(images.flatten(0, 1).numpy())
        self.ids = np.arange(self.index.ntotal, dtype=np.int64)

    def score(self, query):
        # All scores are needed for Show more. Skip sorting individual views.
        vector = np.ascontiguousarray(query.numpy(), dtype=np.float32)
        if vector.shape != (self.index.d,):
            raise ValueError("Query dimension does not match index")
        scores = np.empty(self.index.ntotal, dtype=np.float32)
        self.index.compute_distance_subset(
            1, faiss.swig_ptr(vector), len(self.ids),
            faiss.swig_ptr(scores), faiss.swig_ptr(self.ids)
        )
        return CLIPEmbedder.combine_scores(torch.from_numpy(scores).view(-1, 5))

    def sorted_score(self, query):
        # Control: standard FAISS search orders every view by similarity.
        values, ids = self.index.search(query.numpy()[None, :], self.index.ntotal)
        scores = np.empty(self.index.ntotal, dtype=np.float32)
        scores[ids[0]] = values[0]
        return CLIPEmbedder.combine_scores(torch.from_numpy(scores).view(-1, 5))


def ranked(score, query):
    scores = score(query)
    return scores, torch.argsort(scores, descending=True, stable=True)


@torch.inference_mode()
def compare(images, texts, expected=None):
    start = perf_counter()
    flat = FlatViews(images)
    print(f"FAISS build {(perf_counter()-start)*1000:.2f} ms, "
          f"vectors {images.nbytes/2**20:.2f} MiB per engine, IDs {flat.ids.nbytes} bytes")
    engines = [lambda q: CLIPEmbedder.score(images, q), flat.score, flat.sorted_score]
    names = ["PyTorch", "FAISS direct", "FAISS sorted"]
    timings = np.empty((len(engines), len(texts)))
    ranks = np.empty_like(timings, dtype=np.int64)
    differences = np.zeros((len(engines), 4), dtype=int)
    errors = np.zeros(len(engines))
    for query in texts[:20]:
        for score in engines:
            ranked(score, query)
    for i, query in enumerate(texts):
        outputs = [None] * len(engines)
        for j in range(len(engines)):
            k = (i + j) % len(engines)
            start = perf_counter()
            outputs[k] = ranked(engines[k], query)
            timings[k, i] = (perf_counter() - start) * 1000
        baseline, order = outputs[0]
        for k, (scores, ids) in enumerate(outputs):
            if expected is not None:
                ranks[k, i] = int((ids == int(expected[i])).nonzero().item()) + 1
            errors[k] = max(errors[k], (scores - baseline).abs().max().item())
            if expected is not None and not torch.equal(order[:20], ids[:20]) and differences[k, 2] < 3:
                changed = [(pos + 1, int(a), int(b))
                           for pos, (a, b) in enumerate(zip(order[:20], ids[:20])) if a != b]
                print(names[k], "caption row", i, "(position, PyTorch ID, FAISS ID)", changed)
            for col, limit in enumerate((1, 5, 20, len(images))):
                differences[k, col] += not torch.equal(order[:limit], ids[:limit])
    for k, name in enumerate(names):
        if expected is not None:
            print(name, "metrics", metrics(ranks[k].tolist()), "changed source ranks",
                  np.count_nonzero(ranks[k] != ranks[0]))
        print(name, "median/p95 ms", np.percentile(timings[k], [50, 95]),
              "changed orders @1/5/20/all",
              differences[k], "max score error", errors[k])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--synthetic", type=int, nargs="+", default=[],
                        help="Also time generated unit vectors at these photo counts")
    args = parser.parse_args()
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    with np.load(args.vectors, allow_pickle=False) as data:
        images, texts = data["images"], data["texts"]
        for array in (images, texts):
            if array.dtype != np.float32 or not np.allclose(np.linalg.norm(array, axis=-1), 1):
                parser.error("Expected normalized float32 embeddings")
        print("FAISS", faiss.__version__, "PyTorch", torch.__version__, images.shape, texts.shape)
        compare(torch.from_numpy(images), torch.from_numpy(texts), data["expected"])
        for count in args.synthetic:
            print("Synthetic timing only", count, "photos, 100 queries", flush=True)
            generator = torch.Generator().manual_seed(42)
            synthetic = torch.randn(count, 5, images.shape[-1], generator=generator)
            synthetic.div_(synthetic.norm(dim=-1, keepdim=True))
            compare(synthetic, torch.from_numpy(texts[:100]))
            del synthetic


if __name__ == "__main__":
    main()
