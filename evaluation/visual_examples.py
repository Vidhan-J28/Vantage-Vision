"""Build a local comparison gallery from cached Flickr8k validation embeddings."""

import base64
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from src.library import PhotoIndex


def main():
    folder = Path(".venv")
    with np.load(folder / "five-view-validation.npz", allow_pickle=False) as data:
        images = torch.from_numpy(data["images"])
    index = PhotoIndex((), tuple(range(len(images))), images)
    pairs = []
    for ref in random.Random(42).sample(index.keys, 8):
        scores = index.similar(index.keys, ref)
        best = max((i for i in index.keys if i != ref), key=scores.__getitem__)
        pairs.append((ref, best))
    wanted = {i for pair in pairs for i in pair}
    photos = {}
    count = 0
    dataset = pq.ParquetFile(folder / "flickr8k-validation.parquet")
    if dataset.metadata.num_rows != len(images):
        raise ValueError("Validation rows and cached image count differ.")
    for batch in dataset.iter_batches(batch_size=32, columns=["image"]):
        for row in batch.to_pylist():
            if count in wanted:
                photos[count] = base64.b64encode(row["image"]["bytes"]).decode("ascii")
            count += 1
    page = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Vantage Vision | Similar photos</title>
<style>body{background:#f7f5ed;color:#303827;font:17px/1.5 system-ui;margin:auto;padding:4vw;max-width:1050px}
h1{font: bold 2.2em Georgia}section{display:grid;grid-template-columns:1fr 1fr;gap:2vw;margin:2em 0}
figure{margin:0}img{display:block;width:100%;height:min(40vw,400px);object-fit:contain;background:#e8e6da}
figcaption{padding:.6em 0}</style><h1>Similar photos</h1>
<p>Eight randomly selected Flickr8k photos. Each reference is paired with its closest match
among the other 999 photos using CLIP center crops. The full photos are shown for inspection.</p>"""
    for pair in pairs:
        page += "<section>"
        for label, i in zip(("Reference", "First match"), pair):
            page += (f'<figure><img alt="{label} {i}" src="data:image/jpeg;base64,{photos[i]}">'
                     f'<figcaption>{label} · {i}</figcaption></figure>')
        page += "</section>"
    (folder / "similar-photos.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
