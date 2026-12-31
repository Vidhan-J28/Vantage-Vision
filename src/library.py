"""Content-based reuse scoped to one Streamlit session and its active selection."""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import torch

from src.clip_search import CLIPEmbedder


def prepare_uploads(files, folder, progress):
    """Keep a separate display path per upload, including exact duplicates."""
    entries = []
    for i, upload in enumerate(files):
        name = Path(upload.name)
        path = folder / f"{i}_{name.stem}{name.suffix.lower()}"
        data = upload.getvalue()
        key = hashlib.sha256(data).digest()
        path.write_bytes(data)
        entries.append((key, str(path)))
        progress(i + 1, len(files))
    return entries


def detect_changes(entries, previous, make_detector, progress_bar):
    """Reuse successful detections, retry failed files on the next analysis."""
    known = dict(previous)
    pending = {key: path for key, path in entries if key not in known}
    if pending:
        detector = make_detector()
        with progress_bar("Checking new or changed photos", len(pending)) as update:
            for done, (key, path) in enumerate(pending.items(), 1):
                try:
                    known[key] = detector.analyze_image(path)
                except Exception:
                    logging.exception("Could not analyze %s", Path(path).name)
                update(done, len(pending))
    keys, metadata = [], []
    for key, path in entries:
        if key in known:
            keys.append(key)
            metadata.append({**known[key], "image_path": path})
    return keys, metadata, len(pending)


@dataclass
class PhotoIndex:
    """One five-view row per distinct file, independent of gallery order."""

    settings: tuple
    keys: tuple = ()
    vectors: torch.Tensor | None = None

    def retain(self, active, settings):
        if self.settings != settings or not CLIPEmbedder.compatible_index(self.vectors, len(self.keys)):
            return PhotoIndex(settings)
        wanted = set(active)
        keep = [i for i, key in enumerate(self.keys) if key in wanted]
        if not keep:
            return PhotoIndex(settings)
        if len(keep) == len(self.keys):
            return self
        return PhotoIndex(settings, tuple(self.keys[i] for i in keep), self.vectors[keep])

    def extend(self, keys, metadata, embedder, progress_bar):
        indexed = set(self.keys)
        pending = {key: row["image_path"] for key, row in zip(keys, metadata, strict=True)
                   if key not in indexed}
        if not pending:
            return self
        with progress_bar("Preparing new or changed photos for search", len(pending)) as update:
            added = embedder.encode_images(list(pending.values()), progress=update)
        vectors = added if self.vectors is None else torch.cat((self.vectors, added))
        return PhotoIndex(self.settings, self.keys + tuple(pending), vectors)

    def search(self, keys, embedder, query):
        scores = embedder.search(self.vectors, query)
        return self._in_upload_order(keys, scores)

    @torch.inference_mode()
    def similar(self, keys, reference_key, encode_external=None):
        """Compare normalized center crops. Reuse a known reference by content."""
        if reference_key in self.keys:
            target = self.vectors[self.keys.index(reference_key), 0]
        elif encode_external is not None:
            target = encode_external()
        else:
            raise ValueError("Select a reference from the current library.")
        scores = (self.vectors[:, 0] @ target).tolist()
        return self._in_upload_order(keys, scores)

    def _in_upload_order(self, keys, scores):
        by_key = dict(zip(self.keys, scores, strict=True))
        return [by_key[key] for key in keys]
