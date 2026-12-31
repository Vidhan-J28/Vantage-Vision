"""Local-only index snapshots. Paths always come from a fresh folder scan."""

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import zipfile

import numpy as np
import torch

from src.library import PhotoIndex
from src.photos import PHOTO_TYPES


def index_path(folder):
    identity = hashlib.sha256(os.fsencode(os.path.normcase(str(folder)))).hexdigest()
    return Path.home() / ".vantage-vision" / "indexes" / f"{identity}.npz"


def scan_folder(folder, progress_bar):
    """Hash originals in place. Skip directory junctions and symbolic links."""
    def fail(error):
        raise error

    def is_link(path):
        # On Windows this also excludes junctions on Python 3.11.
        info = path.lstat()
        return stat.S_ISLNK(info.st_mode) or bool(
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )

    if folder.resolve(strict=True) != folder:
        raise ValueError("Library location changed. Restart the local launcher.")
    paths = []
    for root, dirs, names in os.walk(folder, onerror=fail):
        dirs[:] = sorted(d for d in dirs if not is_link(Path(root) / d))
        for name in sorted(names):
            path = Path(root) / name
            if path.suffix.lower() in PHOTO_TYPES and not is_link(path):
                if path.is_file() and path.resolve().is_relative_to(folder):
                    paths.append(path)
    if not paths:
        raise ValueError("No supported photos found. The saved index has been left in place.")
    entries = []
    with progress_bar("Checking local photos", len(paths)) as update:
        for i, path in enumerate(paths, 1):
            with path.open("rb") as stream:
                key = hashlib.file_digest(stream, "sha256").digest()
            entries.append((key, str(path)))
            update(i, len(paths))
    return entries


def check_pending(folder, keys, rows, index):
    """Avoid storing vectors under stale keys if originals changed after scanning."""
    known = set(index.keys)
    for key, row in zip(keys, rows, strict=True):
        if key in known:
            continue
        path = Path(row["image_path"])
        if not path.resolve(strict=True).is_relative_to(folder):
            raise ValueError("A photo moved outside this library. Refresh the folder.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").digest() != key:
                raise ValueError("A photo changed after scanning. Refresh the library and try again.")


def save_index(path, detector, keys, rows, index):
    """Publish a complete snapshot only after all writes succeed."""
    unique = dict(zip(keys, rows, strict=True))
    manifest = {
        "version": 1, "detector": detector, "clip": index.settings,
        "detections": {key.hex(): {k: v for k, v in row.items() if k != "image_path"}
                       for key, row in unique.items()},
        "indexed": [key.hex() for key in index.keys],
    }
    vectors = index.vectors.numpy() if index.keys else np.empty((0, 5, 512), np.float32)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with pending.open("wb") as stream:
            np.savez(stream, manifest=np.frombuffer(json.dumps(manifest).encode(), dtype=np.uint8),
                     vectors=vectors)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def read_index(path, detector, settings):
    """Load compatible data only. A damaged snapshot must never supply file paths."""
    if not path.exists():
        return {}, PhotoIndex(settings)
    try:
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(data["manifest"].tobytes())
            if info["version"] != 1:
                raise ValueError
            rows = {}
            if tuple(info["detector"]) == detector:
                rows = {bytes.fromhex(k): row for k, row in info["detections"].items()}
            if tuple(info["clip"]) != settings or not info["indexed"]:
                return rows, PhotoIndex(settings)
            keys = tuple(bytes.fromhex(k) for k in info["indexed"])
            vectors = data["vectors"]
            if (vectors.shape != (len(keys), 5, 512) or vectors.dtype != np.float32
                    or len(set(keys)) != len(keys) or not np.isfinite(vectors).all()):
                raise ValueError
            return rows, PhotoIndex(settings, keys, torch.from_numpy(vectors))
    except (KeyError, TypeError, ValueError, AttributeError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError("Saved index is unreadable. Delete the index and scan again.") from exc
