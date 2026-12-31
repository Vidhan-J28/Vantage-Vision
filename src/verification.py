"""Experimental agreement rule for the first displayed description result."""

import hashlib
import io
from math import isfinite
from pathlib import Path

from src.photos import open_photo


# Frozen on the original 25-photo calibration gallery (evaluation/README.md).
CLIP_CUTOFF = 0.30395713448524475
VLM_CUTOFF = -0.75


def agreement(similarity, support):
    if not isfinite(similarity) or not isfinite(support):
        raise ValueError("Missing verification evidence")
    clip_ok = similarity >= CLIP_CUTOFF
    vlm_ok = support >= VLM_CUTOFF
    if clip_ok and vlm_ok:
        return "strong"
    if not clip_ok and not vlm_ok:
        return "unclear"
    return "possible"


def check_first(query, result, root, expected_key, load_verifier):
    """Verify exactly the original that produced this photo's stored embedding."""
    path = Path(result["image_path"]).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("The photo is outside the current library")
    data = path.read_bytes()
    if hashlib.sha256(data).digest() != expected_key:
        raise ValueError("The photo has changed since indexing")
    image = open_photo(io.BytesIO(data)).convert("RGB")
    support, = load_verifier().score(query, [image])
    return agreement(result["_clip_score"], support)


def verdict_message(verdict, conflict=False):
    if verdict == "unavailable":
        return "The extra check was unavailable. Showing the original search results."
    if verdict == "unclear":
        return ("**No clear match in the first photo.** Only this photo was rated. "
                "A better match may appear farther down.")
    if verdict == "possible":
        return "**Possible match in the first photo.** The two models disagree. Check the details below."
    if verdict == "strong" and conflict:
        return "**Possible match in the first photo.** The description scores look strong, but object checks raised a concern."
    if verdict == "strong":
        return "**Strong match in the first photo.** Both models support the description. Some details can still be wrong."
    return ""
