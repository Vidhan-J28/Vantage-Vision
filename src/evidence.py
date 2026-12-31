"""Limited evidence for a search notice. Never remove photos or change scores."""

import numpy as np


# Approximate hue intervals in degrees for saturated pixels in a detection box.
HUES = {"red": (345, 15), "orange": (15, 45), "yellow": (45, 70),
        "green": (70, 165), "blue": (165, 255), "purple": (255, 300),
        "pink": (300, 345)}


def has_color(preview, size, box, color):
    scale = (preview.width / size[0], preview.height / size[1])
    crop = preview.crop(tuple(round(x * scale[i % 2]) for i, x in enumerate(box)))
    if not crop.width or not crop.height:
        return False
    crop.thumbnail((96, 96))
    hsv = np.asarray(crop.convert("RGB").convert("HSV"))
    hue = hsv[..., 0] * (360.0 / 255)
    lo, hi = HUES[color]
    match = (hue >= lo) & (hue < hi) if lo < hi else (hue >= lo) | (hue < hi)
    return np.mean(match & (hsv[..., 1] >= 55) & (hsv[..., 2] >= 45)) >= 0.10


def match_notice(results, objects, load_preview):
    """Check object presence across eligible rows and color in the first five."""
    if not objects or not results:
        return ""
    candidates = [r for r in results if all(r["class_counts"].get(key, 0) for key in objects)]
    if not candidates:
        names = " and ".join(objects)
        return (f"We couldn't confirm a match for “{names}” from object detections. "
                "Here are the closest alternatives.")
    colors = {key: value for key, value in objects.items() if value}
    if not colors:
        return ""
    for row in candidates[:5]:
        try:
            preview, size = load_preview(row["image_path"])
        except (OSError, ValueError):
            continue
        if all(any(d["class"] == key and has_color(preview, size, d["coord"], color)
                   for d in row["detections"]) for key, color in colors.items()):
            return ""
    names = " and ".join(f"{color} {key}" for key, color in colors.items())
    return (f"We couldn't confirm “{names}” among the top detections. "
            "Color checks are approximate. "
            "Here are the closest alternatives.")
