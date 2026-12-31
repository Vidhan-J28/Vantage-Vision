"""Shared photo formats for upload, local scanning, decoding and download."""

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener


register_heif_opener(thumbnails=False)
PHOTO_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".heic": "image/heic", ".heif": "image/heif",
}


def open_photo(source):
    """Load an oriented still image, leaving the original file untouched."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image)
