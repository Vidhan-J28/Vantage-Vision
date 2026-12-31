"""Prepare original photos or a portable result list only on download."""

import io
import json
import re
import zipfile
from pathlib import Path


def photo_name(path, local):
    name = Path(path).name
    return name if local else name.split("_", 1)[-1]


def result_json(results, local):
    # Keep the existing list schema without leaking absolute or temporary paths.
    return json.dumps(
        [{**row, "image_path": photo_name(row["image_path"], local)} for row in results],
        ensure_ascii=False, indent=2,
    )


def original_photos(paths, root, local):
    """Read originals from the active library, never the rendered previews."""
    def checked(path):
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError("Refresh the library before downloading these photos.")
        return resolved

    if len(paths) == 1:
        return checked(paths[0]).read_bytes()

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for i, path in enumerate(paths, 1):
            name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", photo_name(path, local))
            # Numbering preserves search order and separates duplicate filenames.
            archive.write(checked(path), arcname=f"{i:04d}_{name}")
    return buffer.getvalue()
