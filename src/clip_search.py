"""CLIP helpers for indexing images and ranking them against text queries."""

from pathlib import Path
import re
from typing import Any, Union

import torch
from PIL import Image, ImageOps


class CLIPEmbedder:
    """Create normalized image and text embeddings with an OpenCLIP model."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "auto",
    ) -> None:
        import open_clip

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    def encode_images(
        self, image_paths: list[Union[str, Path]], batch_size: int = 32
    ) -> list[list[float]]:
        """Encode images in order, returning unit-normalized vectors."""
        embeddings: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(image_paths), batch_size):
                batch = []
                for image_path in image_paths[start : start + batch_size]:
                    with Image.open(image_path) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                        batch.append(self.preprocess(image))
                image_tensor = torch.stack(batch).to(self.device)
                vectors = self.model.encode_image(image_tensor)
                vectors = vectors / vectors.norm(dim=-1, keepdim=True)
                embeddings.extend(vectors.cpu().tolist())
        return embeddings

    def encode_text(self, text: str) -> list[float]:
        """Encode a search description as a unit-normalized vector."""
        tokens: Any = self.tokenizer([text]).to(self.device)
        with torch.inference_mode():
            vector = self.model.encode_text(tokens)
            vector = vector / vector.norm(dim=-1, keepdim=True)
        return vector[0].cpu().tolist()


def add_image_embeddings(
    data: list[dict[str, Any]], embedder: CLIPEmbedder
) -> list[dict[str, Any]]:
    """Add a ``clip_embedding`` field to each image metadata record."""
    image_paths = [item["image_path"] for item in data]
    embeddings = embedder.encode_images(image_paths)
    for item, embedding in zip(data, embeddings):
        item["clip_embedding"] = embedding
    return data


def cosine_similarity(first: list[float], second: list[float]) -> float:
    """Return the cosine similarity of two already normalized vectors."""
    first_tensor = torch.tensor(first, dtype=torch.float32)
    second_tensor = torch.tensor(second, dtype=torch.float32)
    return float(torch.dot(first_tensor, second_tensor).item())


def remove_negated_classes(
    query: str, available_classes: list[str]
) -> tuple[str, list[str]]:
    """Remove simple object absence phrases and return their YOLO classes.

    Phrases such as "without a person" and "no people" are better enforced
    with detections than left to CLIP, which is unreliable at understanding
    negation.
    """
    positive_query = query
    excluded_classes: list[str] = []

    for class_name in available_classes:
        class_aliases = {class_name.casefold()}
        if class_name.casefold() == "person":
            class_aliases.update({"people", "persons"})
        elif class_name.casefold().endswith("s"):
            class_aliases.add(class_name.casefold()[:-1])
        else:
            class_aliases.add(f"{class_name.casefold()}s")

        found_for_class = False
        for alias in sorted(class_aliases, key=len, reverse=True):
            pattern = (
                r"\b(?:without|no|excluding|exclude|not)\s+"
                r"(?:(?:any|a|an|the)\s+)?"
                + re.escape(alias)
                + r"\b"
            )
            positive_query, count = re.subn(
                pattern, " ", positive_query, flags=re.IGNORECASE
            )
            found_for_class = found_for_class or count > 0

        if found_for_class:
            excluded_classes.append(class_name)

    return " ".join(positive_query.split()), excluded_classes
