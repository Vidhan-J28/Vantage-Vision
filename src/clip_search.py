"""CLIP helpers for indexing images and ranking them against text queries."""

import re
from pathlib import Path
from typing import Union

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

    @staticmethod
    def views(image: Image.Image) -> list[Image.Image]:
        """Keep the entire frame, the standard center crop, and four overlapping details."""
        w, h = image.size
        side = round(min(w, h) * 0.72)
        full = ImageOps.pad(image, (max(w, h),) * 2, color=(123, 117, 104))
        return [full, image] + [
            image.crop((x, y, x + side, y + side)) for y in (0, h - side) for x in (0, w - side)
        ]

    @torch.inference_mode()
    def encode_images(
        self, image_paths: list[Union[str, Path]], batch_size: int = 4
    ) -> torch.Tensor:
        """Build an image x view x feature index on CPU, in upload order."""
        batches = []
        for start in range(0, len(image_paths), batch_size):
            batch = []
            for path in image_paths[start : start + batch_size]:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    # Resize before padding so panoramas never allocate a huge square.
                    image.thumbnail((1280, 1280))
                    batch.append(torch.stack([self.preprocess(v) for v in self.views(image)]))
            inputs = torch.stack(batch)
            vectors = self.model.encode_image(inputs.flatten(0, 1).to(self.device))
            vectors = torch.nn.functional.normalize(vectors.float(), dim=-1)
            batches.append(vectors.cpu().reshape(*inputs.shape[:2], -1))
        return torch.cat(batches)

    @torch.inference_mode()
    def search(self, index: torch.Tensor, query: str) -> list[float]:
        """Blend scene similarity with local evidence, keeping the original prompt dominant."""
        prompts = [query, f"a photo of {query}"]
        # Long captions can exceed CLIP's context window. Include later clauses separately.
        words = query.split()
        if len(words) > 40:
            prompts.extend(" ".join(words[i : i + 40]) for i in range(0, len(words), 40))
        tokens = self.tokenizer(prompts).to(self.device)
        text = torch.nn.functional.normalize(self.model.encode_text(tokens).float(), dim=-1).cpu()
        target = 0.65 * text[0] + 0.35 * text[1]
        if len(prompts) > 2:
            target = 0.5 * target + 0.5 * text[2:].mean(0)
        scores = index @ torch.nn.functional.normalize(target, dim=0)
        return combine_views(scores, query).tolist()


def combine_views(scores: torch.Tensor, query: str) -> torch.Tensor:
    """Balance whole-scene relevance against the strongest matching detail."""
    scene = 0.6 * scores[:, 0] + 0.4 * scores[:, 1]
    detail = scores[:, 2:].max(dim=1).values
    detail_weight = 0.5 if re.search(r"(background|backdrop|distance|behind)", query, re.I) else 0.3
    return scene.lerp(detail, detail_weight)


def remove_negated_classes(query: str, available_classes: list[str]) -> tuple[str, list[str]]:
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
                r"(?:(?:any|a|an|the)\s+)?" + re.escape(alias) + r"\b"
            )
            positive_query, count = re.subn(pattern, " ", positive_query, flags=re.IGNORECASE)
            found_for_class = found_for_class or count > 0

        if found_for_class:
            excluded_classes.append(class_name)

    return " ".join(positive_query.split()), excluded_classes
