"""CLIP helpers for indexing images and ranking them against text queries."""

import re
from pathlib import Path
from typing import Union

import torch
from PIL import Image, ImageOps

from src.photos import open_photo

BACKGROUND_WORDS = re.compile(r"\b(?:background|backdrop|distance|behind)\b", re.IGNORECASE)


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
        """OpenCLIP center-crops the first image during preprocessing."""
        return [image, *CLIPEmbedder.corners(image)]

    @staticmethod
    def corners(image: Image.Image) -> list[Image.Image]:
        w, h = image.size
        side = round(min(w, h) * 0.72)
        return [
            image.crop((x, y, x + side, y + side)) for y in (0, h - side) for x in (0, w - side)
        ]

    @staticmethod
    def prepare_image(source: Image.Image) -> Image.Image:
        return CLIPEmbedder._resize(ImageOps.exif_transpose(source))

    @staticmethod
    def _resize(image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        image.thumbnail((1280, 1280))
        return image

    @torch.inference_mode()
    def encode_reference(self, source: Image.Image) -> torch.Tensor:
        """Use the same normalized center view as the first row of each photo."""
        inputs = self.preprocess(self.prepare_image(source)).unsqueeze(0).to(self.device)
        vector = self.model.encode_image(inputs).float()
        return torch.nn.functional.normalize(vector, dim=-1)[0].cpu()

    @torch.inference_mode()
    def encode_images(
        self, image_paths: list[Union[str, Path]], batch_size: int = 4, *, progress=None
    ) -> torch.Tensor:
        """Build an image x view x feature index on CPU, in upload order."""
        batches = []
        for start in range(0, len(image_paths), batch_size):
            batch = []
            for path in image_paths[start : start + batch_size]:
                image = self._resize(open_photo(path))
                batch.append(torch.stack([self.preprocess(v) for v in self.views(image)]))
            inputs = torch.stack(batch)
            vectors = self.model.encode_image(inputs.flatten(0, 1).to(self.device))
            vectors = torch.nn.functional.normalize(vectors.float(), dim=-1)
            batches.append(vectors.cpu().reshape(*inputs.shape[:2], -1))
            if progress:
                progress(start + len(batch), len(image_paths))
        return torch.cat(batches)

    @torch.inference_mode()
    def encode_query(self, query: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the original prompt and the app's blended prompt as unit vectors."""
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
        return text[0], torch.nn.functional.normalize(target, dim=0)

    @staticmethod
    def compatible_index(index, count: int) -> bool:
        return isinstance(index, torch.Tensor) and index.ndim == 3 and index.shape[:2] == (count, 5)

    @staticmethod
    def score(index: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Give the center 70% and each photo's strongest corner 30%."""
        if index.ndim != 3 or index.shape[1] != 5:
            raise ValueError("Expected a center crop and four corners per photo")
        return CLIPEmbedder.combine_scores(index @ target)

    @staticmethod
    def combine_scores(scores: torch.Tensor) -> torch.Tensor:
        return scores[:, 0].lerp(scores[:, 1:].max(dim=1).values, 0.3)

    @torch.inference_mode()
    def search(self, index: torch.Tensor, query: str) -> list[float]:
        _, target = self.encode_query(query)
        return self.score(index, target).tolist()


def remove_negated_classes(query: str, available_classes: list[str]) -> tuple[str, list[str]]:
    """Compatibility wrapper for the original exclusion-only interface."""
    from src.hybrid import parse_rules

    text, excluded, _ = parse_rules(query, available_classes)
    return text, excluded
