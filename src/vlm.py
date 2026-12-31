"""Optional SmolVLM scoring using local files only."""

import hashlib
from pathlib import Path
from threading import Lock

import torch


REPO = "HuggingFaceTB/SmolVLM-500M-Instruct"
REVISION = "753c1752602b5e739af7a7fa6947a635051897a3"
WEIGHTS_SHA = "d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2"
FOLDER = Path(__file__).resolve().parents[1] / ".venv" / "smolvlm-500m"


def check_weights():
    with (FOLDER / "model.safetensors").open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != WEIGHTS_SHA:
            raise ValueError("SmolVLM weight checksum mismatch")


def answer_ids(tokenizer):
    # The template ends in 'Assistant:' with no trailing space.
    ids = [tokenizer.encode(token, add_special_tokens=False) for token in (" Yes", " No")]
    if any(len(group) != 1 for group in ids) or ids[0] == ids[1]:
        raise ValueError("Expected distinct, single-token answers")
    return [group[0] for group in ids]


class Verifier:
    def __init__(self, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        check_weights()
        self.device = device
        self.lock = Lock()
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(FOLDER, local_files_only=True)
        # One full-frame view per candidate keeps the visual token budget fixed.
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": 512}
        self.ids = answer_ids(self.processor.tokenizer)
        self.model = AutoModelForImageTextToText.from_pretrained(
            FOLDER, local_files_only=True, use_safetensors=True, dtype=self.dtype
        ).to(device).eval()

    @torch.inference_mode()
    def score(self, query, photos):
        # A single cached instance serves Streamlit sessions. Keep tokenizer
        # state and transient GPU allocations isolated between calls.
        with self.lock:
            return self._score(query, photos)

    def _score(self, query, photos):
        question = (
            f'Does this image show the entire description "{query}"? '
            'If any detail is missing or incorrect, answer No. Answer only Yes or No.'
        )
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question},
        ]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[prompt] * len(photos), images=[[p] for p in photos],
                                return_tensors="pt").to(self.device, dtype=self.dtype)
        logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        # Unnormalized log odds of Yes vs No. Never present this as a probability.
        answers = logits[:, self.ids].float()
        return (answers[:, 0] - answers[:, 1]).tolist()
