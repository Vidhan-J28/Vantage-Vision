"""Explicitly download the optional local verifier for evaluation or the app."""

from src.vlm import FOLDER, REPO, REVISION, check_weights


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, revision=REVISION, local_dir=FOLDER, token=False,
                      allow_patterns=["*.json", "*.txt", "model.safetensors"])
    check_weights()


if __name__ == "__main__":
    download()
