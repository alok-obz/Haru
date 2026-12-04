い"""Where checkpoints come from: a local directory or the Hugging Face Hub."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_REPO = "higurashi-ai/Haru-4B"
_FILES = ("config.json", "model.safetensors", "model.safetensors.index.json", "model-*.safetensors", "tokenizer.json")


def resolve_checkpoint(path_or_repo: str = DEFAULT_REPO, revision: str | None = None) -> Path:
    """Directory holding ``config.json``, the weights (one or several safetensors files) and ``tokenizer.json``."""
    path = Path(path_or_repo).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(path_or_repo, revision=revision, allow_patterns=list(_FILES)))


def check_supported(path_or_repo: str = DEFAULT_REPO, revision: str | None = None) -> None:
    """Reject a mixture-of-experts checkpoint (Haru-122B) by its ``config.json`` alone, before any weights are downloaded."""
    path = Path(path_or_repo).expanduser()
    if path.is_dir():
        config = path / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        config = Path(hf_hub_download(path_or_repo, "config.json", revision=revision))
    if json.loads(config.read_text()).get("router_bias"):
        raise ValueError(f"{path_or_repo} has a mixture-of-experts backbone, which haru_mlx does not support; use haru or haru_vllm")
