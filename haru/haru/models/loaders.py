"""Checkpoint loading from a local directory or the Hugging Face Hub."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from transformers.initialization import no_init_weights

from ..config import HaruConfig
from .haru import HaruModel

DEFAULT_REPO = "higurashi-ai/Haru-4B"
_FILES = ("config.json", "model.safetensors", "model.safetensors.index.json", "model-*.safetensors", "tokenizer.json")


def resolve_checkpoint(path_or_repo: str = DEFAULT_REPO, revision: str | None = None) -> Path:
    """Directory holding ``config.json``, the weights (one or several safetensors files) and ``tokenizer.json``."""
    path = Path(path_or_repo).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(path_or_repo, revision=revision, allow_patterns=list(_FILES)))


def weight_files(directory: Path) -> list[Path]:
    """The safetensors files of a checkpoint: those its index lists, or the single ``model.safetensors``."""
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        return [directory / "model.safetensors"]
    return [directory / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]


def load_tokenizer(path_or_repo: str = DEFAULT_REPO) -> Tokenizer:
    return Tokenizer.from_file(str(resolve_checkpoint(path_or_repo) / "tokenizer.json"))


def _to_device(value, device: torch.device):
    if isinstance(value, tuple):
        return tuple(_to_device(v, device) for v in value)
    return value.to(device) if torch.is_tensor(value) else value


def _move_inputs(module: nn.Module, device: torch.device) -> None:
    """Make ``module`` move its tensor inputs to ``device`` (a cache keeps each layer's state where the layer is)."""

    def hook(_, args, kwargs):
        return _to_device(args, device), {k: _to_device(v, device) for k, v in kwargs.items()}

    module.register_forward_pre_hook(hook, with_kwargs=True)


def _layer_devices(count: int, devices: list[torch.device]) -> list[torch.device]:
    """Contiguous, equal shares of ``count`` layers."""
    return [devices[i * len(devices) // count] for i in range(count)]


def _place(model: HaruModel, devices: list[torch.device], dtype: torch.dtype | None) -> None:
    """The language-model layers spread over ``devices``, everything else on the first."""
    layers = model.lm.layers
    model.lm.layers = nn.ModuleList()
    model.to(device=devices[0], dtype=dtype)
    model.lm.layers = layers
    for layer, device in zip(layers, _layer_devices(len(layers), devices), strict=True):
        layer.to(device=device, dtype=dtype)
    if len(devices) > 1:
        for layer in layers:
            _move_inputs(layer, next(layer.parameters()).device)
        _move_inputs(model.lm.norm, devices[0])


def load_model(
    path_or_repo: str = DEFAULT_REPO,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    revision: str | None = None,
) -> HaruModel:
    """Build a :class:`HaruModel` in eval mode with its tokenizer attached.

    ``device`` defaults to CUDA when available; ``"auto"`` spreads the language
    model over all visible GPUs. ``dtype`` defaults to the
    checkpoint's (bfloat16); pass ``torch.float32`` to run on CPU.
    """
    directory = resolve_checkpoint(path_or_repo, revision)
    if device == "auto":
        devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    else:
        devices = [torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))]
    if "quantization_config" in json.loads((directory / "config.json").read_text()):
        raise ValueError("quantized checkpoints run on vLLM-Omni only, see haru_vllm")
    config = HaruConfig.from_file(directory / "config.json")
    with no_init_weights():
        model = HaruModel(config)
    layer_devices = _layer_devices(len(model.lm.layers), devices)

    def target(name: str) -> torch.device:
        return layer_devices[int(name.split(".")[2])] if name.startswith("lm.layers.") else devices[0]

    state: dict[str, torch.Tensor] = {}
    for file in weight_files(directory):
        for name, tensor in load_file(str(file)).items():
            # The bias belongs to the router module.
            state[name.replace(".mlp.expert_bias", ".mlp.gate.expert_bias")] = tensor.to(target(name))
    model.load_state_dict(state, strict=True, assign=True)
    _place(model, devices, dtype)
    model.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    return model.eval().requires_grad_(False)
