"""Haru with its language model in llama.cpp.

The GGUF repository holds everything the model needs. It has one folder per
quantization: ``NVFP4`` (the experts of the NVFP4 checkpoint) and
``IQ2_S-IQ4_XS`` (smaller). The GGUF of a build holds the language model with
the token embedding and the output layer it was trained with, and next to it
``*-audio.safetensors`` holds its MeanFlow head and audio projections. At the
top of the repository, shared by the builds, are ``config.json``,
``tokenizer.json`` and ``codec.safetensors`` (the audio codec and the latent
normalization).

A Haru checkpoint can still be given instead: then its configuration,
tokenizer and the safetensors files around the layers are used, and the files
of the GGUF repository replace the tensors they hold.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.initialization import no_init_weights

from haru.config import HaruConfig
from haru.models.haru import HaruModel

from .engine import DEFAULT_GPU_EXPERT_LAYERS, LlamaEngine, Sequence
from .gguf_tensors import read_tensors

DEFAULT_GGUF_REPO = "higurashi-ai/Haru-122B-A10B-Preview-GGUF"
DEFAULT_QUANT = "NVFP4"
CODEC_FILE = "codec.safetensors"
# Shared by the builds, at the top of the repository.
REPOSITORY_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", CODEC_FILE]
# Tensors of the GGUF that Haru computes with itself, and their checkpoint names.
GGUF_TENSORS = {"token_embd.weight": "lm.embed_tokens.weight", "output.weight": "lm_head.weight"}

logger = logging.getLogger(__name__)


def _in_gguf(name: str) -> bool:
    """Tensors of the language-model layers and the final norm: llama.cpp computes them from the GGUF."""
    return name.startswith("lm.layers.") or name == "lm.norm.weight"


def _weight_map(directory: Path) -> dict[str, str]:
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(str(directory / "model.safetensors"), "pt") as file:
        return dict.fromkeys(file.keys(), "model.safetensors")


def resolve_checkpoint(path_or_repo: str, revision: str | None = None) -> Path:
    """Directory with ``config.json``, ``tokenizer.json`` and the safetensors files of everything but the layers."""
    path = Path(path_or_repo).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import hf_hub_download, snapshot_download

    index = json.loads(Path(hf_hub_download(path_or_repo, "model.safetensors.index.json", revision=revision)).read_text())
    files = sorted({file for name, file in index["weight_map"].items() if not _in_gguf(name)})
    patterns = ["config.json", "tokenizer.json", "model.safetensors.index.json", *files]
    return Path(snapshot_download(path_or_repo, revision=revision, allow_patterns=patterns))


def resolve_gguf(path_or_repo: str = DEFAULT_GGUF_REPO, quant: str = DEFAULT_QUANT, revision: str | None = None) -> Path:
    """The GGUF file to open; of a split model, its first part (llama.cpp finds the others).

    ``path_or_repo``: a GGUF file, a directory or a repository. In a repository,
    or a directory with a ``quant`` folder, the files of that folder are used.
    """
    path = Path(path_or_repo).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        patterns = [f"{quant}/*.gguf", f"{quant}/*-audio.safetensors", *REPOSITORY_FILES]
        path = Path(snapshot_download(path_or_repo, revision=revision, allow_patterns=patterns))
    if (path / quant).is_dir():
        path = path / quant
    files = sorted(path.glob("*.gguf"))
    if not files:
        folders = sorted(folder.name for folder in path.iterdir() if folder.is_dir() and any(folder.glob("*.gguf")))
        raise FileNotFoundError(f"no .gguf file in {path}" + (f"; folders with GGUF files: {', '.join(folders)}" if folders else ""))
    return files[0]


def audio_weights(gguf: Path) -> Path | None:
    """The ``*-audio.safetensors`` next to a GGUF: the audio parts trained with that quantization."""
    files = sorted(Path(gguf).parent.glob("*-audio.safetensors"))
    if len(files) > 1:
        raise ValueError(f"more than one *-audio.safetensors next to {gguf}")
    return files[0] if files else None


def repository_file(gguf: Path, name: str) -> Path | None:
    """A shared file of the repository: next to a GGUF or one folder up (the top of the repository)."""
    for folder in (Path(gguf).parent, Path(gguf).parent.parent):
        if (folder / name).is_file():
            return folder / name
    return None


class LlamaHaruModel(HaruModel):
    """A :class:`HaruModel` whose language-model layers run in a :class:`LlamaEngine`.

    The module keeps the token embedding (``lm.embed_tokens``) and builds no
    layers and no final norm; :meth:`forward` sends the summed input streams to
    llama.cpp and gets the hidden states after the final norm back.
    """

    def __init__(self, config: HaruConfig, engine: LlamaEngine):
        super().__init__(dataclasses.replace(config, lm={**config.lm, "num_hidden_layers": 0, "layer_types": []}))
        self.config = config
        self.engine = engine
        self.lm.norm = torch.nn.Identity()
        if engine.hidden_size != config.hidden_size:
            raise ValueError(f"the GGUF has hidden size {engine.hidden_size}, the checkpoint {config.hidden_size}")

    def new_cache(self) -> Sequence:
        return self.engine.new_sequence()

    def forward(self, embeddings: torch.Tensor, cache: Sequence) -> torch.Tensor:
        return cache.forward(embeddings)


def load_model(
    path_or_repo: str | None = None,
    gguf: str = DEFAULT_GGUF_REPO,
    quant: str = DEFAULT_QUANT,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    threads: int | None = None,
    context: int = 32768,
    gpu_expert_layers: int = DEFAULT_GPU_EXPERT_LAYERS,
    revision: str | None = None,
) -> LlamaHaruModel:
    """Build a :class:`LlamaHaruModel` in eval mode with its tokenizer attached.

    ``path_or_repo``: a Haru checkpoint (directory or repository) to take the
    configuration, tokenizer and tensors from, replaced by those of the GGUF
    repository; by default everything comes from the GGUF repository.
    ``gguf`` and ``quant``: see :func:`resolve_gguf`; ``revision`` is that of
    the checkpoint.
    ``device``: of everything but the experts (default: CUDA). ``threads``,
    ``context`` and ``gpu_expert_layers``: see :class:`LlamaEngine`.
    """
    gguf_path = resolve_gguf(gguf, quant)
    if path_or_repo is not None:
        directory = resolve_checkpoint(path_or_repo, revision)
    else:
        found = repository_file(gguf_path, "config.json")
        if found is None:
            raise FileNotFoundError(f"no config.json next to {gguf_path} or one folder up; give the Haru checkpoint (path_or_repo)")
        directory = found.parent
    config = HaruConfig.from_file(directory / "config.json")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    engine = LlamaEngine(gguf_path, threads=threads, context=context, gpu_expert_layers=gpu_expert_layers)
    with no_init_weights():
        model = LlamaHaruModel(config, engine)

    expected = {name: tensor.shape for name, tensor in model.state_dict().items()}
    state = {}
    files = (("audio head and projections", audio_weights(gguf_path)), ("codec", repository_file(gguf_path, CODEC_FILE)))
    for what, path in files:
        if path is None:
            continue
        with safe_open(str(path), "pt", device=str(device)) as tensors:
            unknown = [name for name in tensors.keys() if name not in expected]
            if unknown:
                raise ValueError(f"{path} has tensors the model does not: {unknown[:3]}")
            state.update({name: tensors.get_tensor(name) for name in tensors.keys()})
        logger.info("%s from %s", what, path)
    from_gguf = read_tensors(gguf_path, list(GGUF_TENSORS))
    for name, tensor in from_gguf.items():
        target = GGUF_TENSORS[name]
        if tensor.shape != expected[target]:
            raise ValueError(f"{name} of the GGUF has shape {tuple(tensor.shape)}, the model's {target} {tuple(expected[target])}")
        state[target] = tensor.to(device)
    if from_gguf:
        logger.info("%s from %s", ", ".join(GGUF_TENSORS[name] for name in from_gguf), gguf_path.parent)
    if path_or_repo is not None:
        # The rest from the checkpoint; what the GGUF repository gave is not read again.
        by_file: dict[str, list[str]] = {}
        for name, file in _weight_map(directory).items():
            if not _in_gguf(name) and name not in state:
                by_file.setdefault(file, []).append(name)
        for file, names in by_file.items():
            with safe_open(str(directory / file), "pt", device=str(device)) as tensors:
                state.update({name: tensors.get_tensor(name) for name in names})
    model.load_state_dict(state, strict=True, assign=True)
    model.to(device=device, dtype=dtype)
    model.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    return model.eval().requires_grad_(False)
