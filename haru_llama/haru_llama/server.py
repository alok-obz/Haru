"""The Haru web demo with the language model in llama.cpp: ``haru-llama-server``.

Takes the options of ``haru-server`` (except ``--backend``, ``--vllm-url``
and ``--device``) plus those of the GGUF.
"""

from __future__ import annotations

import argparse
import logging
import time

from haru.backends import LocalBackend
from haru.server import build_parser as haru_parser
from haru.server import serve

from .engine import DEFAULT_GPU_EXPERT_LAYERS
from .model import DEFAULT_GGUF_REPO, DEFAULT_QUANT, load_model

logger = logging.getLogger(__name__)


class LlamaBackend(LocalBackend):
    """:class:`haru.backends.LocalBackend` with the language model in llama.cpp."""

    def __init__(
        self, model: str | None, gguf: str, threads: int | None = None, context: int = 32768,
        gpu_expert_layers: int = DEFAULT_GPU_EXPERT_LAYERS, quant: str = DEFAULT_QUANT, **kwargs,
    ):
        super().__init__(model, **kwargs)
        self.gguf, self.threads, self.context, self.gpu_expert_layers = gguf, threads, context, gpu_expert_layers
        self.quant = quant

    def _load(self) -> None:
        started = time.perf_counter()
        self.model = load_model(
            self.model_path, self.gguf, self.quant, threads=self.threads, context=self.context,
            gpu_expert_layers=self.gpu_expert_layers,
        )
        logger.info("loaded %s (%s) in %.1f s", self.gguf, self.quant, time.perf_counter() - started)
        if self.warmup_frames > 0:
            self._warm_up()


def add_llama_arguments(parser: argparse.ArgumentParser) -> None:
    """The GGUF options; the Haru checkpoint becomes optional."""
    for action in parser._actions:
        if action.dest == "hf_repo":
            action.help = "a Haru checkpoint to take the configuration, tokenizer and audio parts from (default: none, all from the GGUF repository)"
    group = parser.add_argument_group("llama.cpp")
    group.add_argument("--gguf", default=DEFAULT_GGUF_REPO, help=f"GGUF file, directory or repository (default: {DEFAULT_GGUF_REPO})")
    group.add_argument(
        "--quant", default=DEFAULT_QUANT,
        help=f"folder of the repository or directory to load: NVFP4 or IQ2_S-IQ4_XS (smaller) (default: {DEFAULT_QUANT})",
    )
    group.add_argument("--threads", type=int, help="CPU threads for the experts (default: all usable CPUs)")
    group.add_argument("--context", type=int, default=32768, help="positions of one conversation: prompt and frames")
    group.add_argument(
        "--gpu-expert-layers", type=int, default=DEFAULT_GPU_EXPERT_LAYERS,
        help=f"layers whose routed experts go to the GPU, about 1.3 GiB each in NVFP4, 0.9 GiB in IQ2_S-IQ4_XS (default: {DEFAULT_GPU_EXPERT_LAYERS}); 0 keeps them all in host memory",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = haru_parser()
    parser.prog = "haru-llama-server"
    parser.description = "Haru web demo with the language model in llama.cpp."
    add_llama_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.backend != "local" or args.device:
        parser.error("--backend and --device do not apply: llama.cpp keeps the experts in host memory, the rest on CUDA")
    if args.max_sessions != 1:
        parser.error("llama.cpp runs one conversation at a time: --max-sessions must be 1")
    backend = LlamaBackend(
        args.model or args.hf_repo, args.gguf, args.threads, args.context, args.gpu_expert_layers, args.quant,
        warmup_frames=args.warmup_frames, codec_backend=args.codec_backend, codec_num_stages=args.codec_num_stages,
    )
    serve(parser, args, backend)


if __name__ == "__main__":
    main()
