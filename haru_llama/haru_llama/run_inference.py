"""Offline inference with the language model in llama.cpp: ``haru-llama-inference``.

Takes the options of ``haru-inference`` (except ``--device``) plus those of the GGUF.
"""

from __future__ import annotations

from haru.run_inference import build_parser as haru_parser
from haru.run_inference import run

from .model import load_model
from .server import add_llama_arguments


def main(argv: list[str] | None = None) -> None:
    parser = haru_parser()
    parser.prog = "haru-llama-inference"
    add_llama_arguments(parser)
    args = parser.parse_args(argv)
    if args.device:
        parser.error("--device does not apply: llama.cpp keeps the experts in host memory, the rest on CUDA")
    model = load_model(
        args.model or args.hf_repo, args.gguf, args.quant, threads=args.threads, context=args.context,
        gpu_expert_layers=args.gpu_expert_layers,
    )
    run(args, model)


if __name__ == "__main__":
    main()
