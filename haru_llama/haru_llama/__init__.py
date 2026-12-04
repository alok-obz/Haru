"""Haru with its language model in llama.cpp: the experts in host memory, the rest on the GPU.

    python -m haru_llama.build      # once: llama.cpp with the router-bias patch
    haru-llama-server               # web demo on http://localhost:8998

For Haru-122B-A10B-Preview-NVFP4 on a machine whose GPU cannot hold its 80 GB.
"""

__version__ = "0.2.0"

__all__ = ["LlamaHaruModel", "load_model"]


def __getattr__(name: str):
    # Imported on first use, so that `python -m haru_llama.build` needs neither torch nor haru.
    if name in __all__:
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
