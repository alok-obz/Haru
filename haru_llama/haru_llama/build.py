"""Build the llama.cpp library of haru_llama: ``python -m haru_llama.build``.

Fetches llama.cpp at the commit the router-bias patch was made for, applies
the patches in ``csrc`` and builds ``libharu_llama.so`` with CUDA. Needs git, CMake, a C++
compiler and the CUDA toolkit (``nvcc``).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from importlib import resources
from pathlib import Path

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_CPP_COMMIT = "66a3b01b0a243f119b144abfa7122b1677ea9114"
LIBRARY = "libharu_llama.so"
# Applied in this order: the router bias of the model, then skipping the LM head
# when only hidden states are wanted (Haru computes the logits itself).
PATCHES = ("router_bias.patch", "hidden_states_only.patch")


def default_home() -> Path:
    """Where the source and the library go: ``$HARU_LLAMA_HOME``, else ``~/.cache/haru_llama``."""
    return Path(os.environ.get("HARU_LLAMA_HOME", Path.home() / ".cache" / "haru_llama")).expanduser()


def library_path() -> Path:
    """The built library: ``$HARU_LLAMA_LIB``, else the one in :func:`default_home`."""
    return Path(os.environ.get("HARU_LLAMA_LIB", default_home() / LIBRARY)).expanduser()


def _run(*command: str | Path, cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], cwd=cwd, check=True)


def fetch(source: Path) -> None:
    """llama.cpp at :data:`LLAMA_CPP_COMMIT` in ``source``, with :data:`PATCHES` applied."""
    if not (source / ".git").is_dir():
        source.mkdir(parents=True, exist_ok=True)
        _run("git", "init", "-q", cwd=source)
        _run("git", "remote", "add", "origin", LLAMA_CPP_REPO, cwd=source)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source, capture_output=True, text=True).stdout.strip()
    if head != LLAMA_CPP_COMMIT:
        _run("git", "fetch", "-q", "--depth", "1", "origin", LLAMA_CPP_COMMIT, cwd=source)
        _run("git", "checkout", "-q", "--detach", LLAMA_CPP_COMMIT, cwd=source)
    for name in PATCHES:
        with resources.as_file(resources.files("haru_llama") / "csrc" / name) as patch:
            applied = subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=source, capture_output=True)
            if applied.returncode != 0:
                _run("git", "apply", patch, cwd=source)


def build(home: Path, cuda_architectures: str, jobs: int | None) -> Path:
    source, build_dir = home / "llama.cpp", home / "build"
    fetch(source)
    with resources.as_file(resources.files("haru_llama") / "csrc") as csrc:
        _run(
            "cmake", "-S", csrc, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release",
            f"-DLLAMA_CPP_DIR={source}", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_architectures}",
        )
        _run("cmake", "--build", build_dir, "--target", "haru_llama", "-j", str(jobs or os.cpu_count() or 4))
    library = home / LIBRARY
    shutil.copy2(build_dir / LIBRARY, library)
    return library


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m haru_llama.build", description=__doc__.split("\n\n")[0])
    parser.add_argument("--home", type=Path, default=default_home(), help="directory for the source, build and library")
    parser.add_argument(
        "--cuda-architectures", default="native",
        help="CUDA architectures to compile for (default: the GPUs of this machine), e.g. 89 or 89;120",
    )
    parser.add_argument("--jobs", type=int, help="parallel compile jobs (default: all CPUs)")
    args = parser.parse_args(argv)
    library = build(args.home.expanduser(), args.cuda_architectures, args.jobs)
    print(f"built {library}")
    if library != library_path():
        print(f"set HARU_LLAMA_LIB={library} (or HARU_LLAMA_HOME={args.home}) to use it")


if __name__ == "__main__":
    main()
