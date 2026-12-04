# haru_llama

<!-- This README is also the project description on PyPI, where relative links do not resolve. Link to other files in the repository with absolute GitHub URLs. -->

Haru-122B-A10B-Preview on a machine whose GPU cannot hold it: the language
model runs in [llama.cpp](https://github.com/ggml-org/llama.cpp) from
[`Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF),
with most of its routed experts in host memory
and computed on the CPU, and everything else on the GPU. The audio side (projectors,
MeanFlow head, codec), sampling, the web demo and the offline command are
those of [`haru`](https://github.com/higurashi-ai/Haru/blob/main/haru/README.md). Everything
comes from the GGUF repository: each build has the token embedding and output
layer it was trained with (in the GGUF) and its MeanFlow head and audio
projections (`*-audio.safetensors` next to the GGUF); the configuration, the
tokenizer and the audio codec (`codec.safetensors`) are at the top, shared by
the builds.

## Install

```bash
pip install -e ../haru -e .          # from this directory
python -m haru_llama.build           # llama.cpp with the router-bias patch, built with CUDA
```

The build fetches llama.cpp at a fixed commit, applies two patches in
[`csrc`](https://github.com/higurashi-ai/Haru/tree/main/haru_llama/haru_llama/csrc) (the router
bias, see below, and `hidden_states_only.patch`, which ends the graph at the final norm: Haru
computes the text logits itself, with the output layer it reads from the GGUF, so llama.cpp neither computes nor loads it)
and writes `libharu_llama.so` to `~/.cache/haru_llama` (`--home` or
`HARU_LLAMA_HOME` to change it). It needs git, CMake, a C++ compiler and the
CUDA toolkit. `--cuda-architectures` defaults to the GPUs of the machine.

## Run

```bash
haru-llama-server                                  # web demo on http://localhost:8998
haru-llama-inference user.wav reply.wav --reference voice.wav --system-prompt "..."
```

They take the options of `haru-server` and `haru-inference`, plus:

| Option | |
| --- | --- |
| `--gguf` | GGUF file, directory or repository (default: `higurashi-ai/Haru-122B-A10B-Preview-GGUF`) |
| `--quant` | folder of the repository (or directory) to load: `NVFP4` (default) or `IQ2_S-IQ4_XS`, see [Memory](#memory) |
| `--hf-repo`, `--model` | optional: a Haru checkpoint to take the configuration, tokenizer and the parts around the layers from; the files of the GGUF repository still replace what they hold |
| `--threads` | CPU threads for the experts (default: all usable CPUs) |
| `--context` | positions of one conversation, prompt and frames (default: 32768, about an hour) |
| `--gpu-expert-layers` | layers whose routed experts go to the GPU instead of host memory (default: 3), see [Memory](#memory) |

In Python:

```python
from haru import DuplexSession
from haru_llama import load_model

model = load_model()            # the defaults above; load_model(quant="IQ2_S-IQ4_XS") etc.
session = DuplexSession(model, system_prompt=card, reference=voice)
```

## Memory

The repository has two builds, in folders chosen with `--quant`:

| `--quant` | File size | Routed experts |
| --- | --- | --- |
| `NVFP4` (default) | 72.3 GiB | NVFP4, from quantization-aware training; 60.75 GiB, 1.27 GiB per layer |
| `IQ2_S-IQ4_XS` | 48.5 GiB | IQ2_S (gate / up) and IQ4_XS (down), from quantization-aware training; 42.2 GiB, 0.88 GiB per layer |

Use NVFP4 if the machine has the memory for it: it is the closer one to the
bfloat16 model. IQ2_S-IQ4_XS is for machines that cannot hold it.

By default the experts of the first 3 layers are on the GPU and the other 45
in host memory; `--gpu-expert-layers` moves the split:

| `--quant` | `--gpu-expert-layers` | GPU memory | Experts in host memory |
| --- | --- | --- | --- |
| `NVFP4` | 0 | about 16.5 GiB | 60.75 GiB |
| `NVFP4` | 3 (default) | about 20.3 GiB | 57 GiB |
| `NVFP4` | 4 | about 21.6 GiB | 56 GiB |
| `IQ2_S-IQ4_XS` | 3 (default) | about 14 GiB | 39.6 GiB |

Each extra layer moves one layer of experts from host memory to the GPU. The
default fits a 24 GB GPU such as an RTX 4090 with some room; raise it on a
larger GPU, lower it (down to 0) if loading or the first frames run out of
GPU memory. The GPU memory figures include the audio side and the attention
cache for the default `--context`.

## Requirements

- Host memory for the experts: they are memory-mapped from the GGUF, so the
  pages in use must fit in RAM to avoid reading from disk every frame.
- A CUDA GPU for the rest: attention, linear-attention and shared-expert
  layers, the embeddings and the audio side.
- Many CPU cores and memory bandwidth: every frame reads the 8 experts chosen
  per layer.

One conversation runs at a time (`--max-sessions 1`).

## Router bias

The model chooses its 8 of 256 experts by the router logits plus a learned
bias, and mixes them with the softmax of the unbiased logits. llama.cpp does
not read that bias for this architecture; the patch adds it. The GGUF holds
the bias of the dialogue task, the one Haru uses.

## What differs from the PyTorch and vLLM backends

- llama.cpp quantizes the inputs of the NVFP4 experts itself (8-bit on the
  CPU); training used a calibrated scale per expert. Expect small numerical
  differences.
- The attention cache is kept in bfloat16.
