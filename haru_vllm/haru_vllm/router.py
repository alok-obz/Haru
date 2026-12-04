"""Expert bias of a mixture-of-experts backbone on vLLM's routers."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter

from haru.models.router import biased_topk


def add_expert_bias(layers: nn.ModuleList, top_k: int) -> None:
    """Give every layer an ``expert_bias`` (loaded with the weights) and route with it.

    The experts are chosen here and passed to the MoE kernel, so the kernel must
    take them from outside. Monolithic kernels, such as FlashInfer TRT-LLM (what
    vLLM picks by default on Blackwell), choose the experts themselves and would
    ignore the bias. Use ``moe_backend: triton`` in bfloat16 and
    ``moe_backend: cutlass`` (vLLM's CUTLASS kernels) for NVFP4 experts; the
    FlashInfer NVFP4 kernels would also share one activation scale between all
    experts, where the checkpoint has one per expert.
    """
    for layer in layers:
        mlp, gate, experts = layer.mlp, layer.mlp.gate, layer.mlp.experts
        if experts.is_monolithic:
            raise ValueError("this MoE backend chooses the experts inside its kernel and would ignore the expert "
                             "bias; set moe_backend to triton (bfloat16) or cutlass (NVFP4)")
        count = gate.weight.shape[0]
        mlp.register_buffer("expert_bias", torch.zeros(count, dtype=torch.float32, device=gate.weight.device))
        experts.router = CustomRoutingRouter(
            top_k=top_k, global_num_experts=count, custom_routing_function=partial(_route, mlp)
        )


def _route(
    mlp: nn.Module, hidden_states: torch.Tensor, gating_output: torch.Tensor, topk: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    _, weights, experts = biased_topk(hidden_states, mlp.gate.weight, mlp.expert_bias, topk)
    return weights, experts
