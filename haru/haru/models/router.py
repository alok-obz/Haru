"""Mixture-of-experts routing with a per-expert bias.

The bias is added to the router logits only to choose the experts; their
mixture weights come from the unbiased logits. Both are computed in float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter


def biased_topk(
    hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``hidden [N, H]``, router ``weight [E, H]``, ``bias [E]`` -> logits ``[N, E]``, mixture weights and experts ``[N, k]``."""
    logits = F.linear(hidden.float(), weight.float())
    experts = torch.topk(logits + bias.float(), top_k, dim=-1, sorted=False).indices
    return logits, logits.gather(-1, experts).softmax(-1), experts


class BiasedTopKRouter(Qwen3_5MoeTopKRouter):
    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        logits, scores, experts = biased_topk(hidden_states, self.weight, self.expert_bias, self.top_k)
        return logits, scores.to(hidden_states.dtype), experts
