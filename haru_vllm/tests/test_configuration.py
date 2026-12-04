"""Checkpoint configuration as vLLM reads it (no vLLM needed)."""

import pytest
from haru_vllm.configuration import HaruVllmConfig, expert_quantization

NVFP4 = {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16,
         "quantized_modules": ["lm.layers.*.mlp.experts.*.{gate,up,down}_proj"]}


def test_only_the_experts_are_quantized():
    quantization = expert_quantization(NVFP4, 2)
    assert quantization["quant_algo"] == "MIXED_PRECISION"
    assert list(quantization["quantized_layers"]) == [f"model.layers.{i}.mlp.experts.0.gate_proj" for i in range(2)]
    assert expert_quantization(quantization, 2) == quantization


def test_quantization_is_converted_whenever_it_is_set():
    config = HaruVllmConfig(lm={"model_type": "qwen3_5_moe_text", "num_hidden_layers": 2}, quantization_config=NVFP4)
    assert config.quantization_config["quant_algo"] == "MIXED_PRECISION"
    config.quantization_config = NVFP4
    assert config.quantization_config["quant_algo"] == "MIXED_PRECISION"


def test_other_quantized_modules_are_rejected():
    with pytest.raises(ValueError):
        expert_quantization({**NVFP4, "quantized_modules": ["lm.layers.*.mlp.shared_expert.up_proj"]}, 2)


@pytest.mark.parametrize("kind", ["qwen3_5_text", "qwen3_5_moe_text"])
def test_backbone_config_round_trip(kind):
    config = HaruVllmConfig(lm={"model_type": kind, "hidden_size": 64, "num_hidden_layers": 2})
    again = HaruVllmConfig.from_dict(config.to_dict())
    assert again.get_text_config().model_type == kind
    assert again.haru.hidden_size == 64
