"""Hugging Face config wrapper so vLLM can read a Haru ``config.json``."""

from __future__ import annotations

from typing import Any

from transformers import AutoConfig, PretrainedConfig

from haru.config import HaruConfig
from haru.models.haru import lm_config


def expert_quantization(quantization: dict[str, Any], num_layers: int) -> dict[str, Any]:
    """Quantization config of a checkpoint whose experts alone are NVFP4, in the form vLLM reads.

    vLLM ignores ``quantized_modules`` and would take every layer as NVFP4; its
    mixed-precision config leaves the layers that are not listed unquantized.
    """
    modules = quantization.get("quantized_modules")
    if not modules:
        return quantization
    if quantization.get("quant_algo") != "NVFP4" or not all(".mlp.experts." in name for name in modules):
        raise ValueError(f"unsupported quantization: {quantization.get('quant_algo')} of {modules}")
    recipe = {"quant_algo": "NVFP4", "group_size": int(quantization.get("group_size", 16))}
    return {
        "quant_method": "modelopt",
        **recipe,
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {f"model.layers.{i}.mlp.experts.0.gate_proj": recipe for i in range(num_layers)},
    }


class HaruVllmConfig(PretrainedConfig):
    model_type = "haru"
    sub_configs = {"text_config": AutoConfig}

    def __init__(self, lm: dict[str, Any] | None = None, text_config=None, **kwargs):
        if isinstance(text_config, PretrainedConfig):
            self.text_config = text_config
        else:
            self.text_config = lm_config(dict(text_config or lm or {}))
        self.lm = dict(lm or {})
        super().__init__(**kwargs)

    def __setattr__(self, name: str, value: Any) -> None:
        # On assignment: vLLM sets the entry of config.json again after construction.
        if name == "quantization_config" and value:
            value = expert_quantization(value, self.text_config.num_hidden_layers)
        super().__setattr__(name, value)

    def get_text_config(self, *args, **kwargs) -> PretrainedConfig:
        return self.text_config

    @property
    def haru(self) -> HaruConfig:
        """The checkpoint configuration as the ``haru`` package reads it."""
        params = {k: v for k, v in self.to_dict().items() if k not in ("text_config", "model_type")}
        return HaruConfig.from_dict(params)
