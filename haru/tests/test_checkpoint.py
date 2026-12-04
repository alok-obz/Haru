"""Checkpoint layouts, on small random models (CPU): dense or mixture-of-experts backbone, one or several weight files."""

import json
from importlib.util import find_spec

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from haru import DuplexConfig, DuplexSession
from haru.config import HaruConfig
from haru.models.haru import HaruModel
from haru.models.loaders import _layer_devices, load_model
from haru.models.router import biased_topk

LM = {
    "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
    "head_dim": 16, "hidden_act": "silu", "rms_norm_eps": 1e-6, "full_attention_interval": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"], "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default"},
    "eos_token_id": 0,
}
DENSE = {"model_type": "qwen3_5_text", "intermediate_size": 64, "tie_word_embeddings": True}
MOE = {
    "model_type": "qwen3_5_moe_text", "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
    "num_experts": 8, "num_experts_per_tok": 2, "tie_word_embeddings": False,
}


def make_checkpoint(directory, lm: dict, files: int, biased: bool = False) -> dict:
    config = {
        "model_type": "haru", "pad_token_id": 1, "eop_token_id": 2, "lm": {**LM, **lm},
        "codec": {"base_channels": 4, "encoder_depths": [1] * 7, "decoder_depths": [1] * 7},
        "head": {"hidden_size": 32, "num_layers": 1},
    }
    if biased:
        config["router_bias"] = {"tensor": "lm.layers.N.mlp.expert_bias", "applies_to": "expert selection only"}
    torch.manual_seed(0)
    state = {k: 0.1 * torch.randn(v.shape) for k, v in HaruModel(HaruConfig.from_dict(config)).state_dict().items()}
    state["latent_scale"] = torch.tensor(1.0)
    stored = {k.replace(".gate.expert_bias", ".expert_bias"): v for k, v in state.items()}
    (directory / "config.json").write_text(json.dumps(config))
    Tokenizer(WordLevel({"a": 0}, unk_token="a")).save(str(directory / "tokenizer.json"))
    if files == 1:
        save_file(stored, str(directory / "model.safetensors"))
        return state
    weight_map = {}
    for i in range(files):
        name = f"model-{i + 1:05d}-of-{files:05d}.safetensors"
        part = {k: stored[k] for k in sorted(stored)[i::files]}
        save_file(part, str(directory / name))
        weight_map.update(dict.fromkeys(part, name))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return state


@pytest.mark.skipif(find_spec("fla") is not None, reason="fla kernels do not run on the CPU")
@pytest.mark.parametrize("lm, biased", [(DENSE, False), (MOE, False), (MOE, True)], ids=["dense", "moe", "biased"])
@pytest.mark.parametrize("files", [1, 3])
def test_loads_and_runs(tmp_path, lm, biased, files):
    state = make_checkpoint(tmp_path, lm, files, biased)
    model = load_model(str(tmp_path), device="cpu", dtype=torch.float32)
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    session = DuplexSession(model, config=DuplexConfig(seed=0, max_frames=3))
    frames = [session.start()]
    while not frames[-1].done:
        frames.append(session.step(np.zeros(3200, dtype=np.float32)))
    assert all(np.isfinite(frame.audio).all() for frame in frames)


def test_untied_output_embedding_is_used(tmp_path):
    make_checkpoint(tmp_path, MOE, 1)
    model = load_model(str(tmp_path), device="cpu", dtype=torch.float32)
    hidden = torch.randn(1, 32)
    logits = model.logits(hidden)
    assert torch.equal(logits, hidden @ model.lm_head.weight.T)
    tokens = torch.tensor([1, 2])
    assert torch.allclose(model.logits_fp32(hidden, tokens), logits[:, tokens], atol=1e-5)


def test_expert_bias_selects_but_does_not_weigh():
    hidden, weight = torch.eye(1, 4), torch.zeros(4, 4)
    weight[:, 0] = torch.tensor([3.0, 2.0, 1.0, 0.0])
    _, weights, experts = biased_topk(hidden, weight, torch.tensor([0.0, 0.0, 0.0, 10.0]), 2)
    chosen = dict(zip(experts[0].tolist(), weights[0].tolist()))
    assert set(chosen) == {0, 3}
    assert chosen[0] == pytest.approx(torch.tensor([3.0, 0.0]).softmax(0)[0].item())


def test_layers_are_spread_in_order():
    devices = [torch.device("cuda", i) for i in range(4)]
    assert [d.index for d in _layer_devices(6, devices)] == [0, 0, 1, 2, 2, 3]
    assert [d.index for d in _layer_devices(48, devices)] == [i // 12 for i in range(48)]
