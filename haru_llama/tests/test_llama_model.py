"""LlamaHaruModel against HaruModel on a small random checkpoint (CPU, no llama.cpp).

The engine's llama.cpp call is replaced by the PyTorch layers of the same
checkpoint, so a conversation must come out exactly as with ``haru``.
"""

import json
import struct
from importlib.util import find_spec

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

import haru_llama.model as llama_model
from haru import DuplexConfig, DuplexSession
from haru.config import HaruConfig
from haru.models.loaders import load_model as load_haru
from haru.models.haru import HaruModel
from haru_llama.engine import LlamaEngine
from haru_llama.gguf_tensors import read_tensors

# The fla kernels of the linear-attention layers need a GPU.
pytestmark = pytest.mark.skipif(find_spec("fla") is not None, reason="fla is installed: its kernels do not run on CPU")

CONFIG = {
    "model_type": "haru", "pad_token_id": 1, "eop_token_id": 2,
    "router_bias": {"tensor": "lm.layers.N.mlp.expert_bias", "applies_to": "expert selection only"},
    "lm": {
        "model_type": "qwen3_5_moe_text", "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 4,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "full_attention_interval": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
        "num_experts": 8, "num_experts_per_tok": 2, "tie_word_embeddings": False, "eos_token_id": 0,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default"},
    },
    "codec": {"base_channels": 4, "encoder_depths": [1] * 7, "decoder_depths": [1] * 7},
    "head": {"hidden_size": 32, "num_layers": 1},
}


class ReferenceEngine(LlamaEngine):
    """A LlamaEngine whose positions run through the PyTorch layers of a HaruModel."""

    def __init__(self, reference: HaruModel, batch: int):
        self.reference, self.hidden_size, self.context, self.batch = reference, reference.config.hidden_size, 256, batch
        self._handle, self._current, self.calls = None, None, []

    def _reset(self) -> None:
        self._cache, self._next = self.reference.new_cache(), 0

    def _forward(self, x: np.ndarray, start: int) -> np.ndarray:
        assert start == self._next and len(x) <= self.batch
        self._next += len(x)
        self.calls.append(len(x))
        return self.reference(torch.from_numpy(x)[None], self._cache)[0].numpy()


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    state = {k: 0.1 * torch.randn(v.shape) for k, v in HaruModel(HaruConfig.from_dict(CONFIG)).state_dict().items()}
    state["latent_scale"] = torch.tensor(1.0)
    stored = {k.replace(".gate.expert_bias", ".expert_bias"): v for k, v in state.items()}
    # Layers and the rest in separate files, as in the released checkpoints.
    files = {"model-00001-of-00002.safetensors": {k: v for k, v in stored.items() if k.startswith("lm.layers.")}}
    files["model-00002-of-00002.safetensors"] = {k: v for k, v in stored.items() if not k.startswith("lm.layers.")}
    weight_map = {}
    for name, part in files.items():
        save_file(part, str(tmp_path / name))
        weight_map.update(dict.fromkeys(part, name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    Tokenizer(WordLevel({"a": 0}, unk_token="a")).save(str(tmp_path / "tokenizer.json"))
    return tmp_path


def load_pair(checkpoint, monkeypatch, batch=3):
    reference = load_haru(str(checkpoint), device="cpu", dtype=torch.float32)
    engine = ReferenceEngine(reference, batch)
    monkeypatch.setattr(llama_model, "LlamaEngine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(llama_model, "resolve_gguf", lambda *args, **kwargs: "unused.gguf")
    monkeypatch.setattr(llama_model, "read_tensors", lambda *args, **kwargs: {})
    model = llama_model.load_model(str(checkpoint), "unused", device="cpu", dtype=torch.float32)
    return reference, model, engine


def test_conversation_matches_haru(checkpoint, monkeypatch):
    reference, model, engine = load_pair(checkpoint, monkeypatch)
    assert len(model.lm.layers) == 0
    rng = np.random.default_rng(0)
    voice = (0.1 * rng.standard_normal(24000)).astype(np.float32)
    user = (0.1 * rng.standard_normal((6, 3200))).astype(np.float32)
    frames = {}
    for name, m in (("haru", reference), ("llama", model)):
        session = DuplexSession(m, "hello", voice, DuplexConfig(seed=3, dry=None))
        frames[name] = [session.start()] + [session.step(u) for u in user]
    assert [f.token for f in frames["haru"]] == [f.token for f in frames["llama"]]
    for a, b in zip(frames["haru"], frames["llama"]):
        np.testing.assert_allclose(a.audio, b.audio, atol=1e-5)
    # The prompt went in chunks of the engine's batch, then one position per frame.
    assert max(engine.calls) == 3 and engine.calls[-6:] == [1] * 6


def test_one_conversation_at_a_time(checkpoint, monkeypatch):
    _, model, _ = load_pair(checkpoint, monkeypatch)
    first = model.new_cache()
    model.new_cache()
    with pytest.raises(RuntimeError, match="one conversation at a time"):
        model(torch.zeros(1, 1, 32), first)


def test_resolve_gguf_picks_the_quant_folder(tmp_path):
    for folder in ("NVFP4", "IQ2_S-IQ4_XS"):
        (tmp_path / folder).mkdir()
        for part in (2, 1):
            (tmp_path / folder / f"model-{folder}-0000{part}-of-00002.gguf").touch()
    assert llama_model.resolve_gguf(str(tmp_path)).name == "model-NVFP4-00001-of-00002.gguf"
    assert llama_model.resolve_gguf(str(tmp_path), "IQ2_S-IQ4_XS").parent.name == "IQ2_S-IQ4_XS"
    assert llama_model.resolve_gguf(str(tmp_path / "NVFP4"), "IQ2_S-IQ4_XS").parent.name == "NVFP4"
    with pytest.raises(FileNotFoundError, match="IQ2_S-IQ4_XS, NVFP4"):
        llama_model.resolve_gguf(str(tmp_path), "Q4_K")


def test_audio_weights_next_to_the_gguf_replace_the_checkpoints(checkpoint, monkeypatch, tmp_path_factory):
    folder = tmp_path_factory.mktemp("IQ2_S-IQ4_XS")
    gguf = folder / "model-00001-of-00002.gguf"
    gguf.touch()
    with safe_open(str(checkpoint / "model-00002-of-00002.safetensors"), "pt") as stored:
        audio = {k: stored.get_tensor(k) + 1 for k in stored.keys() if k.startswith(("head.", "model_audio_proj.", "user_audio_proj."))}
    save_file(audio, str(folder / "model-audio.safetensors"))
    reference = load_haru(str(checkpoint), device="cpu", dtype=torch.float32)
    monkeypatch.setattr(llama_model, "LlamaEngine", lambda *args, **kwargs: ReferenceEngine(reference, 3))
    monkeypatch.setattr(llama_model, "resolve_gguf", lambda *args, **kwargs: gguf)
    monkeypatch.setattr(llama_model, "read_tensors", lambda *args, **kwargs: {})
    state = llama_model.load_model(str(checkpoint), "unused", device="cpu", dtype=torch.float32).state_dict()
    for name, value in audio.items():
        torch.testing.assert_close(state[name], value)
    torch.testing.assert_close(state["lm.embed_tokens.weight"], reference.state_dict()["lm.embed_tokens.weight"])


def write_gguf(path, tensors, values=()):
    """A minimal GGUF file: string metadata ``values`` and bfloat16 or float32 ``tensors``."""
    def string(text):
        return struct.pack("<Q", len(text.encode())) + text.encode()
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(values) + 1)
    header += string("general.alignment") + struct.pack("<II", 4, 32)
    for key, value in values:
        header += string(key) + struct.pack("<I", 8) + string(value)
    data, infos = b"", b""
    for name, tensor in tensors.items():
        kind = {torch.bfloat16: 30, torch.float32: 0}[tensor.dtype]
        infos += string(name) + struct.pack("<I", tensor.dim()) + struct.pack(f"<{tensor.dim()}Q", *tensor.shape[::-1])
        infos += struct.pack("<IQ", kind, len(data))
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        data += raw + bytes(-len(raw) % 32)
    body = header + infos
    path.write_bytes(body + bytes(-len(body) % 32) + data)


def test_read_tensors_from_a_split_gguf(tmp_path):
    torch.manual_seed(0)
    embed, output = torch.randn(6, 4).bfloat16(), torch.randn(6, 4).bfloat16()
    write_gguf(tmp_path / "m-00001-of-00002.gguf", {"blk.0.norm": torch.randn(4)}, [("general.name", "m")])
    write_gguf(tmp_path / "m-00002-of-00002.gguf", {"output.weight": output, "token_embd.weight": embed})
    found = read_tensors(tmp_path / "m-00001-of-00002.gguf", ["token_embd.weight", "output.weight", "missing"])
    assert set(found) == {"token_embd.weight", "output.weight"}
    torch.testing.assert_close(found["token_embd.weight"], embed, rtol=0, atol=0)
    torch.testing.assert_close(found["output.weight"], output, rtol=0, atol=0)


def test_embedding_and_output_layer_come_from_the_gguf(checkpoint, monkeypatch, tmp_path_factory):
    folder = tmp_path_factory.mktemp("gguf")
    embed, output = torch.randn(64, 32).bfloat16(), torch.randn(64, 32).bfloat16()
    write_gguf(folder / "m.gguf", {"token_embd.weight": embed, "output.weight": output})
    reference = load_haru(str(checkpoint), device="cpu", dtype=torch.float32)
    monkeypatch.setattr(llama_model, "LlamaEngine", lambda *args, **kwargs: ReferenceEngine(reference, 3))
    monkeypatch.setattr(llama_model, "resolve_gguf", lambda *args, **kwargs: folder / "m.gguf")
    state = llama_model.load_model(str(checkpoint), "unused", device="cpu", dtype=torch.float32).state_dict()
    torch.testing.assert_close(state["lm.embed_tokens.weight"], embed.float(), rtol=0, atol=0)
    torch.testing.assert_close(state["lm_head.weight"], output.float(), rtol=0, atol=0)
    torch.testing.assert_close(state["latent_scale"], reference.state_dict()["latent_scale"])


def test_codec_at_the_top_of_the_repository_replaces_the_checkpoints(checkpoint, monkeypatch, tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "NVFP4").mkdir()
    gguf = repo / "NVFP4" / "m.gguf"
    gguf.touch()
    with safe_open(str(checkpoint / "model-00002-of-00002.safetensors"), "pt") as stored:
        codec = {k: stored.get_tensor(k) + 1 for k in stored.keys() if k.startswith("codec.")}
    save_file(codec, str(repo / "codec.safetensors"))
    reference = load_haru(str(checkpoint), device="cpu", dtype=torch.float32)
    monkeypatch.setattr(llama_model, "LlamaEngine", lambda *args, **kwargs: ReferenceEngine(reference, 3))
    monkeypatch.setattr(llama_model, "resolve_gguf", lambda *args, **kwargs: gguf)
    monkeypatch.setattr(llama_model, "read_tensors", lambda *args, **kwargs: {})
    state = llama_model.load_model(str(checkpoint), "unused", device="cpu", dtype=torch.float32).state_dict()
    for name, value in codec.items():
        torch.testing.assert_close(state[name], value)
    torch.testing.assert_close(state["lm_head.weight"], reference.state_dict()["lm_head.weight"])


def test_the_gguf_repository_alone(checkpoint, monkeypatch, tmp_path_factory):
    """Configuration, tokenizer, codec, audio parts, embedding and output layer, all from the GGUF repository."""
    reference = load_haru(str(checkpoint), device="cpu", dtype=torch.float32)
    stored = {}
    with safe_open(str(checkpoint / "model-00002-of-00002.safetensors"), "pt") as file:
        stored = {k: file.get_tensor(k) for k in file.keys()}
    repo = tmp_path_factory.mktemp("repo")
    for name in ("config.json", "tokenizer.json"):
        (repo / name).write_bytes((checkpoint / name).read_bytes())
    save_file({k: v for k, v in stored.items() if k.startswith(("codec.", "latent_"))}, str(repo / "codec.safetensors"))
    (repo / "NVFP4").mkdir()
    audio = ("head.", "model_audio_proj.", "user_audio_proj.")
    save_file({k: v for k, v in stored.items() if k.startswith(audio)}, str(repo / "NVFP4" / "m-audio.safetensors"))
    write_gguf(repo / "NVFP4" / "m.gguf", {"token_embd.weight": stored["lm.embed_tokens.weight"], "output.weight": stored["lm_head.weight"]})
    monkeypatch.setattr(llama_model, "LlamaEngine", lambda *args, **kwargs: ReferenceEngine(reference, 3))
    monkeypatch.setattr(llama_model, "resolve_gguf", lambda *args, **kwargs: repo / "NVFP4" / "m.gguf")
    model = llama_model.load_model(gguf="unused", device="cpu", dtype=torch.float32)
    expected = reference.state_dict()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    assert model.tokenizer is not None
    # Without config.json the checkpoint is needed.
    (repo / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="give the Haru checkpoint"):
        llama_model.load_model(gguf="unused", device="cpu", dtype=torch.float32)
