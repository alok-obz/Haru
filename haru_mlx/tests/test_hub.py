"""Checkpoints this package cannot run are rejected before their weights are downloaded."""

import json

import pytest

from haru_mlx.hub import check_supported


def test_dense_checkpoint_is_accepted(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"lm": {"model_type": "qwen3_5_text"}}))
    check_supported(str(tmp_path))


def test_mixture_of_experts_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"router_bias": {"layers": 48}}))
    with pytest.raises(ValueError, match="mixture-of-experts"):
        check_supported(str(tmp_path))
