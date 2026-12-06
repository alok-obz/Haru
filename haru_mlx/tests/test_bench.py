import numpy as np
import pytest

from haru_mlx.bench import speech_end_seconds

RATE = 24_000


def test_speech_end_is_the_last_loud_window():
    t = np.arange(RATE) / RATE
    clip = np.concatenate([0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(RATE // 2)]).astype(np.float32)
    assert speech_end_seconds(clip) == pytest.approx(1.0, abs=0.02)


def test_silent_clip_ends_at_zero():
    assert speech_end_seconds(np.zeros(RATE, dtype=np.float32)) == 0.0
