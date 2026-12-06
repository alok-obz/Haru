import sys
import types

import numpy as np
import pytest

from haru_mlx.bargein import VAD_HOP, VAD_SAMPLE_RATE, BargeIn, BargeInConfig, Fader

RATE = 48_000


class LoudnessVad:
    """Stands in for TEN VAD: speech is a hop louder than -30 dBFS."""

    def __init__(self, hop_size: int, threshold: float):
        assert hop_size == VAD_HOP
        self.calls = 0

    def process(self, hop: np.ndarray):
        assert hop.dtype == np.int16 and hop.shape == (VAD_HOP,)
        self.calls += 1
        rms = np.sqrt(np.mean((hop / 32768.0) ** 2))
        return float(rms), int(rms > 0.03)


@pytest.fixture
def fake_vad(monkeypatch):
    monkeypatch.setitem(sys.modules, "ten_vad", types.SimpleNamespace(TenVad=LoudnessVad))


def seconds(value: float, loud: bool) -> np.ndarray:
    t = np.arange(int(value * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t) if loud else np.zeros_like(t)).astype(np.float32)


def test_holds_after_onset_and_releases_after_silence(fake_vad):
    barge = BargeIn(RATE, BargeInConfig(onset_ms=160, release_ms=480))
    barge.feed(seconds(0.1, loud=True))
    assert not barge.holding  # shorter than the onset
    barge.feed(seconds(0.1, loud=True))
    assert barge.holding and barge.holds == 1
    barge.feed(seconds(0.3, loud=False))
    assert barge.holding  # shorter than the release
    barge.feed(seconds(0.3, loud=False))
    assert not barge.holding


def test_short_sounds_do_not_hold(fake_vad):
    barge = BargeIn(RATE, BargeInConfig(onset_ms=160))
    for _ in range(5):
        barge.feed(seconds(0.08, loud=True))
        barge.feed(seconds(0.08, loud=False))
    assert not barge.holding and barge.holds == 0


def test_feeds_whole_hops_at_16_khz_across_odd_chunks(fake_vad):
    barge = BargeIn(RATE)
    audio = seconds(1.0, loud=False)
    for chunk in np.array_split(audio, 37):  # uneven pieces, as from Core Audio
        barge.feed(chunk)
    assert barge._vad.calls == RATE // (RATE // VAD_SAMPLE_RATE) // VAD_HOP  # 62 hops in 1 s


def test_rejects_a_rate_it_cannot_decimate(fake_vad):
    with pytest.raises(ValueError):
        BargeIn(44_100)


def test_says_how_to_install_ten_vad(monkeypatch):
    monkeypatch.setitem(sys.modules, "ten_vad", None)
    with pytest.raises(RuntimeError, match="ten-vad"):
        BargeIn(RATE)


def test_real_ten_vad_ignores_silence():
    pytest.importorskip("ten_vad")
    barge = BargeIn(RATE)
    barge.feed(seconds(1.0, loud=False))
    assert not barge.holding


def test_fader_ramps_down_while_held_and_back_up():
    fader = Fader()
    frame = np.ones(3200, dtype=np.float32)
    assert fader.apply(frame, holding=False) is frame
    down = fader.apply(frame, holding=True)
    assert down[0] == pytest.approx(1.0) and down[-1] == pytest.approx(0.0)
    assert not fader.apply(frame, holding=True).any()
    up = fader.apply(frame, holding=False)
    assert up[0] == pytest.approx(0.0) and up[-1] == pytest.approx(1.0)


def test_held_session_only_pads(checkpoint):
    from haru_mlx.models.haru import HaruModel
    from haru_mlx.session import DuplexSession

    model = HaruModel.from_pretrained(str(checkpoint))
    session = DuplexSession(model, system_prompt="You are a friendly assistant.")
    session.start()
    session.hold = True
    silence = np.zeros(model.config.frame_samples, dtype=np.float32)
    tokens = {session.step(silence).token for _ in range(8)}
    assert tokens == {model.config.pad_token_id}
