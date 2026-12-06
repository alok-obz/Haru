"""Barge-in: hold the model silent while the user speaks, with TEN VAD on the microphone.

The model decides turn-taking itself and can talk over the user. With barge-in on,
the server runs TEN VAD (https://github.com/TEN-framework/ten-vad) on the user's
audio; once speech has lasted ``onset_ms`` the session is held (its text is
forced to padding and its outgoing audio fades out), and ``release_ms`` of
silence lets it go so the model can answer. Use headphones: without echo
cancellation the model's own voice from the speakers reaches the microphone and
holds it too.

TEN VAD is an optional dependency, licensed Apache 2.0 with additional
conditions (see its LICENSE):

    pip install "git+https://github.com/TEN-framework/ten-vad.git"
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VAD_SAMPLE_RATE = 16_000
VAD_HOP = 256  # 16 ms at 16 kHz, one of TEN VAD's optimized hop sizes


@dataclass
class BargeInConfig:
    threshold: float = 0.5  # TEN VAD speech probability
    onset_ms: float = 160.0  # speech this long holds the model (shorter sounds, such as clicks, do not)
    release_ms: float = 480.0  # silence this long releases it


class BargeIn:
    """Feed microphone audio as it arrives; ``holding`` says whether the model must stay silent."""

    def __init__(self, sample_rate: int, config: BargeInConfig | None = None):
        if sample_rate % VAD_SAMPLE_RATE:
            raise ValueError(f"the microphone rate must be a multiple of {VAD_SAMPLE_RATE} Hz, got {sample_rate}")
        try:
            from ten_vad import TenVad
        except ImportError as error:
            raise RuntimeError(
                'barge-in needs TEN VAD: pip install "git+https://github.com/TEN-framework/ten-vad.git"'
            ) from error
        self.config = config or BargeInConfig()
        self._vad = TenVad(hop_size=VAD_HOP, threshold=self.config.threshold)
        self._ratio = sample_rate // VAD_SAMPLE_RATE
        hop_ms = 1000 * VAD_HOP / VAD_SAMPLE_RATE
        self._onset_hops = max(1, round(self.config.onset_ms / hop_ms))
        self._release_hops = max(1, round(self.config.release_ms / hop_ms))
        self._pending = np.zeros(0, dtype=np.float32)
        self._speech = 0  # consecutive speech hops
        self._silence = 0  # consecutive silent hops
        self.holding = False
        self.holds = 0  # times the model was held
        self.last_speech_at: float | None = None  # arrival time of the last speech hop

    def feed(self, pcm: np.ndarray, at: float | None = None) -> None:
        """Mono float32 audio at the rate given to the constructor, any length.

        ``at``: when the audio arrived (``time.perf_counter()``), kept for speech hops.
        """
        x = np.concatenate([self._pending, np.asarray(pcm, dtype=np.float32).reshape(-1)])
        block = self._ratio * VAD_HOP
        whole = len(x) // block * block
        self._pending = x[whole:]
        if not whole:
            return
        # Means of `ratio` samples: a box low-pass and decimation, enough for a VAD.
        hops = x[:whole].reshape(-1, self._ratio).mean(axis=1).reshape(-1, VAD_HOP)
        for hop in np.clip(hops * 32767, -32768, 32767).astype(np.int16):
            _, flag = self._vad.process(hop)
            if flag and at is not None:
                self.last_speech_at = at
            self._update(bool(flag))

    def _update(self, speech: bool) -> None:
        if speech:
            self._speech += 1
            self._silence = 0
            if not self.holding and self._speech >= self._onset_hops:
                self.holding = True
                self.holds += 1
        else:
            self._silence += 1
            self._speech = 0
            if self.holding and self._silence >= self._release_hops:
                self.holding = False


class Fader:
    """Fades the model's outgoing audio to silence while held and back after, one ramp per frame."""

    def __init__(self) -> None:
        self.gain = 1.0

    def apply(self, audio: np.ndarray, holding: bool) -> np.ndarray:
        target = 0.0 if holding else 1.0
        if self.gain == target == 1.0:
            return audio
        ramp = np.linspace(self.gain, target, len(audio), dtype=np.float32)
        self.gain = target
        return audio * ramp
