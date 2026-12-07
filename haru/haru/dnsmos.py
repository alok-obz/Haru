"""DNSMOS: a no-reference estimate of speech quality, 1 (bad) to 5 (excellent).

Microsoft's DNSMOS models (https://github.com/microsoft/DNS-Challenge, DNSMOS
folder), as their ``dnsmos_local.py`` runs them:

- P.835 (``sig_bak_ovr.onnx``): ``sig`` speech, ``bak`` background, ``ovrl`` overall.
- P.808 (``model_v8.onnx``, needs librosa): ``p808`` overall.

The audio is scored in 9.01 s windows a second apart and the window scores are
averaged; a shorter clip is repeated to fill one window. The models are
downloaded once to ``~/.cache/haru/dnsmos``. Needs the ``metrics`` extra::

    pip install -e ".[metrics]"
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import numpy as np

DNSMOS_RATE = 16_000
WINDOW_SECONDS = 9.01
HOP_SECONDS = 1.0
MAX_SECONDS = 300.0  # longer audio is scored on its first 5 minutes
MODEL_URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/{}"
P835_MODEL, P808_MODEL = "sig_bak_ovr.onnx", "model_v8.onnx"
CACHE = Path.home() / ".cache" / "haru" / "dnsmos"
# Mapping of the raw P.835 outputs to MOS (dnsmos_local.py, not personalized).
P835_POLY = {
    "sig": np.poly1d([-0.08397278, 1.22083953, 0.0052439]),
    "bak": np.poly1d([-0.13166888, 1.60915514, -0.39604546]),
    "ovrl": np.poly1d([-0.06766283, 1.11546468, 0.04602535]),
}


class Dnsmos:
    """Scores mono float32 audio; build once (it loads the models), call from any one thread."""

    def __init__(self, cache: Path = CACHE):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError('DNSMOS needs onnxruntime: pip install -e ".[metrics]"') from error
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2  # leave the CPU to the server
        providers = ["CPUExecutionProvider"]
        self._p835 = ort.InferenceSession(str(_model(cache, P835_MODEL)), options, providers=providers)
        self._p808 = None
        try:
            import librosa  # noqa: F401
        except ImportError:
            pass  # P.808 is skipped
        else:
            self._p808 = ort.InferenceSession(str(_model(cache, P808_MODEL)), options, providers=providers)

    def score(self, audio: np.ndarray, sample_rate: int) -> dict[str, float] | None:
        """``{"sig", "bak", "ovrl", "p808"}`` of the audio; None when it is empty."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sample_rate != DNSMOS_RATE:
            from scipy.signal import resample_poly

            g = math.gcd(sample_rate, DNSMOS_RATE)
            x = resample_poly(x, DNSMOS_RATE // g, sample_rate // g).astype(np.float32)
        x = x[: int(MAX_SECONDS * DNSMOS_RATE)]
        if not len(x) or not np.any(x):
            return None
        window = int(WINDOW_SECONDS * DNSMOS_RATE)
        while len(x) < window:
            x = np.concatenate([x, x])
        hop = int(HOP_SECONDS * DNSMOS_RATE)
        count = int(len(x) // DNSMOS_RATE - WINDOW_SECONDS) + 1
        raw: dict[str, list[float]] = {"sig": [], "bak": [], "ovrl": [], "p808": []}
        for i in range(count):
            segment = x[i * hop : i * hop + window]
            if len(segment) < window:
                continue
            sig, bak, ovrl = self._p835.run(None, {"input_1": segment[None, :]})[0][0]
            raw["sig"].append(sig)
            raw["bak"].append(bak)
            raw["ovrl"].append(ovrl)
            if self._p808 is not None:
                mel = _melspec(segment[:-160])[None, :, :]
                raw["p808"].append(float(self._p808.run(None, {"input_1": mel})[0][0][0]))
        if not raw["sig"]:
            return None
        scores = {name: float(np.mean(P835_POLY[name](np.asarray(raw[name])))) for name in ("sig", "bak", "ovrl")}
        if raw["p808"]:
            scores["p808"] = float(np.mean(raw["p808"]))
        return {name: round(value, 3) for name, value in scores.items()}


def _model(cache: Path, name: str) -> Path:
    path = cache / name
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL.format(name), partial)
        partial.rename(path)
    return path


def _melspec(audio: np.ndarray) -> np.ndarray:
    """The P.808 model's input: 120 mel bands, 20 ms windows, 10 ms hop, scaled dB."""
    import librosa

    mel = librosa.feature.melspectrogram(y=audio, sr=DNSMOS_RATE, n_fft=321, hop_length=160, n_mels=120)
    return ((librosa.power_to_db(mel, ref=np.max) + 40) / 40).T.astype(np.float32)
