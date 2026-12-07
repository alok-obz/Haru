"""Per-turn metrics of live conversations: TTFT, TTFA, TPOT, ITL, end-to-end latency and DNSMOS.

The server finds the user's turns with a voice activity detector on the
microphone audio it receives (TEN VAD when installed, else a level threshold)
and times the model's answer in stream time: user frame ``k`` covers
``k * 133 ms`` to ``(k + 1) * 133 ms`` of the conversation, and model frame
``j`` is ready at ``j * 133 ms`` plus its compute time. With the user's speech
ending at ``t_end`` (the end of the last speech hop):

- ``ttft_ms``: t_end -> the first model frame with a text token is ready.
- ``ttfa_ms``: t_end -> the first audible model frame is ready.
- ``tpot_ms``: compute time of each answer frame (the model step); it must stay
  under 133 ms. ``realtime_factor`` = TPOT / 133 ms.
- ``itl_ms``: wall-clock gap between answer frames sent; about 133 ms when smooth.
- ``e2e_ms``: t_end -> the listener hears the first audible frame: its stream
  position plus the browser's measured delay (microphone -> server -> model ->
  speaker, devices and network included).
- ``dnsmos``: DNSMOS of the answer's audio as generated (see :mod:`haru.dnsmos`);
  the call line also has it for all of the model's audible audio.

An answer ends after ``ANSWER_END_FRAMES`` silent frames or when the user
speaks again. The server writes one JSON line per turn and one per call;
summarize them with::

    python -m haru.metrics ~/haru-metrics/turns.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ANSWER_END_FRAMES = 6  # 0.8 s of the model's silence ends an answer
AUDIBLE_RMS = 0.01  # a model frame louder than this is audible speech
NO_REPLY_SECONDS = 10.0  # a turn the model has not answered by then is unanswered
LOOKBACK_FRAMES = 30  # model frames kept to replay when a turn ends: the answer may begin before the release
HOP_SAMPLES = 384  # 16 ms at 24 kHz, 256 samples at TEN VAD's 16 kHz
SPEECH_DBFS = -40.0  # the level detector's threshold
DEFAULT_PATH = Path.home() / "haru-metrics" / "turns.jsonl"
REPLY_SCORE_SECONDS = 30.0  # DNSMOS of an answer: its first 30 s
CALL_SCORE_SECONDS = 300.0  # DNSMOS of a call: the model's first 5 minutes of audible audio


@dataclass
class TurnConfig:
    onset_ms: float = 160.0  # speech this long starts a user turn
    release_ms: float = 480.0  # silence this long ends it
    vad_threshold: float = 0.5  # TEN VAD speech probability


class SpeechDetector:
    """Speech or not, per 16 ms hop of 24 kHz audio: TEN VAD if installed, else the level."""

    def __init__(self, config: TurnConfig, use_ten_vad: bool = True):
        self._vad = None
        if use_ten_vad:
            try:
                from ten_vad import TenVad
            except ImportError:
                pass
            else:
                self._vad = TenVad(hop_size=256, threshold=config.vad_threshold)
        self.kind = "ten_vad" if self._vad is not None else "level"
        self._pending = np.zeros(0, dtype=np.float32)

    def feed(self, audio: np.ndarray) -> list[bool]:
        """One flag per whole hop; a partial hop waits for the next call."""
        x = np.concatenate([self._pending, np.asarray(audio, dtype=np.float32).reshape(-1)])
        count = len(x) // HOP_SAMPLES
        self._pending = x[count * HOP_SAMPLES :]
        flags = []
        for hop in x[: count * HOP_SAMPLES].reshape(count, HOP_SAMPLES):
            if self._vad is None:
                rms = float(np.sqrt(np.mean(np.square(hop))))
                flags.append(rms > 10 ** (SPEECH_DBFS / 20))
            else:
                from scipy.signal import resample_poly

                pcm = np.clip(resample_poly(hop, 2, 3) * 32767, -32768, 32767).astype(np.int16)
                flags.append(bool(self._vad.process(pcm)[1]))
        return flags


@dataclass
class ModelFrame:
    index: int
    ready: float  # stream seconds
    token: int
    audible: bool
    step_seconds: float
    sent_at: float  # wall clock
    audio: np.ndarray
    text: str


@dataclass
class Answer:
    speech_end: float
    ttft_ms: float
    first_audible: ModelFrame | None = None
    frames: list[ModelFrame] = field(default_factory=list)
    silent_run: int = 0


class TurnTracker:
    """Follows one conversation; ``turns`` collects a dict per finished turn (``reply_audio`` included)."""

    def __init__(self, frame_seconds: float, silent_tokens: set[int], detector: SpeechDetector,
                 config: TurnConfig | None = None):
        self.frame_seconds = frame_seconds
        self.silent = silent_tokens
        self.detector = detector
        config = config or TurnConfig()
        hop = HOP_SAMPLES / 24_000
        self._onset_hops = max(1, round(config.onset_ms / 1000 / hop))
        self._release_hops = max(1, round(config.release_ms / 1000 / hop))
        self._hop_seconds = hop
        self._hops = 0  # hops of user audio seen
        self._speech_run = self._silence_run = 0
        self._speaking = False
        self._last_speech_end = 0.0
        self._speech_end: float | None = None  # a finished user turn awaiting its answer
        self._answer: Answer | None = None
        self._recent: deque[ModelFrame] = deque(maxlen=LOOKBACK_FRAMES)
        self.turns: list[dict[str, Any]] = []
        self.audible_audio: list[np.ndarray] = []  # every audible model frame, for the call's DNSMOS
        self.client_delay: float | None = None  # seconds, the browser's latest measurement

    # ------------------------------------------------------------ inputs

    def on_user(self, audio: np.ndarray) -> None:
        """The next user audio, in order (any length, 24 kHz)."""
        for speech in self.detector.feed(audio):
            self._hops += 1
            end = self._hops * self._hop_seconds  # stream time at the end of this hop
            if speech:
                self._last_speech_end = end
                self._speech_run += 1
                self._silence_run = 0
                if not self._speaking and self._speech_run >= self._onset_hops:
                    self._speaking = True
                    if self._answer is not None:
                        self._finish("interrupted")
                    self._speech_end = None
            else:
                self._silence_run += 1
                self._speech_run = 0
                if self._speaking and self._silence_run >= self._release_hops:
                    self._speaking = False
                    self._speech_end = self._last_speech_end
                    for frame in [f for f in self._recent if f.ready > self._speech_end]:
                        self._consume(frame)

    def on_model(self, index: int, token: int, audio: np.ndarray, text: str, step_seconds: float,
                 sent_at: float) -> None:
        """A model frame as sent to the client."""
        audible = bool(len(audio)) and float(np.sqrt(np.mean(np.square(audio)))) > AUDIBLE_RMS
        frame = ModelFrame(index, index * self.frame_seconds + step_seconds, token, audible, step_seconds,
                           sent_at, np.asarray(audio, dtype=np.float32), text)
        if audible and len(self.audible_audio) * self.frame_seconds < CALL_SCORE_SECONDS:
            self.audible_audio.append(frame.audio)
        self._recent.append(frame)
        self._consume(frame)

    def close(self) -> None:
        """The call ended: finish an answer in progress."""
        if self._answer is not None:
            self._finish("call_ended")

    # ----------------------------------------------------------- helpers

    def _consume(self, frame: ModelFrame) -> None:
        talking = frame.token not in self.silent
        if self._speech_end is not None and self._answer is None:
            if talking:
                self._answer = Answer(self._speech_end, 1000 * (frame.ready - self._speech_end))
            elif frame.ready - self._speech_end > NO_REPLY_SECONDS:
                self.turns.append({"turn": len(self.turns) + 1, "reason": "no_reply",
                                   "speech_end_s": round(self._speech_end, 3)})
                self._speech_end = None
        answer = self._answer
        if answer is None:
            return
        answer.frames.append(frame)
        if answer.first_audible is None and frame.audible:
            answer.first_audible = frame
        answer.silent_run = 0 if talking else answer.silent_run + 1
        if answer.silent_run >= ANSWER_END_FRAMES:
            self._finish("done")

    def _finish(self, reason: str) -> None:
        answer, self._answer = self._answer, None
        self._speech_end = None
        frames = answer.frames[: len(answer.frames) - answer.silent_run] or answer.frames
        tpot = stats([1000 * f.step_seconds for f in answer.frames])
        gaps = [1000 * (b.sent_at - a.sent_at) for a, b in zip(answer.frames, answer.frames[1:])]
        first = answer.first_audible
        line: dict[str, Any] = {
            "turn": len(self.turns) + 1,
            "reason": reason,
            "speech_end_s": round(answer.speech_end, 3),
            "ttft_ms": round(answer.ttft_ms, 1),
            "ttfa_ms": None if first is None else round(1000 * (first.ready - answer.speech_end), 1),
            "tpot_ms": tpot,
            "itl_ms": stats(gaps),
            "realtime_factor": round(tpot["mean"] / (1000 * self.frame_seconds), 3),
            "frames": len(answer.frames),
            "text": "".join(f.text for f in answer.frames).strip(),
            # Filled in when the call is written: first audible frame's stream position and the browser's delay.
            "_audible_at": None if first is None else first.index * self.frame_seconds,
            "_client_delay": self.client_delay,
            "reply_audio": np.concatenate([f.audio for f in frames[: int(REPLY_SCORE_SECONDS / self.frame_seconds)]]),
        }
        self.turns.append(line)


def finish_turn(line: dict[str, Any], client_delay: float | None) -> dict[str, Any]:
    """Adds ``e2e_ms`` and ``client_delay_ms``; drops the private fields and the audio."""
    out = {k: v for k, v in line.items() if not k.startswith("_") and k != "reply_audio"}
    delay = line.get("_client_delay") or client_delay
    audible_at = line.get("_audible_at")
    if delay is not None:
        out["client_delay_ms"] = round(1000 * delay, 1)
        if audible_at is not None:
            out["e2e_ms"] = round(1000 * (audible_at + delay - line["speech_end_s"]), 1)
    return out


class MetricsLog:
    """Appends the turn and call lines of finished conversations to a JSON-lines file.

    ``write_call`` scores DNSMOS, so call it off the event loop, one call at a time.
    """

    def __init__(self, path: Path, dnsmos: bool = True):
        self.path = Path(path).expanduser()
        self._want_dnsmos = dnsmos
        self._dnsmos = None
        self.dnsmos_error: str | None = None

    def _scorer(self):
        if self._want_dnsmos and self._dnsmos is None and self.dnsmos_error is None:
            try:
                from .dnsmos import Dnsmos

                self._dnsmos = Dnsmos()
            except (OSError, RuntimeError) as error:  # missing extra, no network for the models
                self.dnsmos_error = str(error)
        return self._dnsmos

    def _score(self, audio: np.ndarray | None, sample_rate: int) -> dict[str, float] | None:
        scorer = self._scorer()
        if scorer is None or audio is None or not len(audio):
            return None
        return scorer.score(audio, sample_rate)

    def write_call(self, session: str, tracker: TurnTracker, client: dict[str, Any], extra: dict[str, Any],
                   sample_rate: int = 24_000) -> dict[str, Any]:
        """Writes the call's turns and its summary line; returns the summary line."""
        import time

        delay = _seconds(client.get("latency_p50")) or tracker.client_delay
        base = {"ts": round(time.time(), 3), "session": session}
        out = []
        for line in tracker.turns:
            record = {**base, "type": "turn", **finish_turn(line, delay)}
            dnsmos = self._score(line.get("reply_audio"), sample_rate)
            if dnsmos:
                record["dnsmos"] = dnsmos
            out.append(record)
        answered = [x for x in out if x.get("ttft_ms") is not None]
        audible = np.concatenate(tracker.audible_audio) if tracker.audible_audio else None
        call: dict[str, Any] = {
            **base, "type": "call", **extra,
            "vad": tracker.detector.kind,
            "turns": len(out), "answered": len(answered),
            "ttft_ms": stats([x["ttft_ms"] for x in answered]),
            "ttfa_ms": stats([x["ttfa_ms"] for x in answered if x.get("ttfa_ms") is not None]),
            "e2e_ms": stats([x["e2e_ms"] for x in answered if x.get("e2e_ms") is not None]),
            "tpot_ms": stats([x["tpot_ms"]["mean"] for x in answered if x.get("tpot_ms")]),
        }
        names = {"latency_p50": "client_latency_p50_ms", "latency_p95": "client_latency_p95_ms",
                 "rtt": "client_rtt_ms", "played": "played_ms", "missed": "missed_ms"}
        for key, name in names.items():
            value = client.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                call[name] = round(1000 * value, 1)
        dnsmos = self._score(audible, sample_rate)
        if dnsmos:
            call["dnsmos"] = dnsmos
        elif self.dnsmos_error:
            call["dnsmos_error"] = self.dnsmos_error
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            for record in [*out, call]:
                file.write(json.dumps(record) + "\n")
        return call


def _seconds(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None


def stats(values: list[float]) -> dict[str, float]:
    """mean, p50, p95 and max of ``values`` (nearest rank), rounded to 0.1."""
    if not values:
        return {}
    x = np.sort(np.asarray(values, dtype=np.float64))
    rank = lambda q: x[min(len(x) - 1, math.ceil(q * len(x)) - 1)]
    return {
        "mean": round(float(x.mean()), 1), "p50": round(float(rank(0.5)), 1),
        "p95": round(float(rank(0.95)), 1), "max": round(float(x[-1]), 1),
    }


def summarize(lines: list[dict[str, Any]]) -> str:
    """A table over the answered turns and the calls of a log."""
    turns = [x for x in lines if x.get("type") == "turn"]
    calls = [x for x in lines if x.get("type") == "call"]
    answered = [x for x in turns if x.get("ttft_ms") is not None]

    def dns(rows: list[dict[str, Any]], key: str) -> list[float]:
        return [x["dnsmos"][key] for x in rows if isinstance(x.get("dnsmos"), dict) and key in x["dnsmos"]]

    rows = {
        "TTFT: speech end -> first word (ms)": [x["ttft_ms"] for x in answered],
        "TTFA: speech end -> first audible frame (ms)": [x["ttfa_ms"] for x in answered if x.get("ttfa_ms") is not None],
        "End-to-end: speech end -> heard (ms)": [x["e2e_ms"] for x in answered if x.get("e2e_ms") is not None],
        "Browser delay: mic -> speaker (ms)": [x["client_delay_ms"] for x in answered if x.get("client_delay_ms")],
        "TPOT: model step per frame, turn mean (ms)": [x["tpot_ms"]["mean"] for x in answered if x.get("tpot_ms")],
        "TPOT: turn p95 (ms)": [x["tpot_ms"]["p95"] for x in answered if x.get("tpot_ms")],
        "ITL: gap between frames, turn p95 (ms)": [x["itl_ms"]["p95"] for x in answered if x.get("itl_ms")],
        "Real-time factor (TPOT / 133 ms)": [x["realtime_factor"] for x in answered if x.get("realtime_factor")],
        "DNSMOS OVRL per answer": dns(answered, "ovrl"),
        "DNSMOS SIG per answer": dns(answered, "sig"),
        "DNSMOS BAK per answer": dns(answered, "bak"),
        "DNSMOS P.808 per answer": dns(answered, "p808"),
        "DNSMOS OVRL per call": dns(calls, "ovrl"),
        "Audio lost in the browser per call (ms)": [x["missed_ms"] for x in calls if x.get("missed_ms") is not None],
        "Browser delay per call, p50 (ms)": [x["client_latency_p50_ms"] for x in calls if x.get("client_latency_p50_ms")],
    }
    reasons: dict[str, int] = {}
    for x in turns:
        reasons[x.get("reason", "?")] = reasons.get(x.get("reason", "?"), 0) + 1
    count = len(calls) or len({x.get("session") for x in turns})
    out = [f"{len(answered)} answered turns over {count} calls; endings {reasons}", ""]
    out.append(f"| {'Metric':<46} | {'n':>3} | {'mean':>7} | {'p50':>7} | {'p95':>7} | {'max':>7} |")
    out.append(f"|{'-' * 48}|{'-' * 5}|{'-' * 9}|{'-' * 9}|{'-' * 9}|{'-' * 9}|")
    for name, values in rows.items():
        s = stats(values)
        if s:
            out.append(f"| {name:<46} | {len(values):>3} | {s['mean']:>7} | {s['p50']:>7} | {s['p95']:>7} | {s['max']:>7} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m haru.metrics", description="Summarize the server's turns.jsonl")
    parser.add_argument("path", nargs="?", default=str(DEFAULT_PATH))
    parser.add_argument("--session", help="only this session (the 8-character id in the server log)")
    args = parser.parse_args(argv)
    lines = [json.loads(x) for x in Path(args.path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.session:
        lines = [x for x in lines if str(x.get("session", "")).startswith(args.session)]
    print(summarize(lines))


if __name__ == "__main__":
    main()
