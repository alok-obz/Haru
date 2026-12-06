"""Per-turn latency of a live conversation: TTFT, TPOT and ITL, one JSON line per turn.

A user turn ends when TEN VAD has heard ``release_ms`` of silence after speech
(see :class:`haru_mlx.bargein.BargeIn`). For the model's answer that follows:

- ``ttft_ms``: last speech heard -> the frame carrying the model's first text
  token is sent. ``ttfa_ms``: the same, to the first audible frame. Both
  include the end-of-turn wait; the microphone and the output device add their
  own latency (in the app's log) on top.
- ``tpot_ms``: compute time of each frame while answering (the model step). It
  must stay under a frame (133 ms); ``realtime_factor`` is TPOT / frame.
- ``itl_ms``: wall-clock gap between consecutive frames sent while answering;
  near 133 ms when smooth, spikes are audible stutter.

The answer ends after ``ANSWER_END_FRAMES`` silent frames or when the user
speaks again. Summarize a log with::

    python -m haru_mlx.metrics ~/Library/Logs/Haru/turns.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

ANSWER_END_FRAMES = 6  # 0.8 s of the model's silence ends an answer
AUDIBLE_RMS = 0.01  # a frame louder than this is audible speech
NO_REPLY_SECONDS = 10.0  # a turn the model has not answered by then is logged as unanswered
LOOKBACK_FRAMES = 30  # 4 s of sent frames, replayed when a turn ends: the model can answer before the VAD's release


def stats(values: list[float]) -> dict[str, float]:
    """mean, p50, p95 and max of ``values`` (nearest rank), rounded to 0.1."""
    if not values:
        return {}
    x = np.sort(np.asarray(values, dtype=np.float64))
    rank = lambda q: x[min(len(x) - 1, int(np.ceil(q * len(x))) - 1)]  # noqa: E731
    return {
        "mean": round(float(x.mean()), 1), "p50": round(float(rank(0.5)), 1),
        "p95": round(float(rank(0.95)), 1), "max": round(float(x[-1]), 1),
    }


class TurnMetrics:
    """Watches the user's speech and the model's frames; writes a line per answered turn."""

    def __init__(self, path: Path, frame_seconds: float, silent_tokens: set[int], call: dict[str, Any]):
        self.path = path
        self.frame_ms = 1000 * frame_seconds
        self.silent = silent_tokens
        self.call = call  # fields added to every line (call id, barge-in, precision)
        self.turn = 0
        self.turns: list[dict[str, Any]] = []
        self._speaking = False  # the user, by the VAD
        self._speech_end: float | None = None  # a turn awaiting its answer
        self._answer: dict[str, Any] | None = None
        self._silent_run = 0
        self._last_sent: float | None = None
        # (token, audible, step seconds, sent at, gap ms) of recent frames
        self._recent: deque[tuple[int, bool, float, float, float | None]] = deque(maxlen=LOOKBACK_FRAMES)

    # ------------------------------------------------------------ inputs

    def on_user(self, holding: bool, last_speech_at: float | None, now: float) -> None:
        """The VAD's state after the latest microphone audio."""
        if holding and not self._speaking:
            self._speaking = True
            if self._answer is not None:
                self._finish("interrupted")
            self._speech_end = None
        elif not holding and self._speaking:
            self._speaking = False
            self.turn += 1
            self._speech_end = last_speech_at if last_speech_at is not None else now
            # The release comes `release_ms` after the speech ended; the answer may have begun since.
            for frame in [f for f in self._recent if f[3] > self._speech_end]:
                self._consume(*frame)

    def on_frame(self, token: int, audio: np.ndarray, step_seconds: float, sent_at: float) -> None:
        """A model frame, as sent to the client."""
        gap = None if self._last_sent is None else 1000 * (sent_at - self._last_sent)
        self._last_sent = sent_at
        audible = float(np.sqrt(np.mean(np.square(audio)))) > AUDIBLE_RMS if len(audio) else False
        self._recent.append((token, audible, step_seconds, sent_at, gap))
        self._consume(token, audible, step_seconds, sent_at, gap)

    def close(self) -> None:
        """End of the call: write an answer still in progress."""
        if self._answer is not None:
            self._finish("call_ended")

    # ----------------------------------------------------------- helpers

    def _consume(self, token: int, audible: bool, step_seconds: float, sent_at: float, gap: float | None) -> None:
        talking = token not in self.silent
        if self._speech_end is not None and self._answer is None:
            if talking:
                self._answer = {
                    "ttft_ms": 1000 * (sent_at - self._speech_end),
                    "ttfa_ms": None, "speech_end": self._speech_end, "tpot": [], "itl": [], "frames": 0,
                }
            elif sent_at - self._speech_end > NO_REPLY_SECONDS:
                self._write({"turn": self.turn, "reason": "no_reply"})
                self._speech_end = None
        answer = self._answer
        if answer is None:
            return
        answer["frames"] += 1
        answer["tpot"].append(1000 * step_seconds)
        if gap is not None and answer["frames"] > 1:
            answer["itl"].append(gap)
        if answer["ttfa_ms"] is None and audible:
            answer["ttfa_ms"] = 1000 * (sent_at - answer["speech_end"])
        self._silent_run = 0 if talking else self._silent_run + 1
        if self._silent_run >= ANSWER_END_FRAMES:
            self._finish("done")

    def _finish(self, reason: str) -> None:
        answer, self._answer = self._answer, None
        self._speech_end = None
        self._silent_run = 0
        tpot = stats(answer["tpot"])
        line = {
            "turn": self.turn,
            "reason": reason,
            "ttft_ms": round(answer["ttft_ms"], 1),
            "ttfa_ms": None if answer["ttfa_ms"] is None else round(answer["ttfa_ms"], 1),
            "tpot_ms": tpot,
            "itl_ms": stats(answer["itl"]),
            "realtime_factor": round(tpot["mean"] / self.frame_ms, 3) if tpot else None,
            "frames": answer["frames"],
        }
        self.turns.append(line)
        self._write(line)

    def _write(self, line: dict[str, Any]) -> None:
        record = {"ts": round(time.time(), 3), **self.call, **line}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")


def summarize(lines: list[dict[str, Any]]) -> str:
    """A table of TTFT, TTFA, TPOT, ITL and real-time factor over answered turns."""
    answered = [line for line in lines if line.get("ttft_ms") is not None]
    rows = {
        "TTFT: speech end -> first word sent (ms)": [x["ttft_ms"] for x in answered],
        "TTFA: speech end -> first audible frame (ms)": [x["ttfa_ms"] for x in answered if x.get("ttfa_ms") is not None],
        "TPOT: model step per frame, turn mean (ms)": [x["tpot_ms"]["mean"] for x in answered if x.get("tpot_ms")],
        "TPOT: turn p95 (ms)": [x["tpot_ms"]["p95"] for x in answered if x.get("tpot_ms")],
        "ITL: gap between frames, turn p95 (ms)": [x["itl_ms"]["p95"] for x in answered if x.get("itl_ms")],
        "Real-time factor (TPOT / 133 ms)": [x["realtime_factor"] for x in answered if x.get("realtime_factor")],
    }
    reasons: dict[str, int] = {}
    for line in lines:
        reasons[line.get("reason", "?")] = reasons.get(line.get("reason", "?"), 0) + 1
    out = [f"{len(answered)} answered turns over {len({x.get('call') for x in lines})} calls; endings {reasons}", ""]
    out.append(f"| {'Metric':<46} | {'n':>3} | {'mean':>7} | {'p50':>7} | {'p95':>7} | {'max':>7} |")
    out.append(f"|{'-' * 48}|{'-' * 5}|{'-' * 9}|{'-' * 9}|{'-' * 9}|{'-' * 9}|")
    for name, values in rows.items():
        s = stats(values)
        if s:
            out.append(
                f"| {name:<46} | {len(values):>3} | {s['mean']:>7} | {s['p50']:>7} | {s['p95']:>7} | {s['max']:>7} |"
            )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m haru_mlx.metrics", description="Summarize turns.jsonl")
    parser.add_argument("path", nargs="?", default=str(Path.home() / "Library/Logs/Haru/turns.jsonl"))
    parser.add_argument("--call", help="only this call id")
    parser.add_argument("--barge-in", choices=("on", "off"), help="only calls with barge-in on or off")
    args = parser.parse_args(argv)
    lines = [json.loads(x) for x in Path(args.path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.call:
        lines = [x for x in lines if x.get("call") == args.call]
    if args.barge_in:
        lines = [x for x in lines if x.get("barge_in") == (args.barge_in == "on")]
    print(summarize(lines))


if __name__ == "__main__":
    main()
