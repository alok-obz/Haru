"""Turn latency from recorded questions: TTFT, TTFA, TPOT and ITL per question, no microphone.

    python -m haru_mlx.bench QUESTION.wav ... --voice VOICE.wav [--card card.json] [--out-dir DIR]

Each question gets a fresh conversation, as one call per question: the prompt
runs, then the stream carries ``--lead-in`` seconds of silence, the question,
and silence until the model has answered and gone quiet. The stream is paced
in real time (``--no-pace`` runs it as fast as it can), so a step costs what it
costs live.

Frame ``j`` of the model comes from user frame ``j - 1``, complete at
``j * 133 ms`` of the stream, so it is ready at ``j * 133 ms + step``. With the
question's speech ending at ``t_end`` (its last frame louder than -45 dBFS):

- ``ttft_ms``: the first frame after ``t_end`` with a text token, ready time - ``t_end``.
- ``ttfa_ms``: the same, for the first audible frame.
- ``tpot_ms``: compute time of each answer frame (the model step); real-time factor = TPOT / 133 ms.
- ``itl_ms``: wall-clock gap between answer frames (paced runs only).

Device and network latency are not included: add the microphone's and the
output device's (the app logs them) for what a listener hears.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE, load_audio, prepare_reference
from .frames import DuplexConfig
from .hub import DEFAULT_REPO, resolve_checkpoint
from .metrics import ANSWER_END_FRAMES, AUDIBLE_RMS, stats
from .prompt import card_templates, render_card

SPEECH_DBFS = -45.0  # as trim_silence
WINDOW_SECONDS = 0.02


def speech_end_seconds(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """End of the last 20 ms window louder than -45 dBFS; 0 for a silent clip."""
    window = int(sample_rate * WINDOW_SECONDS)
    count = len(audio) // window
    if not count:
        return 0.0
    rms = np.sqrt(np.mean(np.square(audio[: count * window].reshape(count, window)), axis=1))
    loud = np.nonzero(rms > 10 ** (SPEECH_DBFS / 20))[0]
    return 0.0 if not len(loud) else (loud[-1] + 1) * window / sample_rate


def run_question(
    model, system_prompt: str, reference: np.ndarray, question: np.ndarray, *,
    lead_in: float, max_wait: float, pace: bool, seed: int | None,
) -> dict[str, Any]:
    """One conversation: the question in, the frames out, timed."""
    from .session import DuplexSession

    cfg = model.config
    n, frame_s = cfg.frame_samples, cfg.frame_samples / cfg.sample_rate
    silent = {cfg.pad_token_id, cfg.eop_token_id}
    session = DuplexSession(model, system_prompt, reference, DuplexConfig(seed=seed))
    first = session.start()
    prefill_ms = 1000 * first.seconds

    lead = np.zeros(int(lead_in * SAMPLE_RATE), dtype=np.float32)
    stream = np.concatenate([lead, question])
    t_end = len(lead) / SAMPLE_RATE + speech_end_seconds(question)
    limit = t_end + max_wait

    answer: dict[str, Any] | None = None
    quiet_run = 0
    audio_out = [first.audio]
    started = time.perf_counter()
    k = 0  # the user frame consumed next
    while True:
        chunk = stream[k * n : (k + 1) * n]
        if len(chunk) < n:
            chunk = np.concatenate([chunk, np.zeros(n - len(chunk), dtype=np.float32)])
        if pace:  # user frame k is complete at (k + 1) frames of the stream
            delay = started + (k + 1) * frame_s - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        frame = session.step(chunk)
        sent_wall = time.perf_counter()
        k += 1
        audio_out.append(frame.audio)
        ready = frame.index * frame_s + frame.seconds  # stream time the frame is ready
        talking = frame.token not in silent
        audible = float(np.sqrt(np.mean(np.square(frame.audio)))) > AUDIBLE_RMS

        if ready > t_end:
            if answer is None and talking:
                answer = {
                    "ttft_ms": 1000 * (ready - t_end), "ttfa_ms": None,
                    "tpot": [], "itl": [], "text": "", "last_wall": None,
                }
            if answer is not None:
                if answer["ttfa_ms"] is None and audible:
                    answer["ttfa_ms"] = 1000 * (ready - t_end)
                answer["tpot"].append(1000 * frame.seconds)
                if answer["last_wall"] is not None and pace:
                    answer["itl"].append(1000 * (sent_wall - answer["last_wall"]))
                answer["last_wall"] = sent_wall
                answer["text"] += frame.text
                quiet_run = 0 if talking else quiet_run + 1
                if quiet_run >= ANSWER_END_FRAMES:
                    break
        if ready > limit:
            break

    result: dict[str, Any] = {"prefill_ms": round(prefill_ms, 1), "speech_end_s": round(t_end, 3)}
    if answer is None:
        result["reason"] = "no_reply"
    else:
        tpot = stats(answer["tpot"])
        result.update(
            reason="done" if quiet_run >= ANSWER_END_FRAMES else "max_wait",
            ttft_ms=round(answer["ttft_ms"], 1),
            ttfa_ms=None if answer["ttfa_ms"] is None else round(answer["ttfa_ms"], 1),
            tpot_ms=tpot,
            itl_ms=stats(answer["itl"]),
            realtime_factor=round(tpot["mean"] / (1000 * frame_s), 3),
            frames=len(answer["tpot"]),
            text=answer["text"].strip(),
        )
    result["audio"] = np.concatenate(audio_out)
    return result


def table(results: list[dict[str, Any]]) -> str:
    """p50/p95 over answered questions, in the shape of moshi-rag's latency report."""
    answered = [r for r in results if r.get("ttft_ms") is not None]
    rows = {
        "TTFT: speech end -> first word (ms)": [r["ttft_ms"] for r in answered],
        "TTFA: speech end -> first audible frame (ms)": [r["ttfa_ms"] for r in answered if r.get("ttfa_ms") is not None],
        "TPOT: model step per 133 ms frame, turn mean (ms)": [r["tpot_ms"]["mean"] for r in answered],
        "TPOT: turn p95 (ms)": [r["tpot_ms"]["p95"] for r in answered],
        "ITL: gap between frames, turn p95 (ms)": [r["itl_ms"]["p95"] for r in answered if r.get("itl_ms")],
        "Real-time factor (TPOT / 133 ms)": [r["realtime_factor"] for r in answered],
        "Prefill: prompt + voice (ms)": [r["prefill_ms"] for r in results],
    }
    out = [f"{len(answered)} of {len(results)} questions answered", ""]
    out.append(f"| {'Metric':<50} | {'n':>3} | {'mean':>7} | {'p50':>7} | {'p95':>7} | {'max':>7} |")
    out.append(f"|{'-' * 52}|{'-' * 5}|{'-' * 9}|{'-' * 9}|{'-' * 9}|{'-' * 9}|")
    for name, values in rows.items():
        s = stats(values)
        if s:
            out.append(f"| {name:<50} | {len(values):>3} | {s['mean']:>7} | {s['p50']:>7} | {s['p95']:>7} | {s['max']:>7} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m haru_mlx.bench", description=__doc__.split("\n\n")[0])
    parser.add_argument("questions", nargs="+", help="question recordings (any rate; resampled to 24 kHz)")
    parser.add_argument("--voice", required=True, help="voice reference, 3 s to 3 min of one speaker")
    parser.add_argument("--card", help="character card JSON (persona, name, relationship, situation, ...); default: the bundled one")
    parser.add_argument("--labels", help="text file, one question per line, in the order of the recordings")
    parser.add_argument("--model", default=DEFAULT_REPO, help="checkpoint directory or Hugging Face repository")
    parser.add_argument("--quantize", choices=("8", "none"), default="none")
    parser.add_argument("--lead-in", type=float, default=1.0, help="seconds of silence before the question")
    parser.add_argument("--max-wait", type=float, default=12.0, help="seconds after the question to wait for an answer")
    parser.add_argument("--no-pace", action="store_true", help="step as fast as possible instead of in real time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", help="write results.jsonl, summary.md and each reply as qNN_reply.wav here")
    args = parser.parse_args(argv)

    from .models import load_model

    templates = card_templates()["templates"]["en"]
    card = json.loads(Path(args.card).read_text(encoding="utf-8")) if args.card else None
    if card is None:
        from importlib import resources

        card = json.loads((resources.files("haru_mlx") / "assets" / "cards" / "en.json").read_text(encoding="utf-8"))["chat"]
    system_prompt = render_card(card, templates)
    reference = prepare_reference(load_audio(args.voice))
    labels = Path(args.labels).read_text(encoding="utf-8").splitlines() if args.labels else []

    print(f"loading {args.model} ({'8-bit' if args.quantize == '8' else 'bf16'})", flush=True)
    model = load_model(str(resolve_checkpoint(args.model)), quantize=None if args.quantize == "none" else 8)
    out = Path(args.out_dir) if args.out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    results = []
    for i, path in enumerate(args.questions):
        label = labels[i] if i < len(labels) else Path(path).name
        r = run_question(
            model, system_prompt, reference, load_audio(path),
            lead_in=args.lead_in, max_wait=args.max_wait, pace=not args.no_pace, seed=args.seed,
        )
        audio = r.pop("audio")
        r = {"question": label, "file": Path(path).name, **r}
        results.append(r)
        print(f"[{i + 1}/{len(args.questions)}] {label}: TTFT {r.get('ttft_ms', '-')} ms, "
              f"TPOT {r.get('tpot_ms', {}).get('mean', '-')} ms -> {r.get('text', r['reason'])[:90]!r}", flush=True)
        if out:
            import soundfile as sf

            sf.write(out / f"{Path(path).stem}_reply.wav", audio, SAMPLE_RATE)
    summary = table(results)
    print("\n" + summary)
    if out:
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
        (out / "summary.md").write_text(summary + "\n", encoding="utf-8")
        print(f"\nwrote {out}/results.jsonl, summary.md and the replies")


if __name__ == "__main__":
    main()
