import asyncio
import json

import numpy as np
import pytest
import sphn

from haru.dnsmos import CACHE, P835_MODEL
from haru.metrics import (
    ANSWER_END_FRAMES,
    MetricsLog,
    SpeechDetector,
    TurnConfig,
    TurnTracker,
    finish_turn,
    stats,
    summarize,
)
from haru.server import FRAME_SAMPLES, KIND_AUDIO, KIND_HANDSHAKE, decode_message, encode_message

SAMPLE_RATE = 24_000
F = FRAME_SAMPLES / SAMPLE_RATE  # 133 ms
PAD, EOP, WORD = 0, 1, 42
STEP = 0.05


def tone(samples: int = FRAME_SAMPLES, level: float = 0.3) -> np.ndarray:
    return (level * np.sin(2 * np.pi * 220 * np.arange(samples) / SAMPLE_RATE)).astype(np.float32)


SILENCE = np.zeros(FRAME_SAMPLES, dtype=np.float32)


def tracker() -> TurnTracker:
    return TurnTracker(F, {PAD, EOP}, SpeechDetector(TurnConfig(), use_ten_vad=False))


def converse(t: TurnTracker, user: list[np.ndarray], model: dict[int, int]) -> None:
    """As the server: model frame 0, then per user frame k, on_user(k) and model frame k + 1."""
    def frame(j: int) -> None:
        token = model.get(j, PAD)
        audio = tone() if token == WORD else SILENCE
        t.on_model(j, token, audio, " w" if token == WORD else "", STEP, j * F + STEP)

    frame(0)
    for k, audio in enumerate(user):
        t.on_user(audio)
        frame(k + 1)


def test_times_a_turn_in_stream_time():
    t = tracker()
    user = [tone()] * 8 + [SILENCE] * 30  # 1.07 s of speech
    converse(t, user, {j: WORD for j in range(12, 21)})
    (turn,) = t.turns
    speech_end = turn["speech_end_s"]
    assert speech_end == pytest.approx(8 * F, abs=0.02)
    assert turn["reason"] == "done"
    assert turn["ttft_ms"] == pytest.approx(1000 * (12 * F + STEP - speech_end), abs=0.1)
    assert turn["ttfa_ms"] == turn["ttft_ms"]
    assert turn["tpot_ms"]["p50"] == pytest.approx(1000 * STEP)
    assert turn["frames"] == 9 + ANSWER_END_FRAMES
    assert len(turn["reply_audio"]) == 9 * FRAME_SAMPLES  # the trailing silence is not scored
    assert turn["text"] == "w w w w w w w w w"

    line = finish_turn(turn, client_delay=0.3)
    assert "reply_audio" not in line and not any(k.startswith("_") for k in line)
    assert line["e2e_ms"] == pytest.approx(1000 * (12 * F + 0.3 - speech_end), abs=0.1)
    assert line["client_delay_ms"] == 300.0


def test_an_answer_that_begins_before_the_release_counts_from_the_speech_end():
    t = tracker()
    converse(t, [tone()] * 8 + [SILENCE] * 30, {j: WORD for j in range(10, 14)})  # 2 frames after the speech
    (turn,) = t.turns
    assert turn["ttft_ms"] == pytest.approx(1000 * (10 * F + STEP - turn["speech_end_s"]), abs=0.1)


def test_the_user_speaking_again_interrupts_the_answer():
    t = tracker()
    user = [tone()] * 8 + [SILENCE] * 6 + [tone()] * 4 + [SILENCE] * 20
    converse(t, user, {j: WORD for j in range(13, 40)})
    assert t.turns[0]["reason"] == "interrupted"


def test_an_unanswered_turn_is_logged():
    t = tracker()
    converse(t, [tone()] * 8 + [SILENCE] * 90, {})
    assert t.turns[0]["reason"] == "no_reply" and "ttft_ms" not in t.turns[0]


def test_the_model_talking_before_any_user_turn_is_not_a_turn():
    t = tracker()
    converse(t, [SILENCE] * 20, {j: WORD for j in range(1, 10)})
    t.close()
    assert t.turns == [] and len(t.audible_audio) == 9


def test_log_lines_and_summary(tmp_path):
    t = tracker()
    converse(t, [tone()] * 8 + [SILENCE] * 30, {j: WORD for j in range(12, 21)})
    log = MetricsLog(tmp_path / "turns.jsonl", dnsmos=False)
    call = log.write_call("abcd1234", t, {"latency_p50": 0.4, "missed": 0.1, "final": True}, {"seconds": 5.0})
    lines = [json.loads(x) for x in log.path.read_text().splitlines()]
    assert [x["type"] for x in lines] == ["turn", "call"]
    assert lines[0]["session"] == "abcd1234" and lines[0]["client_delay_ms"] == 400.0
    assert call["answered"] == 1 and call["client_latency_p50_ms"] == 400.0 and call["missed_ms"] == 100.0
    assert call["vad"] == "level" and "dnsmos" not in call
    table = summarize(lines)
    assert "1 answered turns over 1 calls" in table and "End-to-end" in table and "TTFT" in table


def test_stats():
    assert stats([]) == {}
    assert stats([1, 2, 3, 4]) == {"mean": 2.5, "p50": 2.0, "p95": 4.0, "max": 4.0}


@pytest.mark.skipif(not (CACHE / P835_MODEL).is_file(), reason="DNSMOS models not downloaded")
def test_dnsmos_scores_speech_above_noise():
    pytest.importorskip("onnxruntime")
    from haru.dnsmos import Dnsmos

    scorer = Dnsmos()
    rng = np.random.default_rng(0)
    noise = scorer.score(0.1 * rng.standard_normal(3 * SAMPLE_RATE).astype(np.float32), SAMPLE_RATE)
    assert set(noise) >= {"sig", "bak", "ovrl"} and noise["ovrl"] < 2
    assert scorer.score(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE) is None


def test_the_server_writes_metrics_for_a_websocket_call(tmp_path):
    from tests.test_server import create_session, run

    async def scenario(client, server, backend):
        session_id = await create_session(client)
        ws = await client.ws_connect(f"/api/chat?session_id={session_id}")
        writer = sphn.OpusStreamWriter(SAMPLE_RATE)
        assert decode_message((await ws.receive()).data) == (KIND_HANDSHAKE, b"")
        for audio in [tone()] * 8 + [SILENCE] * 8:
            await ws.send_bytes(encode_message(KIND_AUDIO, writer.append_pcm(audio)))
        await asyncio.sleep(0.3)
        final = {"session_id": session_id, "final": True, "transport": "websocket", "latency_p50": 0.5,
                 "latency_now": 0.5, "played": 2.0, "missed": 0.0}
        assert (await client.post("/api/client_stats", data=json.dumps(final))).status == 204
        await ws.close()
        path = tmp_path / "turns.jsonl"
        for _ in range(200):
            if path.exists() and '"type": "call"' in path.read_text():
                break
            await asyncio.sleep(0.02)
        return [json.loads(x) for x in path.read_text().splitlines()]

    lines = run(scenario, metrics_path=tmp_path / "turns.jsonl", dnsmos=False)
    call = lines[-1]
    assert call["type"] == "call" and call["transport"] == "websocket" and call["client_latency_p50_ms"] == 500.0
    turns = [x for x in lines if x["type"] == "turn"]
    assert turns and turns[0]["ttft_ms"] >= 0
    assert turns[0]["e2e_ms"] == pytest.approx(turns[0]["ttfa_ms"] + 500, abs=0.2)  # the fake model steps in 0 s
