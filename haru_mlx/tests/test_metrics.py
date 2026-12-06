import json

import numpy as np
import pytest

from haru_mlx.metrics import ANSWER_END_FRAMES, TurnMetrics, stats, summarize

FRAME = 3200 / 24_000  # 133 ms
PAD, EOP, WORD = 0, 1, 42
LOUD = 0.2 * np.ones(3200, dtype=np.float32)
QUIET = np.zeros(3200, dtype=np.float32)


@pytest.fixture
def metrics(tmp_path):
    return TurnMetrics(tmp_path / "turns.jsonl", FRAME, {PAD, EOP}, {"call": "c1", "barge_in": True})


def lines(metrics):
    return [json.loads(x) for x in metrics.path.read_text().splitlines()]


def test_measures_ttft_ttfa_tpot_and_itl(metrics):
    metrics.on_user(True, 9.9, 10.0)  # the user starts
    metrics.on_user(False, 10.0, 10.5)  # ... and stops: last speech at 10.0
    metrics.on_frame(PAD, QUIET, 0.09, 10.6)  # still silent
    metrics.on_frame(WORD, QUIET, 0.09, 10.7)  # first word sent 700 ms after speech ended
    metrics.on_frame(WORD, LOUD, 0.10, 10.8)  # first audible frame
    for i in range(ANSWER_END_FRAMES):
        metrics.on_frame(PAD, QUIET, 0.09, 10.9 + 0.1 * i)
    (line,) = lines(metrics)
    assert line["reason"] == "done" and line["turn"] == 1 and line["call"] == "c1"
    assert line["ttft_ms"] == pytest.approx(700, abs=0.1)
    assert line["ttfa_ms"] == pytest.approx(800, abs=0.1)
    assert line["tpot_ms"]["max"] == pytest.approx(100)
    assert line["itl_ms"]["p50"] == pytest.approx(100, abs=0.1)
    assert line["realtime_factor"] == pytest.approx(line["tpot_ms"]["mean"] / (1000 * FRAME), abs=1e-3)


def test_user_speaking_again_ends_the_answer_as_interrupted(metrics):
    metrics.on_user(True, 1.0, 1.0)
    metrics.on_user(False, 1.0, 1.5)
    metrics.on_frame(WORD, LOUD, 0.09, 1.6)
    metrics.on_user(True, 1.7, 1.7)
    assert lines(metrics)[0]["reason"] == "interrupted"


def test_unanswered_turn_is_logged(metrics):
    metrics.on_user(True, 1.0, 1.0)
    metrics.on_user(False, 1.0, 1.5)
    metrics.on_frame(PAD, QUIET, 0.09, 12.0)
    assert lines(metrics)[0]["reason"] == "no_reply"


def test_frames_before_any_user_turn_are_ignored(metrics):
    for i in range(20):
        metrics.on_frame(WORD, LOUD, 0.09, 0.1 * i)  # the model greets on its own
    metrics.close()
    assert not metrics.path.exists()


def test_close_writes_an_answer_in_progress(metrics):
    metrics.on_user(True, 1.0, 1.0)
    metrics.on_user(False, 1.0, 1.5)
    metrics.on_frame(WORD, LOUD, 0.09, 1.6)
    metrics.close()
    assert lines(metrics)[0]["reason"] == "call_ended"


def test_stats_and_summary():
    assert stats([]) == {}
    assert stats([1, 2, 3, 4]) == {"mean": 2.5, "p50": 2.0, "p95": 4.0, "max": 4.0}
    table = summarize([
        {"call": "a", "reason": "done", "ttft_ms": 300.0, "ttfa_ms": 310.0, "tpot_ms": stats([90, 95]),
         "itl_ms": stats([133, 134]), "realtime_factor": 0.69},
        {"call": "a", "reason": "no_reply"},
    ])
    assert "1 answered turns over 1 calls" in table and "TTFT" in table and "300.0" in table


def test_an_answer_that_began_before_the_vad_released_counts_from_its_first_word(metrics):
    metrics.on_user(True, 1.0, 1.0)
    metrics.on_frame(PAD, QUIET, 0.09, 2.1)
    metrics.on_frame(WORD, LOUD, 0.09, 2.2)  # 200 ms after the speech ended at 2.0
    metrics.on_frame(WORD, LOUD, 0.09, 2.3)
    metrics.on_user(False, 2.0, 2.48)  # the VAD releases 480 ms after the speech
    metrics.close()
    (line,) = lines(metrics)
    assert line["ttft_ms"] == pytest.approx(200, abs=0.1) and line["frames"] == 2
