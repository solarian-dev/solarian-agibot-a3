import logging
import time

import numpy as np
import pytest

from solarian_agibot_a3.common.audio import (
    VAD_BEGIN,
    VAD_END,
    VAD_PROCESSING,
    CaptureProcess,
    SilenceFill,
    StreamPlayer,
    UtteranceAssembler,
    to_pcm,
)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_an_utterance_runs_from_begin_to_end():
    assembler = UtteranceAssembler()
    tone = np.sin(np.linspace(0, 20, 1600)).astype(np.float32) * 0.5

    assert assembler.push(VAD_PROCESSING, to_pcm(tone)) == (False, None), "nothing before a start"
    assert assembler.push(VAD_BEGIN, to_pcm(tone[:800]))[0]
    assert assembler.push(VAD_PROCESSING, to_pcm(tone[800:1200]))[1] is None
    started, utterance = assembler.push(VAD_END, to_pcm(tone[1200:]))

    assert not started
    assert utterance == pytest.approx(tone, abs=1e-4)


def test_a_reset_drops_the_utterance_under_way():
    assembler = UtteranceAssembler()
    assembler.push(VAD_BEGIN, to_pcm(np.zeros(160)))
    assembler.reset()

    assert assembler.push(VAD_END, to_pcm(np.zeros(160))) == (False, None)


def test_to_pcm_clips_to_s16le():
    assert np.frombuffer(to_pcm(np.array([2.0, -2.0, 0.5])), "<i2").tolist() == [32767, -32767, 16383]


def test_silence_fills_the_stream_where_the_robot_sent_nothing():
    clock, sent = Clock(), []
    fill = SilenceFill(16_000, sent.append, clock)

    fill.tick()
    clock.now += 0.03125
    fill.tick()

    assert [pcm for pcm in sent if pcm] == [bytes(1000)], "500 samples of zeros"


def test_a_burst_of_speech_puts_the_stream_ahead_until_a_silence():
    clock, sent = Clock(), []
    fill = SilenceFill(16_000, sent.append, clock)
    fill.tick()
    speech = b"\x01\x00" * 16_000

    fill.push(speech)
    clock.now += 0.5
    fill.tick()
    assert sent[-2:] == [speech, b""], "a second of speech covers the next half second; the tick still reports in"

    clock.now += 0.5625
    fill.tick()
    assert sent[-1] == bytes(2000)


def test_the_player_holds_the_first_audio_then_passes_it_through():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append((pcm, token)), 0.3, clock)
    chunk = bytes(3200)  # 100 ms

    player.write(chunk)
    assert published == []
    assert player.buffered_s == pytest.approx(0.5), "waits for 0.1 s more, plays 0.1 s, then the speaker's latency"

    player.write(chunk)
    assert [len(pcm) for pcm, _ in published] == [6400]
    clock.now += 0.05
    player.write(chunk)
    assert [len(pcm) for pcm, _ in published] == [6400, 3200]
    assert player.buffered_s == pytest.approx(0.25 + 0.3)


def test_the_player_holds_again_after_running_dry():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append(pcm), 0.3, clock)
    player.write(bytes(6400))
    clock.now += 1.0

    player.write(bytes(3200))
    player.write(bytes(1600))

    assert len(published) == 1
    assert player.gaps == 1, "the speaker ran dry once"


def test_the_player_recentres_on_its_delay_in_silence():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append(pcm), 0.0, clock)
    player.write(bytes(6400))
    clock.now += 0.15

    assert player.write(bytes(3200), silent=True) == pytest.approx(0.15), "50 ms left, 150 ms added"
    assert len(published[-1]) == 2 * (2400 + 1600)
    assert player.write(bytes(3200)) == 0.0, "speech is never stretched"
    assert player.write(bytes(3200), silent=True) == pytest.approx(-0.1), "too much queued: dropped"
    assert player.buffered_s == pytest.approx(0.4)


def test_the_player_sends_no_silence_once_the_speech_is_heard():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.2, lambda pcm, token: published.append(pcm), 0.0, clock)
    speech = b"\x01\x00" * 1600  # 100 ms
    assert player.write(bytes(3200), silent=True) == pytest.approx(-0.1), "nothing said yet"
    player.write(speech + speech)
    clock.now += 0.1
    player.write(bytes(3200), silent=True)
    assert len(published) == 2, "a pause while it still speaks is kept"

    clock.now += 1.0
    assert player.write(bytes(3200), silent=True) == pytest.approx(-0.1)
    player.write(speech)
    assert len(published) == 2 and player.gaps == 0, "the next turn is held again, and that is no gap"


def test_clearing_the_player_switches_the_token():
    clock, published = Clock(), []
    player = StreamPlayer(16_000, 0.0, lambda pcm, token: published.append((pcm, token)), 0.3, clock)
    player.write(bytes(3200))

    player.clear()
    player.write(bytes(3200))

    (_, first), (empty, cleared), (_, after) = published
    assert empty == b""
    assert first != cleared == after
    assert player.buffered_s == pytest.approx(0.4)


def fake_capture(tmp_path, monkeypatch, body):
    """A capture module ``fakecapture`` the child imports from tmp_path."""
    (tmp_path / "fakecapture.py").write_text(body)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return "fakecapture"


def wait_for(condition, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)


CAPTURE = """
import json, sys
settings = json.loads(sys.argv[1])
sys.stderr.write('WARNING:late\\nnoise\\n'); sys.stderr.flush()
sys.stdout.buffer.write(b'\\x01\\x00' * settings['samples']); sys.stdout.flush()
sys.stdin.read()
"""


def test_the_capture_process_feeds_the_stream_and_its_warnings_reach_the_log(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="solarian_agibot_a3.common.audio")
    capture = CaptureProcess(fake_capture(tmp_path, monkeypatch, CAPTURE), {"samples": 480}, "test-voice")
    got = []

    capture.start(got.append)
    wait_for(lambda: sum(map(len, got)) >= 960 and "late" in caplog.text)
    process = capture._process
    capture.close()
    process.wait(timeout=5)
    time.sleep(0.1)

    assert process.returncode == 0, "closing stdin ends it"
    assert b"".join(got) == b"\x01\x00" * 480
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == ["late"]
    assert not any(r.levelname == "ERROR" for r in caplog.records), "a stop asked for is no failure"


def test_a_capture_that_dies_logs_the_end_of_its_stderr(tmp_path, monkeypatch, caplog):
    body = "import sys\nfor i in range(30): print(f'line {i}', file=sys.stderr)\nsys.exit(3)\n"
    capture = CaptureProcess(fake_capture(tmp_path, monkeypatch, body), {}, "test-voice")

    capture.start(lambda pcm: None)
    wait_for(lambda: any(r.levelname == "ERROR" for r in caplog.records))
    capture.close()

    (error,) = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert "exit 3" in error and "test-voice" in error
    assert "line 29" in error and "line 10" in error and "line 9" not in error, "the last 20 lines"


def test_close_kills_a_capture_that_ignores_stdin(tmp_path, monkeypatch):
    body = "import time\nwhile True: time.sleep(1)\n"
    capture = CaptureProcess(fake_capture(tmp_path, monkeypatch, body), {}, "test-voice")
    capture.start(lambda pcm: None)
    process = capture._process

    capture.close()
    process.wait(timeout=5)

    assert process.returncode != 0
    assert capture._process is None
    capture.close()
