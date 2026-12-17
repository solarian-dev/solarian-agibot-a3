import importlib.util
import io
import logging
import os
import sys

import numpy as np
import pytest

from solarian_agibot_a3.common import echo as echo_module
from solarian_agibot_a3.common.audio import SAMPLE_RATE
from solarian_agibot_a3.common.echo import (
    APM_FRAME,
    NO_AEC,
    NO_LOCALVQE,
    EchoCanceller,
    HighPass,
    VoiceOptions,
    can_cancel,
    make_capture_pipeline,
    warn,
    webrtc_canceller,
    webrtc_cleanup,
)


def capture(mics, refs):
    """One raw capture message's bytes: 4 microphone columns, then 2 reference columns."""
    return np.column_stack([*mics, *refs]).astype("<i2").tobytes()


def recording_canceller():
    calls = []

    def cancel(mic, ref):
        calls.append((np.frombuffer(mic, "<i2"), np.frombuffer(ref, "<i2")))
        return mic

    return calls, cancel


def test_the_canceller_takes_its_microphone_and_the_mean_of_the_references():
    calls, cancel = recording_canceller()
    out = []
    echo = EchoCanceller(out.append, 1, cancel)
    n = APM_FRAME
    mics = [np.full(n, 10 * (c + 1)) for c in range(4)]

    echo.push(4, 2, capture(mics, [np.full(n, 100), np.full(n, 300)]))

    (mic, ref), = calls
    assert (mic == 20).all() and (ref == 200).all()
    assert np.frombuffer(b"".join(out), "<i2").tolist() == [20] * n


def test_the_canceller_works_in_whole_10_ms_frames_across_messages():
    calls, cancel = recording_canceller()
    out = []
    echo = EchoCanceller(out.append, 0, cancel)
    sizes = [70, 2 * APM_FRAME, APM_FRAME + 30, 50]
    ramp = np.arange(sum(sizes))

    start = 0
    for size in sizes:
        part = ramp[start:start + size]
        echo.push(4, 2, capture([part] * 4, [np.zeros(size)] * 2))
        start += size

    assert all(len(mic) == APM_FRAME for mic, _ in calls)
    assert np.frombuffer(b"".join(out), "<i2").tolist() == ramp[: 3 * APM_FRAME].tolist(), "in order, none lost"


def test_a_changed_channel_layout_is_followed_and_an_impossible_one_refused(caplog):
    calls, cancel = recording_canceller()
    echo = EchoCanceller(lambda pcm: None, 1, cancel, robot="A3")
    echo.push(4, 2, capture([np.ones(APM_FRAME)] * 4, [np.zeros(APM_FRAME)] * 2))

    echo.push(2, 1, np.column_stack([np.full(APM_FRAME, 5), np.full(APM_FRAME, 7), np.zeros(APM_FRAME)])
              .astype("<i2").tobytes())
    assert "The A3's capture changed from 4+2 to 2+1" in caplog.text
    assert (calls[-1][0] == 7).all()

    with pytest.raises(ValueError, match="The A3 captures 1 microphones.*mic_channel 1"):
        echo.push(1, 1, np.zeros((APM_FRAME, 2), dtype="<i2").tobytes())


def test_the_canceller_takes_localvqes_256_sample_frames():
    calls, cancel = recording_canceller()
    out = []
    echo = EchoCanceller(out.append, 0, cancel, frame=256)
    ramp = np.arange(3 * 480)

    for start in range(0, len(ramp), 480):
        part = ramp[start:start + 480]
        echo.push(4, 2, capture([part] * 4, [np.zeros(480)] * 2))

    assert [len(mic) for mic, _ in calls] == [256] * 5
    assert np.frombuffer(b"".join(out), "<i2").tolist() == ramp[: 5 * 256].tolist()


def test_webrtc_removes_the_robots_voice_and_keeps_a_persons():
    pytest.importorskip("livekit")
    rng = np.random.default_rng(0)
    seconds = 4
    n = seconds * SAMPLE_RATE
    # Speech-like: noise in 200 ms bursts. The echo arrives 1 ms after its reference, quieter.
    envelope = np.repeat(rng.random(n // 3200) > 0.4, 3200)
    robot = rng.normal(0, 3000, n) * envelope
    echo_path = np.concatenate([np.zeros(16), robot[:-16]]) * 0.1
    person = np.zeros(n)
    person[3 * SAMPLE_RATE:] = rng.normal(0, 600, n - 3 * SAMPLE_RATE)
    out = []
    echo = EchoCanceller(out.append, 0, webrtc_canceller(VoiceOptions(noise_suppression=False)))

    for i in range(0, n, 480):
        mic = (echo_path + person)[i:i + 480]
        echo.push(4, 2, capture([mic] * 4, [robot[i:i + 480]] * 2))

    cleaned = np.frombuffer(b"".join(out), "<i2").astype(float)
    level = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
    robot_only = slice(SAMPLE_RATE, 3 * SAMPLE_RATE)
    both = slice(int(3.2 * SAMPLE_RATE), n - 480)
    assert level(cleaned[robot_only]) < level(echo_path[robot_only]) - 20
    assert level(cleaned[both]) > level(person[both]) - 12, "a person talking over the robot is still heard"


def test_the_cleanup_after_localvqe_works_in_10_ms_frames_and_holds_the_rest():
    pytest.importorskip("livekit")
    clean = webrtc_cleanup(VoiceOptions(noise_suppression=False, auto_gain_control=True))

    sizes = [len(clean(bytes(2 * 256))) // 2 for _ in range(8)]

    assert all(size % APM_FRAME == 0 for size in sizes)
    assert sum(sizes) == 8 * 256 // APM_FRAME * APM_FRAME, "only the last partial frame is held"
    assert webrtc_cleanup(VoiceOptions(noise_suppression=False, auto_gain_control=False)) is None


def test_the_options_refuse_unknown_fields():
    with pytest.raises(ValueError):
        VoiceOptions.model_validate({"input": "raw", "mic_chanel": 2})


def test_the_missing_dependency_messages_name_no_robot():
    assert "X2" not in NO_AEC and "[aec]" in NO_AEC
    assert "X2" not in NO_LOCALVQE and "localvqe_model" in NO_LOCALVQE


def without_livekit(monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "livekit" else real_find_spec(name, *a)
    )


def test_without_the_aec_extra_raw_input_needs_half_duplex(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="solarian_agibot_a3.common.echo")
    without_livekit(monkeypatch)

    with pytest.raises(RuntimeError, match="aec"):
        can_cancel(VoiceOptions(), "full")
    assert can_cancel(VoiceOptions(), "half") is False
    assert "half duplex keeps the echo out" in caplog.text


def test_with_the_aec_extra_webrtc_cancels():
    pytest.importorskip("livekit")
    assert can_cancel(VoiceOptions(), "full") is True


def test_localvqe_needs_its_library_and_model_on_disk(tmp_path):
    library, model = tmp_path / "liblocalvqe.so", tmp_path / "model.gguf"
    options = VoiceOptions(canceller="localvqe", localvqe_library=str(library), localvqe_model=str(model))
    library.touch()

    with pytest.raises(RuntimeError, match="localvqe_model"):
        can_cancel(options, "full")
    assert can_cancel(options, "half") is False
    model.touch()
    assert can_cancel(options, "full") is True


def test_a_pipeline_without_cancelling_passes_the_microphone_through():
    out = io.BytesIO()
    echo = make_capture_pipeline({"options": VoiceOptions(mic_channel=2).model_dump(), "cancel": False}, out, "A3")
    n = APM_FRAME
    mics = [np.full(n, 10 * (c + 1)) for c in range(4)]

    echo.push(4, 2, capture(mics, [np.full(n, 999)] * 2))

    assert echo.frame == APM_FRAME and echo.robot == "A3"
    assert np.frombuffer(out.getvalue(), "<i2").tolist() == [30] * n


def test_a_localvqe_pipeline_takes_its_frame_and_cleans_after_it(monkeypatch):
    calls, cancel = recording_canceller()
    cleaned = []
    monkeypatch.setattr(echo_module, "localvqe_canceller", lambda options: (cancel, 256))
    monkeypatch.setattr(echo_module, "webrtc_cleanup", lambda options: lambda pcm: cleaned.append(pcm) or b"clean")
    out = io.BytesIO()
    options = VoiceOptions(canceller="localvqe", localvqe_library="x", localvqe_model="y").model_dump()

    echo = make_capture_pipeline({"options": options, "cancel": True}, out, "A3")
    echo.push(4, 2, capture([np.arange(300)] * 4, [np.zeros(300)] * 2))

    assert echo.frame == 256 and [len(mic) for mic, _ in calls] == [256]
    assert len(cleaned) == 1 and out.getvalue() == b"clean"


def test_a_webrtc_pipeline_has_no_cleanup(monkeypatch):
    calls, cancel = recording_canceller()
    monkeypatch.setattr(echo_module, "webrtc_canceller", lambda options: cancel)
    monkeypatch.setattr(echo_module, "webrtc_cleanup", lambda options: pytest.fail("webrtc cleans as it cancels"))
    out = io.BytesIO()

    echo = make_capture_pipeline({"options": VoiceOptions().model_dump(), "cancel": True}, out, "A3")
    echo.push(4, 2, capture([np.ones(APM_FRAME)] * 4, [np.zeros(APM_FRAME)] * 2))

    assert len(calls) == 1 and np.frombuffer(out.getvalue(), "<i2").tolist() == [1] * APM_FRAME


def test_every_message_reaches_a_buffered_pipe_at_once():
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)  # unflushed bytes fail the read instead of hanging it
    out = os.fdopen(write_fd, "wb")
    try:
        echo = make_capture_pipeline({"options": VoiceOptions().model_dump(), "cancel": False}, out, "A3")
        echo.push(4, 2, capture([np.ones(APM_FRAME)] * 4, [np.zeros(APM_FRAME)] * 2))

        assert os.read(read_fd, 1 << 16) == b"\x01\x00" * APM_FRAME
    finally:
        out.close()
        os.close(read_fd)


class BrokenAt(io.BytesIO):
    def __init__(self, method):
        super().__init__()
        self.method = method

    def write(self, data):
        if self.method == "write":
            raise BrokenPipeError
        return super().write(data)

    def flush(self):
        if self.method == "flush":
            raise BrokenPipeError


@pytest.mark.parametrize("method", ["write", "flush"])
def test_a_broken_pipe_ends_the_capture(monkeypatch, method):
    exits = []
    monkeypatch.setattr(os, "_exit", exits.append)

    echo = make_capture_pipeline({"options": VoiceOptions().model_dump(), "cancel": False}, BrokenAt(method), "A3")
    echo.push(4, 2, capture([np.ones(APM_FRAME)] * 4, [np.zeros(APM_FRAME)] * 2))

    assert exits == [0]


def test_the_capture_stdout_gets_the_sound_and_nothing_else(tmp_path):
    import subprocess

    script = (
        "import os; from solarian_agibot_a3.common.echo import capture_stdout, warn\n"
        "out = capture_stdout()\n"
        "os.write(1, b'library chatter\\n'); print('more chatter', flush=True)\n"
        "warn('late')\n"
        "out.write(b'\\x01\\x00' * 4); out.flush()\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=30)

    assert done.returncode == 0, done.stderr
    assert done.stdout == b"\x01\x00" * 4
    assert b"library chatter" in done.stderr and b"WARNING:late\n" in done.stderr


def test_warn_writes_a_warning_line(capsys):
    warn("the microphones are late")

    assert capsys.readouterr().err == "WARNING:the microphones are late\n"


# ---- the high-pass before the canceller ------------------------------------------
def tone(freq, seconds=1.0, amplitude=10_000):
    t = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return np.rint(amplitude * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def gain_db(freq, cutoff=150.0):
    x = tone(freq, 2.0)
    y = HighPass(cutoff)(x).astype(float)
    settled = slice(len(x) // 2, None)  # past the filter's start
    return 20 * np.log10(np.std(y[settled]) / np.std(x[settled].astype(float)))


@pytest.mark.parametrize(
    "freq, low, high",
    [
        (50, -39.0, -37.0),   # 4th order: about -38 dB, an octave and a half below
        (62, -31.5, -30.0),   # where the wind peaked outdoors
        (150, -3.2, -2.8),    # the cutoff
        (300, -0.05, 0.0),
        (1000, -0.01, 0.01),  # speech passes
    ],
)
def test_the_high_pass_cuts_below_its_cutoff_and_passes_speech(freq, low, high):
    assert low <= gain_db(freq) <= high


def test_the_high_pass_gives_the_same_whether_the_signal_comes_in_one_piece_or_many():
    x = np.random.default_rng(0).integers(-20_000, 20_000, (5000, 2)).astype(np.int16)
    whole = HighPass(150.0, channels=2)(x)
    pieces, filt, start = [], HighPass(150.0, channels=2), 0
    for size in (1, 127, 128, 700, 3, 1000, 2041, 1000):
        pieces.append(filt(x[start : start + size]))
        start += size
    assert start == len(x)
    assert np.array_equal(np.concatenate(pieces), whole)


def test_the_high_pass_matches_the_textbook_biquads_sample_by_sample():
    x = np.random.default_rng(1).integers(-20_000, 20_000, 2000).astype(np.int16)
    w0 = 2 * np.pi * 150.0 / SAMPLE_RATE
    y = x.astype(float)
    for q in HighPass.QS:
        alpha, cos = np.sin(w0) / (2 * q), np.cos(w0)
        b = np.array([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]) / (1 + alpha)
        a1, a2 = -2 * cos / (1 + alpha), (1 - alpha) / (1 + alpha)
        out, x1, x2, y1, y2 = np.empty_like(y), 0.0, 0.0, 0.0, 0.0
        for n, value in enumerate(y):
            out[n] = b[0] * value + b[1] * x1 + b[2] * x2 - a1 * y1 - a2 * y2
            x1, x2, y1, y2 = value, x1, out[n], y1
        y = out
    assert np.abs(HighPass(150.0)(x).astype(int) - np.rint(y)).max() <= 1


def test_the_high_pass_clips_to_int16():
    step = np.concatenate([np.full(100, -32768), np.full(100, 32767)]).astype(np.int16)
    out = HighPass(1000.0)(step)
    assert out.dtype == np.int16 and out.max() == 32767


def test_the_high_pass_option_is_off_by_default_here_and_checked():
    assert VoiceOptions().highpass_hz is None
    assert VoiceOptions(highpass_hz=0).highpass_hz is None
    assert VoiceOptions(highpass_hz=150).highpass_hz == 150.0
    for bad in (5.0, 1500.0, -150.0):
        with pytest.raises(ValueError, match="highpass_hz"):
            VoiceOptions(highpass_hz=bad)


def test_without_a_high_pass_the_canceller_gets_the_samples_untouched():
    calls, cancel = recording_canceller()
    echo = EchoCanceller([].append, 0, cancel, highpass_hz=None)
    hum = tone(50, APM_FRAME / SAMPLE_RATE)
    echo.push(4, 2, capture([hum] * 4, [hum, hum]))
    (mic, ref), = calls
    assert echo.highpass is None
    assert np.array_equal(mic, hum) and np.array_equal(ref, hum)


def test_the_high_pass_filters_the_microphone_and_the_reference_alike():
    calls, cancel = recording_canceller()
    echo = EchoCanceller([].append, 1, cancel, highpass_hz=150.0)
    signal = tone(50, 0.5) // 2 + tone(1000, 0.5) // 2
    # Messages of 8 ms, as the A3 sends; the reference is the mean of its two columns.
    for start in range(0, len(signal), 128):
        part = signal[start : start + 128]
        echo.push(4, 2, capture([np.zeros_like(part), part, np.zeros_like(part), np.zeros_like(part)], [part, part]))
    mic = np.concatenate([m for m, _ in calls])
    ref = np.concatenate([r for _, r in calls])
    assert np.array_equal(mic, ref), "one filter, one state each: the echo path stays linear"
    expected = HighPass(150.0)(signal)[: len(mic)]
    assert np.array_equal(mic, expected), "filtered as one piece across the messages"
    # The 50 Hz half is gone, the 1 kHz half kept.
    settled = slice(len(mic) // 2, None)
    assert np.std(mic[settled]) == pytest.approx(np.std(tone(1000, 0.5)[settled] / 2), rel=0.05)


def test_the_pipeline_passes_its_high_pass_to_the_canceller():
    out = io.BytesIO()
    echo = make_capture_pipeline(
        {"options": VoiceOptions(mic_channel=2, highpass_hz=150).model_dump(), "cancel": False}, out, "A3"
    )
    assert echo.highpass is not None and echo.highpass.cutoff_hz == 150.0


@pytest.mark.parametrize("channels", [1, 2])
def test_the_high_pass_passes_an_empty_block_through(channels):
    shape = (0,) if channels == 1 else (0, channels)
    out = HighPass(150.0, channels=channels)(np.zeros(shape, np.int16))
    assert out.shape == shape and out.dtype == np.int16


@pytest.mark.parametrize("data", [b"", b"\x00" * 10])
def test_a_capture_message_shorter_than_one_sample_of_each_channel_does_nothing(data):
    # As the robot's audio service may send while it starts; it used to kill the capture.
    calls, cancel = recording_canceller()
    echo = EchoCanceller([].append, 2, cancel, highpass_hz=150.0)
    echo.push(8, 2, data)
    assert calls == []
