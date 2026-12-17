"""The A3 voice backend against fake ROS messages and services: nothing reaches a robot."""

import json
import logging
import sys
import threading
import types

import numpy as np
import pytest

pytest.importorskip("solarian_voice")

from solarian_voice.config import VoiceConfig

from solarian_agibot_a3.common import ros
from solarian_agibot_a3.common.echo import VoiceOptions

from solarian_agibot_a3 import voice
from solarian_agibot_a3.rpc import A3Rpc
from solarian_agibot_a3.voice import A3AudioBackend, A3VoiceOptions


def _namespace(**fields):
    return lambda: types.SimpleNamespace(**{k: v() if callable(v) else v for k, v in fields.items()})


def _header():
    return types.SimpleNamespace(stamp=None, frame_id="")


class _Srv:
    def __init__(self, **response):
        self.Request = _namespace(
            header=_header, focus_requester=_namespace(pkg_name="", priority=0, priority_weight=0),
            type=_namespace(value=0),
        )
        self._response = response


class FakeRos:
    """Stands in for audio_msgs and solarian_agibot_a3.common.ros; records what would go to the robot."""

    def __init__(self, focus_gain=True, volume=50, answers=True):
        self.published = []
        self.calls = []
        self.async_calls = []
        self.volume = volume
        self.focus_gain = focus_gain
        self.answers = answers
        self.msg = types.ModuleType("audio_msgs.msg")
        self.msg.AudioPlayback = _namespace(
            stamps=None, info=_namespace(channels=0, sample_rate=0, sample_format="", coding_format=""),
            data=_namespace(data=b""), pkg_name="", token_id="",
        )
        self.srv = types.ModuleType("audio_msgs.srv")
        self.srv.RequestAudioFocus = _Srv()
        self.srv.AbandonAudioFocus = _Srv()
        self.srv.GetVolume = _Srv()

    def install(self, monkeypatch):
        package = types.ModuleType("audio_msgs")
        package.msg, package.srv = self.msg, self.srv
        monkeypatch.setitem(sys.modules, "audio_msgs", package)
        monkeypatch.setitem(sys.modules, "audio_msgs.msg", self.msg)
        monkeypatch.setitem(sys.modules, "audio_msgs.srv", self.srv)
        fake = self

        class Node:
            def create_publisher(self, kind, topic, qos):
                return types.SimpleNamespace(publish=lambda msg: fake.published.append((topic, msg)))

            def create_client(self, kind, name):
                return types.SimpleNamespace(srv_name=name, call_async=lambda req: fake.async_calls.append((name, req)))

        node = Node()
        monkeypatch.setattr(ros, "shared_node", lambda: node)
        monkeypatch.setattr(ros, "qos", lambda **kw: kw)
        monkeypatch.setattr(ros, "now_msg", lambda: "now")
        monkeypatch.setattr(ros, "call", self._call)
        return self

    def _call(self, client, request, header, **kw):
        self.calls.append((client.srv_name, request))
        if not self.answers:
            raise TimeoutError(f"{client.srv_name} did not answer")
        if client.srv_name == voice.GET_VOLUME:
            return types.SimpleNamespace(audio_volume=self.volume)
        return types.SimpleNamespace(focus_response=types.SimpleNamespace(focus_gain=self.focus_gain))


class RecordedPost:
    def __init__(self, fail=False):
        self.posts = []
        self.fail = fail

    def __call__(self, url, body, timeout_s):
        self.posts.append((url, body))
        if self.fail:
            raise OSError("connection refused")
        return {}


def backend(options=None, duplex="full", post=None):
    cfg = VoiceConfig(engine="live", backend_options=options or {}, live={"duplex": duplex})
    b = A3AudioBackend(cfg)
    b.rpc = A3Rpc(agent_port=b.options.agent_port, post=post or RecordedPost())
    return b


class Capture:
    started = []

    def __init__(self, module, settings, name):
        self.module, self.settings, self.name = module, settings, name
        self.closed = False

    def start(self, on_audio):
        Capture.started.append(self)

    def close(self):
        self.closed = True


@pytest.fixture
def capture(monkeypatch):
    Capture.started = []
    monkeypatch.setattr(voice, "CaptureProcess", Capture)
    monkeypatch.setattr(voice, "can_cancel", lambda options, duplex: True)
    return Capture


@pytest.fixture(autouse=True)
def switch_interval():
    """Starting a stream lowers the process's GIL switch interval: give the next test the one it had."""
    before = sys.getswitchinterval()
    yield
    sys.setswitchinterval(before)


def test_starting_the_stream_lowers_the_gil_switch_interval_once(capture, caplog):
    sys.setswitchinterval(0.005)
    with caplog.at_level(logging.INFO, logger=voice.__name__):
        backend().start_stream(16_000, lambda pcm: None)
    assert sys.getswitchinterval() == pytest.approx(voice.GIL_SWITCH_INTERVAL_S)
    assert "switch interval lowered from 5.0 to 1.0 ms" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=voice.__name__):
        backend().start_stream(16_000, lambda pcm: None)
    assert "switch interval" not in caplog.text


def test_a_shorter_switch_interval_is_kept(capture):
    sys.setswitchinterval(0.0005)
    backend().start_stream(16_000, lambda pcm: None)
    assert sys.getswitchinterval() == pytest.approx(0.0005)


def test_the_options_default_to_the_raw_microphones_and_refuse_unknown_ones():
    options = A3VoiceOptions()
    assert (options.input, options.mic_channel, options.agent_port) == ("raw", 2, None)
    for bad in ({"input": "assistant"}, {"mic_chanel": 2}, {"mic_channel": -1}, {"mic_channel": 8},
                {"assistant_off": True}):
        with pytest.raises(ValueError):
            A3VoiceOptions.model_validate(bad)


def test_the_a3_high_passes_at_150_hz_unless_turned_off():
    assert A3VoiceOptions().highpass_hz == 150.0
    assert A3VoiceOptions(highpass_hz=None).highpass_hz is None
    assert A3VoiceOptions(highpass_hz=0).highpass_hz is None
    with pytest.raises(ValueError, match="highpass_hz"):
        A3VoiceOptions(highpass_hz=5000)
    settings = A3VoiceOptions().capture_settings()
    assert VoiceOptions.model_validate(settings).highpass_hz == 150.0, "it reaches the capture process"


def test_the_capture_gets_only_the_options_the_shared_canceller_knows():
    options = A3VoiceOptions(agent_port=1234, mic_channel=3, canceller="localvqe")
    settings = options.capture_settings()
    assert "agent_port" not in settings
    assert VoiceOptions.model_validate(settings).mic_channel == 3
    json.dumps(settings)


def test_the_chained_engine_and_other_rates_are_refused():
    with pytest.raises(ValueError, match="live engine only"):
        backend().start(lambda: None, lambda u, r: None)
    with pytest.raises(ValueError, match="16000"):
        backend().start_stream(24_000, lambda pcm: None)


def test_without_a_canceller_the_advice_is_the_a3s(monkeypatch):
    def missing(options, duplex):
        raise RuntimeError("generic advice: backend_options.input: assistant")

    monkeypatch.setattr(voice, "can_cancel", missing)
    with pytest.raises(RuntimeError) as error:
        backend().start_stream(16_000, lambda pcm: None)
    assert "input: assistant" not in str(error.value) and "duplex: half" in str(error.value)


def answering(mode):
    return lambda url, body, timeout_s: {"header": {"code": "0"}, "contents": {"properties": {"2": mode}}}


def test_starting_the_stream_starts_the_capture_then_only_reads_the_assistant(monkeypatch, capture, caplog):
    order = []
    monkeypatch.setattr(Capture, "start", lambda self, on_audio: order.append("capture") or Capture.started.append(self))
    FakeRos().install(monkeypatch)
    posts = []

    def post(url, body, timeout_s):
        order.append("assistant")
        posts.append((url, body))
        return answering("only_voice")(url, body, timeout_s)

    b = backend({"agent_port": 4321, "mic_channel": 5}, post=post)
    with caplog.at_level(logging.WARNING):
        b.start_stream(16_000, lambda pcm: None)

    assert order == ["capture", "assistant"]
    assert posts == [
        (
            "http://127.0.0.1:4321/rpc/aimdk.protocol.AgentControlService/GetAgentPropertiesRequest",
            {"property_ids": [2]},
        )
    ]
    (started,) = capture.started
    assert started.module == "solarian_agibot_a3.capture"
    assert started.settings["cancel"] is True and started.settings["options"]["mic_channel"] == 5
    assert "assistant" not in caplog.text
    b.close()
    assert started.closed


@pytest.mark.parametrize("mode", ["normal", None])
def test_an_assistant_that_still_listens_is_reported_and_never_changed(monkeypatch, capture, caplog, mode):
    FakeRos().install(monkeypatch)
    posts = []

    def post(url, body, timeout_s):
        posts.append(url)
        return answering(mode)(url, body, timeout_s) if mode else {"header": {"code": "0"}}

    with caplog.at_level(logging.WARNING):
        backend({"agent_port": 4321}, post=post).start_stream(16_000, lambda pcm: None)
    assert "still listens for its wake word" in caplog.text and "only_voice" in caplog.text
    assert all(u.endswith("/GetAgentPropertiesRequest") for u in posts)


def test_without_its_port_the_assistant_is_not_asked(monkeypatch, capture):
    FakeRos().install(monkeypatch)
    posts = []
    backend(post=lambda url, body, timeout_s: posts.append(url) or {}).start_stream(16_000, lambda pcm: None)
    assert posts == [] and len(capture.started) == 1


def test_an_unreachable_assistant_or_speaker_does_not_stop_the_voice(monkeypatch, capture, caplog):
    FakeRos().install(monkeypatch)
    monkeypatch.setattr(ros, "shared_node", lambda: (_ for _ in ()).throw(RuntimeError("no ROS")))
    with caplog.at_level(logging.INFO):
        backend({"agent_port": 4321}, post=RecordedPost(fail=True)).start_stream(16_000, lambda pcm: None)
    assert len(capture.started) == 1
    assert "Could not read the mode" in caplog.text and "Could not read the A3's speaker volume" in caplog.text


def test_a_loud_speaker_is_reported_and_never_changed(monkeypatch, capture, caplog):
    fake = FakeRos(volume=85).install(monkeypatch)
    with caplog.at_level(logging.WARNING):
        backend().start_stream(16_000, lambda pcm: None)
    assert "volume 85" in caplog.text
    assert [name for name, _ in fake.calls] == [voice.GET_VOLUME]
    assert fake.published == []


def test_playing_asks_for_the_speaker_streams_one_token_and_gives_it_back(monkeypatch):
    fake = FakeRos().install(monkeypatch)
    b = backend()
    b.play([np.full(160, 0.5, dtype=np.float32), np.zeros(160, dtype=np.float32)], 16_000, threading.Event())

    assert [name for name, _ in fake.calls] == [voice.REQUEST_FOCUS, voice.ABANDON_FOCUS]
    for _, request in fake.calls:
        assert (request.focus_requester.pkg_name, request.focus_requester.priority) == ("solarian", 6)
    assert [topic for topic, _ in fake.published] == [voice.PLAYBACK_TOPIC] * 2
    first, second = (msg for _, msg in fake.published)
    assert first.token_id == second.token_id
    assert (first.info.channels, first.info.sample_rate, first.pkg_name) == (1, 16_000, "solarian")
    assert np.frombuffer(first.data.data, dtype="<i2").tolist() == [16383] * 160
    assert not b._holds_focus


def test_a_stop_clears_the_speaker_with_a_new_token(monkeypatch):
    fake = FakeRos().install(monkeypatch)
    stop = threading.Event()

    def chunks():
        yield np.zeros(160, dtype=np.float32)
        stop.set()
        yield np.zeros(160, dtype=np.float32)

    backend().play(chunks(), 16_000, stop)
    spoken, cleared = (msg for _, msg in fake.published)
    assert cleared.data.data == b"" and cleared.token_id != spoken.token_id
    assert fake.calls[-1][0] == voice.ABANDON_FOCUS


def test_an_unanswered_focus_still_plays(monkeypatch, caplog):
    fake = FakeRos(answers=False).install(monkeypatch)
    with caplog.at_level(logging.WARNING):
        backend().play([np.zeros(160, dtype=np.float32)], 16_000, threading.Event())
    assert len(fake.published) == 1
    assert "playing anyway" in caplog.text


def test_the_live_player_streams_to_the_speaker_and_close_gives_it_back_without_waiting(monkeypatch):
    fake = FakeRos().install(monkeypatch)
    b = backend()
    player = b.open_player(16_000, 0.0)
    player.write(b"\x01\x00" * 160)
    assert [topic for topic, _ in fake.published] == [voice.PLAYBACK_TOPIC]
    assert b._holds_focus

    b.close()
    assert [name for name, _ in fake.async_calls] == [voice.ABANDON_FOCUS]
    assert fake.async_calls[0][1].header.stamp == "now"
    cleared = fake.published[-1][1]
    assert cleared.data.data == b"" and cleared.token_id != fake.published[0][1].token_id, "close drops what it holds"


def test_the_capture_process_module_imports():
    import solarian_agibot_a3.capture as capture_module

    assert callable(capture_module.main)
