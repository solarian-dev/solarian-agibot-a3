"""The dual_h265 camera: keyframe gating, eye crops from padded NV12, and its decoders' fallbacks."""

import gc
import sys
import time
import types
import weakref
from fractions import Fraction

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from solarian.core.data import ImageData

from solarian_agibot_a3 import camera, h265
from solarian_agibot_a3.camera import A3CameraSensorConfig, dual_eyes
from test_camera import camera_bus

#: The decoder's measured layout for the 2400x3616 stereo stream.
WIDTH, HEIGHT, STRIDE = 2400, 3616, 2816
BLUE, RED = (255, 0, 0), (0, 0, 255)
IDR = b"\x00\x00\x00\x01" + bytes([32 << 1, 1]) + b"vps" + b"\x00\x00\x01" + bytes([19 << 1, 1]) + b"slice"
P_FRAME = b"\x00\x00\x00\x01" + bytes([1 << 1, 1]) + b"slice"


def padded_nv12(bgr: np.ndarray, stride: int) -> tuple[bytes, int]:
    """``bgr`` as NV12 rows of ``stride`` bytes, junk in the padding, and the UV plane's offset."""
    height, width = bgr.shape[:2]
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = yuv[:height]
    u, v = yuv[height : height + height // 4].reshape(-1), yuv[height + height // 4 :].reshape(-1)
    uv = np.stack([u, v], axis=1).reshape(height // 2, width)
    junk = 77
    y_rows = np.full((height, stride), junk, np.uint8)
    y_rows[:height, :width] = y
    uv_rows = np.full((height // 2, stride), junk, np.uint8)
    uv_rows[:, :width] = uv
    return y_rows.tobytes() + uv_rows.tobytes(), y_rows.size


def stereo_frame(**kwargs) -> h265.Nv12Frame:
    """The stacked stereo picture: the left eye blue, the right red, green in the rows between and below."""
    bgr = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    bgr[:] = (0, 255, 0)
    bgr[:1800] = BLUE
    bgr[1808 : 1808 + 1800] = RED
    data, uv_offset = padded_nv12(bgr, STRIDE)
    return h265.Nv12Frame(WIDTH, HEIGHT, STRIDE, uv_offset, data, kwargs.get("received_at", time.monotonic()), kwargs.get("stamp"))


def close(pixel, colour):
    return np.abs(np.asarray(pixel, int) - colour).max() < 40


def test_a_keyframe_is_told_from_a_predicted_frame():
    assert h265.is_keyframe(IDR)
    assert not h265.is_keyframe(P_FRAME)
    assert not h265.is_keyframe(b"")


@pytest.mark.parametrize(("eye", "size", "colour"), [("left", (640, 480), BLUE), ("right", (640, 480), RED)])
def test_an_eye_is_cropped_from_the_padded_stereo_picture_and_shrunk(eye, size, colour):
    frame = dual_eyes(stereo_frame(), eye, size)
    assert frame.shape == (480, 640, 3)
    # No padding columns, no rows of the other eye or of the gap.
    assert all(close(frame[r, c], colour) for r in (0, 240, 479) for c in (0, 320, 639))


def test_both_eyes_come_side_by_side():
    frame = dual_eyes(stereo_frame(), "both", (1280, 480))
    assert frame.shape == (480, 1280, 3)
    assert close(frame[240, 10], BLUE) and close(frame[240, 1270], RED)
    assert close(frame[0, 639], BLUE) and close(frame[479, 640], RED)


def test_a_picture_at_the_configured_size_is_converted_whole():
    bgr = np.zeros((8, 8, 3), np.uint8)
    bgr[:4] = BLUE
    bgr[4:] = RED
    # Half of 16 rows is 8: the left eye is the whole picture's top half.
    data, uv_offset = padded_nv12(np.vstack([bgr, bgr]), 16)
    small = h265.Nv12Frame(8, 16, 16, uv_offset, data, 0.0, None)
    frame = dual_eyes(small, "left", (8, 8))
    assert close(frame[0, 0], BLUE) and close(frame[7, 7], RED)


def test_an_eye_is_only_for_the_dual_stream():
    base = dict(port="fake:x", fps=10, width=640, height=480, resize_width=640, resize_height=480)
    assert A3CameraSensorConfig(**base, source="dual_h265").eye is None
    with pytest.raises(ValueError, match="eye picks"):
        A3CameraSensorConfig(**base, source="image", eye="right")


def test_the_pipeline_decodes_in_hardware_and_keeps_only_the_newest_picture():
    stages = [stage.split()[0] for stage in h265.GST_PIPELINE.split(" ! ")]
    assert stages == ["appsrc", "h265parse", "mppvideodec", "video/x-raw,format=NV12", "appsink"]
    assert "alignment=au" in h265.GST_PIPELINE and "stream-format=byte-stream" in h265.GST_PIPELINE
    assert "max-buffers=1 drop=true" in h265.GST_PIPELINE and "sync=false" in h265.GST_PIPELINE


class FakeGstBuffer:
    """A buffer only PyGObject's map reads: its hash is no GstBuffer pointer."""

    def __init__(self, data: bytes):
        self.data, self.mapped = data, 0

    def get_size(self):
        return len(self.data)

    def map(self, flags):
        self.mapped += 1
        return True, types.SimpleNamespace(data=self.data)

    def unmap(self, info):
        self.mapped -= 1


@pytest.mark.parametrize("ctypes_loads", [True, False])
def test_a_buffer_ctypes_cannot_vouch_for_is_read_through_pygobject(monkeypatch, ctypes_loads):
    lib = types.SimpleNamespace(gst_buffer_get_size=lambda pointer: -1)
    monkeypatch.setattr(h265, "_libgstreamer", lambda: lib if ctypes_loads else None)
    buffer = FakeGstBuffer(b"\x01\x02\x03")
    sample = types.SimpleNamespace(get_buffer=lambda: buffer)
    gst = types.SimpleNamespace(MapFlags=types.SimpleNamespace(READ=1))
    with h265._MappedBuffer(sample, gst) as data:
        assert bytes(data) == b"\x01\x02\x03" and buffer.mapped == 1
    assert buffer.mapped == 0


def test_a_decoded_picture_is_read_in_place_where_gstreamer_runs():
    gi = pytest.importorskip("gi")
    try:
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
    except (ImportError, ValueError):
        pytest.skip("no GStreamer for Python")
    if h265._libgstreamer() is None:
        pytest.skip("no libgstreamer for ctypes")
    Gst.init(None)
    pipeline = Gst.parse_launch(
        "videotestsrc num-buffers=1 pattern=ball ! video/x-raw,format=NV12,width=64,height=32 ! appsink name=sink"
    )
    pipeline.set_state(Gst.State.PLAYING)
    try:
        sample = pipeline.get_by_name("sink").emit("pull-sample")
        ok, info = sample.get_buffer().map(Gst.MapFlags.READ)
        expected = bytes(info.data)
        sample.get_buffer().unmap(info)
        mapped = h265._MappedBuffer(sample, Gst)
        with mapped as data:
            assert mapped._pointer is not None, "mapped through ctypes, not copied by PyGObject"
            assert bytes(data) == expected
    finally:
        pipeline.set_state(Gst.State.NULL)


def fake_gi(monkeypatch, elements):
    gst = types.SimpleNamespace(init=lambda argv: None)
    gst.ElementFactory = types.SimpleNamespace(find=lambda name: object() if name in elements else None)
    gi = types.ModuleType("gi")
    gi.require_version = lambda name, version: None
    monkeypatch.setitem(sys.modules, "gi", gi)
    monkeypatch.setitem(sys.modules, "gi.repository", types.SimpleNamespace(Gst=gst))


def test_without_gstreamer_or_pyav_no_decoder_opens_and_both_reasons_are_given(monkeypatch):
    monkeypatch.setitem(sys.modules, "gi", None)
    monkeypatch.setitem(sys.modules, "av", None)
    decoder, reasons = h265.open_decoder(lambda frame: None)
    assert decoder is None
    assert "GStreamer mppvideodec" in reasons and "no GStreamer for Python" in reasons and "no PyAV" in reasons


def test_gstreamer_without_the_hardware_decoder_names_it(monkeypatch):
    fake_gi(monkeypatch, {"appsrc", "h265parse", "appsink"})
    with pytest.raises(h265.DecoderUnavailable, match="no mppvideodec"):
        h265.GstH265Decoder(lambda frame: None)


def test_without_the_hardware_decoder_pyav_decodes_keyframes(monkeypatch):
    pytest.importorskip("av")
    fake_gi(monkeypatch, set())
    decoder, reasons = h265.open_decoder(lambda frame: None)
    assert isinstance(decoder, h265.PyAvKeyframeDecoder) and decoder.keyframes_only
    assert "no appsrc, h265parse, mppvideodec, appsink" in reasons


class FakeDecoder:
    name = "fake decoder"
    keyframes_only = False
    stale_s = 1.0

    def __init__(self, on_frame, accept=True):
        self.on_frame, self.accept = on_frame, accept
        self.pushed, self.running = [], False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def push(self, access_unit, received_at, stamp):
        self.pushed.append((access_unit, stamp))
        if self.accept:
            self.on_frame(stereo_frame(received_at=received_at, stamp=stamp))
        return self.accept


class Node:
    def __init__(self):
        self.subscriptions = []

    def create_subscription(self, msg_type, topic, callback, qos, raw=False):
        self.subscriptions.append(topic)
        self.callback = callback
        return object()


def video(data, sec=100, nanosec=0):
    return types.SimpleNamespace(data=data, timestamp=types.SimpleNamespace(sec=sec, nanosec=nanosec))


@pytest.fixture
def dual(monkeypatch):
    """A dual_h265 bus on a fake ROS node, whose decoder ``dual.decoder`` is a FakeDecoder."""
    from solarian_agibot import ros

    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    node = Node()
    monkeypatch.setattr(ros, "shared_node", lambda: node)
    monkeypatch.setattr(ros, "qos", lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "foxglove_msgs", types.ModuleType("foxglove_msgs"))
    monkeypatch.setitem(sys.modules, "foxglove_msgs.msg", types.SimpleNamespace(CompressedVideo=object))
    made = []

    def open_decoder(on_frame):
        made.append(FakeDecoder(on_frame))
        return made[-1], ""

    monkeypatch.setattr(h265, "open_decoder", open_decoder)
    bus = camera_bus("ros2_read_only:head_front_dual_fisheye_camera", width=64, height=48, source="dual_h265", eye="right")
    bus.connect()
    return types.SimpleNamespace(bus=bus, node=node, decoder=made[0])


def test_the_dual_camera_subscribes_to_the_h265_stream_and_decodes_from_the_first_keyframe(dual):
    assert dual.node.subscriptions == ["/hal/head_front_dual_fisheye_camera/h265"] and dual.decoder.running
    dual.node.callback(video(P_FRAME, 100, 450_000_000))
    assert dual.decoder.pushed == []
    dual.node.callback(video(IDR, 100, 500_000_000))
    dual.node.callback(video(P_FRAME, 100, 555_000_000))
    assert [unit for unit, _ in dual.decoder.pushed] == [IDR, P_FRAME]
    assert dual.decoder.pushed[0][1] == pytest.approx(100.5)

    frame = dual.bus.read(ImageData, ["camera"])["camera"]
    assert frame.shape == (48, 64, 3) and close(frame[24, 32], RED)
    assert 0 <= dual.bus.measured_capture_age < 1.0


def at_frame(n: int) -> dict:
    """The stamp of the dual stream's ``n``-th frame, as video()'s sec and nanosec."""
    nanoseconds = int(round(n * camera.DUAL_FRAME_S * 1e9))
    return {"sec": 100 + nanoseconds // 1_000_000_000, "nanosec": nanoseconds % 1_000_000_000}


def test_a_dropped_frame_waits_for_the_next_keyframe(dual):
    dual.node.callback(video(IDR, **at_frame(0)))
    dual.decoder.accept = False
    dual.node.callback(video(P_FRAME, **at_frame(1)))
    dual.decoder.accept = True
    dual.node.callback(video(P_FRAME, **at_frame(2)))
    dual.node.callback(video(IDR, **at_frame(3)))
    assert [unit for unit, _ in dual.decoder.pushed] == [IDR, P_FRAME, IDR]


def test_a_frame_lost_before_the_decoder_waits_for_the_next_keyframe(dual):
    # Best effort drops units unannounced: only the stamps show the gap.
    for n, unit in [(0, IDR), (1, P_FRAME), (3, P_FRAME), (4, P_FRAME), (5, IDR), (6, P_FRAME)]:
        dual.node.callback(video(unit, **at_frame(n)))
    assert [unit for unit, _ in dual.decoder.pushed] == [IDR, P_FRAME, IDR, P_FRAME]
    assert dual.bus._rates.gaps == 1


def test_without_stamps_a_long_stall_waits_for_the_next_keyframe(dual, monkeypatch):
    # A stall longer than the subscription's queue spans may have dropped units.
    clock = [50.0]
    monkeypatch.setattr(camera, "time", types.SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    unstamped = lambda data: types.SimpleNamespace(data=data)
    dual.node.callback(unstamped(IDR))
    clock[0] += 0.3
    dual.node.callback(unstamped(P_FRAME))
    clock[0] += (camera.DUAL_QUEUE_DEPTH - 1) * camera.DUAL_FRAME_S + 0.05
    dual.node.callback(unstamped(P_FRAME))
    dual.node.callback(unstamped(IDR))
    assert [unit for unit, _ in dual.decoder.pushed] == [IDR, P_FRAME, IDR]


@pytest.mark.parametrize("fps", [18, 25, 30])
def test_a_lost_unit_is_told_from_the_stamps_at_the_rate_the_robot_sends(fps):
    # 25 fps measured on the robot, 30 in Agibot's config, 18, a slower rate.
    gaps = camera.UnitGaps()
    lost = [n for n in [*range(0, 4), *range(5, 40), *range(41, 60)] if gaps.lost(n * 0.01, 100 + n / fps)]
    assert lost == [5, 41], "one lost unit, before the period is measured and after"
    assert gaps.period_s == pytest.approx(1 / fps)


@pytest.mark.parametrize("fps", [18, 25, 30])
def test_jitter_in_the_stamps_is_no_lost_unit(fps):
    # Each stamp off by up to a fifth of a period: deltas up to 1.4 periods.
    rng = np.random.default_rng(fps)
    stamps = 100 + (np.arange(500) + rng.uniform(-0.2, 0.2, 500)) / fps
    gaps = camera.UnitGaps()
    lost = []
    for n, stamp in enumerate(stamps):
        # At 18 fps a jittered delta can pass 1.5 x DUAL_FRAME_S until the period is measured.
        measured = len(gaps._deltas) >= camera.PERIOD_MIN_DELTAS
        if gaps.lost(n * 0.01, float(stamp)) and measured:
            lost.append(n)
    assert lost == []
    assert gaps.period_s == pytest.approx(1 / fps, rel=0.1)


@pytest.mark.parametrize("fps", [25, 30])
def test_jitter_is_no_lost_unit_before_the_period_is_measured_either(fps):
    # Until then DUAL_FRAME_S, the 25 fps measured, stands for the period.
    count = camera.PERIOD_MIN_DELTAS + 1
    stamps = 100 + (np.arange(count) + 0.2 * (-1) ** np.arange(count)) / fps
    gaps = camera.UnitGaps()
    assert not any(gaps.lost(0.0, float(stamp)) for stamp in stamps)


def test_a_long_stall_between_stamps_is_left_out_of_the_period():
    gaps = camera.UnitGaps()
    for n in range(10):
        gaps.lost(0.0, 100 + n / 25)
    assert gaps.lost(0.0, 200.0)
    assert gaps.period_s == pytest.approx(1 / 25)


def test_without_stamps_a_stall_longer_than_the_queue_spans_is_a_lost_unit():
    # Arrivals measure the executor, not the robot: the period stays DUAL_FRAME_S.
    gaps = camera.UnitGaps(depth=10)
    at = [n * camera.DUAL_FRAME_S for n in range(camera.PERIOD_MIN_DELTAS + 1)]
    assert not any(gaps.lost(t, None) for t in at)
    assert gaps.period_s == camera.DUAL_FRAME_S
    span = 9 * camera.DUAL_FRAME_S
    assert not gaps.lost(at[-1] + span - 0.01, None), "the queue held what came in a shorter stall"
    assert gaps.lost(at[-1] + span - 0.01 + span + 0.01, None)


def test_without_stamps_units_in_bursts_are_not_lost():
    # The executor hands over 4 queued units back to back every 160 ms.
    gaps = camera.UnitGaps(depth=10)
    arrivals = [burst * 0.16 + k * 0.0005 for burst in range(50) for k in range(4)]
    assert [n for n, t in enumerate(arrivals) if gaps.lost(t, None)] == []


@pytest.mark.parametrize("fps", [18, 25, 30])
def test_every_unit_lost_under_sustained_loss_is_told(fps):
    # Every other unit dropped, as by a queue that keeps overflowing: each gap
    # is two periods, which must not become the period.
    gaps = camera.UnitGaps()
    kept = [*range(0, 31), *range(32, 200, 2)]
    lost = [n for n in kept if gaps.lost(0.0, 100 + n / fps)]
    assert lost == list(range(32, 200, 2))
    assert gaps.period_s == pytest.approx(1 / fps)


def test_a_read_does_not_hold_a_decoded_frame_once_a_newer_one_came(dual):
    # A decoded picture holds one of the hardware decoder's pool buffers until released.
    class Buffer:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self.data

        def __exit__(self, *exc):
            return False

    first = stereo_frame()
    buffer = Buffer(first.data)
    held = weakref.ref(buffer)
    dual.bus.latest.push(first._replace(data=buffer))
    del first, buffer
    dual.bus.read(ImageData, ["camera"])
    dual.bus.latest.push(stereo_frame())
    gc.collect()
    assert held() is None


def test_a_failing_decoder_never_raises_into_the_ros_executor(dual, caplog):
    def boom(*args):
        raise RuntimeError("decoder gone")

    dual.decoder.push = boom
    with caplog.at_level("ERROR"):
        dual.node.callback(video(IDR))
    assert "could not queue" in caplog.text


def test_a_disconnected_dual_camera_stops_its_decoder_and_ignores_frames(dual):
    dual.bus.disconnect()
    assert not dual.decoder.running
    dual.node.callback(video(IDR))
    assert dual.decoder.pushed == []
    dual.bus.connect()
    # One subscription for the life of the process; the decoder starts again.
    assert len(dual.node.subscriptions) == 1 and dual.decoder.running


def test_without_a_decoder_the_dual_camera_subscribes_to_nothing_and_reads_black(monkeypatch, caplog):
    from solarian_agibot import ros

    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    node = Node()
    monkeypatch.setattr(ros, "shared_node", lambda: node)
    monkeypatch.setattr(h265, "open_decoder", lambda on_frame: (None, "no GStreamer; no PyAV"))
    bus = camera_bus("ros2:head_front_dual_fisheye_camera", width=8, height=6, source="dual_h265")
    bus.connect()
    started = time.monotonic()
    with caplog.at_level("WARNING"):
        frame = bus.read(ImageData, ["camera"])["camera"]
        bus.read(ImageData, ["camera"])
    assert time.monotonic() - started < 1.0
    assert node.subscriptions == []
    assert frame.shape == (6, 8, 3) and not frame.any()
    warnings = [r.getMessage() for r in caplog.records if "no H.265 decoder" in r.getMessage()]
    assert len(warnings) == 1 and "no GStreamer; no PyAV" in warnings[0] and "enabled: false" in warnings[0]


def test_the_camera_reports_its_rates_and_ages(dual, caplog):
    dual.bus.cfg.report_every_s = 0.01
    dual.node.callback(video(IDR, int(time.time())))
    time.sleep(0.02)
    with caplog.at_level("INFO"):
        dual.bus.read(ImageData, ["camera"])
    line = next(r.getMessage() for r in caplog.records if "A3 camera stats" in r.getMessage())
    fields = dict(part.split("=") for part in line.split() if "=" in part)
    assert fields["source"] == "dual_h265" and fields["eye"] == "right" and fields["decoder"] == "fake_decoder"
    assert float(fields["received_per_s"]) > 0 and float(fields["new_per_s"]) > 0
    assert {"age_ms_mean", "age_ms_max", "stamp_age_ms_mean"} <= set(fields) and fields["gaps"] == "0"


def encoded_stereo(frames: int = 3) -> list[bytes]:
    """Annex-B access units of a small stacked picture, the top half blue and the bottom red, keyframe first."""
    av = pytest.importorskip("av")
    try:
        encoder = av.CodecContext.create("libx265", "w")
    except (av.FFmpegError, ValueError):
        pytest.skip("this PyAV has no libx265")
    encoder.width, encoder.height, encoder.pix_fmt = 64, 96, "yuv420p"
    encoder.time_base = Fraction(1, 25)
    encoder.options = {"x265-params": "log-level=none"}
    bgr = np.zeros((96, 64, 3), np.uint8)
    bgr[:48] = BLUE
    bgr[48:] = RED
    units = []
    for i in range(frames):
        picture = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p")
        picture.pts = i
        units += [bytes(p) for p in encoder.encode(picture)]
    units += [bytes(p) for p in encoder.encode(None)]
    return units


def test_pyav_decodes_a_real_keyframe_into_an_nv12_picture():
    units = encoded_stereo()
    assert h265.is_keyframe(units[0])
    got = []
    decoder = h265.PyAvKeyframeDecoder(got.append)
    decoder.start()
    try:
        decoder.push(units[0], 12.5, 99.0)
        deadline = time.monotonic() + 5.0
        while not got and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        decoder.stop()
    assert got, "no picture decoded"
    frame = got[0]
    assert (frame.width, frame.height, frame.received_at, frame.stamp) == (64, 96, 12.5, 99.0)
    eye = dual_eyes(frame, "left", (32, 24))
    assert close(eye[12, 16], BLUE)
    assert close(dual_eyes(frame, "right", (32, 24))[12, 16], RED)
