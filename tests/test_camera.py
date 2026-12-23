"""The A3 camera bus decodes the SDK's raw images and never enables the topic itself."""

import ast
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from solarian.core.data import ImageData
from solarian.core.execution import ExecutionMode

from solarian_agibot.camera import LatestFrame
from solarian_agibot_a3.transport import TRANSPORTS
from solarian_agibot_a3.camera import A3CameraBus, A3CameraModule, RawImage, decode, unpack

PACKAGE = Path(__file__).resolve().parents[1] / "solarian_agibot_a3"
#: BGR: blue on the top four rows, red on the bottom two; whole 2x2 blocks,
#: which NV12 shares one colour across.
BGR = np.zeros((6, 8, 3), dtype=np.uint8)
BGR[:4] = (255, 0, 0)
BGR[4:] = (0, 0, 255)


def camera_bus(port="ros2:head_front_left_fisheye_camera", rotation=0, width=640, height=480, source="image", eye=None):
    cfg = types.SimpleNamespace(
        rotation=rotation, width=width, height=height, color_mode="bgr", archive_width=None, archive_height=None,
        resize_width=None, resize_height=None, source=source, eye=eye, report_every_s=0.0,
    )
    return A3CameraBus(port, {"camera": types.SimpleNamespace(cfg=cfg)})


def padded(rows: np.ndarray, pad: int) -> tuple[int, bytes]:
    """Rows with ``pad`` bytes after each, as a driver aligning its step sends them."""
    flat = rows.reshape(rows.shape[0], -1)
    out = np.concatenate([flat, np.full((flat.shape[0], pad), 7, dtype=np.uint8)], axis=1)
    return out.shape[1], out.tobytes()


@pytest.mark.parametrize("pad", [0, 4])
def test_bgr8_and_rgb8_decode_to_bgr(pad):
    step, data = padded(BGR, pad)
    assert np.array_equal(decode(RawImage("bgr8", 6, 8, step, data)), BGR)
    step, data = padded(BGR[..., ::-1].copy(), pad)
    assert np.array_equal(decode(RawImage("rgb8", 6, 8, step, data)), BGR)


def test_mono8_decodes_to_three_equal_channels():
    gray = np.arange(48, dtype=np.uint8).reshape(6, 8)
    step, data = padded(gray, 8)
    frame = decode(RawImage("mono8", 6, 8, step, data))
    assert frame.shape == (6, 8, 3)
    assert all(np.array_equal(frame[..., c], gray) for c in range(3))


def test_nv12_decodes_to_the_colours_it_encodes():
    yuv = cv2.cvtColor(BGR, cv2.COLOR_BGR2YUV_I420)
    # I420 holds a quarter-size U plane then V; NV12 interleaves them under Y.
    y, chroma = yuv[:6], yuv[6:].reshape(-1)
    u, v = chroma[:12], chroma[12:]
    nv12 = np.concatenate([y, np.stack([u, v], axis=1).reshape(3, 8)])
    step, data = padded(nv12, 8)
    frame = decode(RawImage("nv12", 6, 8, step, data))
    assert frame.shape == (6, 8, 3)
    assert np.abs(frame.astype(int) - BGR.astype(int)).max() < 40


def test_an_unknown_encoding_is_named():
    with pytest.raises(ValueError, match="'yuyv'"):
        decode(RawImage("yuyv", 6, 8, 16, bytes(96)))


def test_a_read_resizes_to_the_configured_size_then_rotates(monkeypatch):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    bus = camera_bus(rotation=90, width=48, height=64)
    big = cv2.resize(BGR, (2368, 1800), interpolation=cv2.INTER_NEAREST)
    bus.latest.push(RawImage("bgr8", 1800, 2368, 2368 * 3, big.tobytes()))

    frame = bus.read(ImageData, ["camera"])["camera"]

    assert frame.shape == (64, 48, 3)
    # Turned clockwise, the top (blue) is on the right.
    assert tuple(frame[32, -1]) == (255, 0, 0) and tuple(frame[32, 0]) == (0, 0, 255)


@pytest.mark.parametrize(("source", "eye"), [("image", None), ("dual_h265", "both")])
def test_the_fake_transport_sees_black(monkeypatch, source, eye):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    bus = camera_bus("fake:head_front_dual_fisheye_camera", width=32, height=24, source=source, eye=eye)
    bus.connect()
    frame = bus.read(ImageData, ["camera"])["camera"]
    assert frame.shape == (24, 32, 3) and not frame.any()


def test_a_camera_that_stopped_sending_reads_black_and_warns(monkeypatch, caplog):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    bus = camera_bus(width=8, height=6)
    bus.latest.push(RawImage("bgr8", 6, 8, 24, BGR.tobytes()))
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 5.0)
    with caplog.at_level("WARNING"):
        frame = bus.read(ImageData, ["camera"])["camera"]
        bus.read(ImageData, ["camera"])
    assert frame.shape == (6, 8, 3) and not frame.any()
    assert sum("sent nothing" in r.getMessage() for r in caplog.records) == 1


def test_a_camera_whose_topic_is_off_reads_black(monkeypatch):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    monkeypatch.setattr(LatestFrame.get, "__defaults__", (0.01, 1.0))
    bus = camera_bus(width=8, height=6)
    frame = bus.read(ImageData, ["camera"])["camera"]
    assert frame.shape == (6, 8, 3) and not frame.any()


def test_an_unknown_transport_is_refused():
    with pytest.raises(ValueError, match="no transport 'ros1'"):
        camera_bus("ros1:head_front_left_fisheye_camera")


def test_the_module_is_a_threaded_camera():
    assert A3CameraModule.kind == "camera"
    assert A3CameraModule.execution_mode is ExecutionMode.THREAD
    assert A3CameraModule.camera.bus_class is A3CameraBus


@pytest.mark.parametrize("source", ["camera.py", "h265.py"])
def test_the_camera_never_enables_its_topic(source):
    # Enabling the image topic writes to the robot: a person does it.
    tree = ast.parse((PACKAGE / source).read_text())
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    } | {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not any(name.split(".")[-1] in ("rpc", "bridge") for name in imported if name), imported
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "enable_camera" not in names and "EnableCameraImgTopic" not in names


class Node:
    def create_subscription(self, msg_type, topic, callback, qos, raw=False):
        self.topic, self.callback, self.raw = topic, callback, raw
        return object()


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_connecting_and_reading_the_camera_calls_no_rpc(monkeypatch, transport):
    from solarian_agibot import ros

    from solarian_agibot_a3 import rpc as rpc_module

    calls = []
    monkeypatch.setattr(rpc_module.A3Rpc, "call", lambda self, *args: calls.append(args))
    monkeypatch.setattr(rpc_module.urllib.request, "urlopen", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(rpc_module._OPENER, "open", lambda *a, **k: calls.append(a))
    node = Node()
    monkeypatch.setattr(ros, "shared_node", lambda: node)
    monkeypatch.setattr(ros, "qos", lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.ModuleType("sensor_msgs"))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", types.SimpleNamespace(Image=object))

    bus = camera_bus(f"{transport}:head_front_left_fisheye_camera", width=8, height=6)
    bus.connect()
    if transport != "fake":
        assert node.topic == "/hal/head_front_left_fisheye_camera/image" and node.raw
        monkeypatch.setattr("solarian_agibot_a3.camera.unpack", lambda raw: RawImage("bgr8", 6, 8, 24, raw))
        node.callback(BGR.tobytes())
    bus.read(ImageData, ["camera"])
    bus.disconnect()
    assert calls == []


def test_the_nv12_source_reads_the_cameras_scaled_down_topic(monkeypatch):
    monkeypatch.setattr("solarian.core.optical_remap.finish_camera_frame", lambda frame, cfg: frame)
    from solarian_agibot import ros

    node = Node()
    monkeypatch.setattr(ros, "shared_node", lambda: node)
    monkeypatch.setattr(ros, "qos", lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.ModuleType("sensor_msgs"))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", types.SimpleNamespace(Image=object))
    nv12 = cv2.cvtColor(BGR, cv2.COLOR_BGR2YUV_I420)
    # I420 to NV12: the U and V planes interleaved.
    chroma = nv12[6:].reshape(2, -1)
    u, v = chroma[0], chroma[1]
    planes = np.concatenate([nv12[:6].reshape(-1), np.stack([u, v], axis=1).reshape(-1)])
    monkeypatch.setattr("solarian_agibot_a3.camera.unpack", lambda raw: RawImage("nv12", 6, 8, 8, raw))

    bus = camera_bus("ros2_read_only:head_front_left_fisheye_camera", width=8, height=6, source="nv12")
    bus.connect()
    assert node.topic == "/hal/head_front_left_fisheye_camera/nv12" and node.raw
    node.callback(planes.tobytes())
    frame = bus.read(ImageData, ["camera"])["camera"]
    frame = getattr(frame, "value", frame)
    assert np.abs(frame.astype(int) - BGR).max() < 40, "blue above red, as sent"
    bus.disconnect()


def test_a_serialized_image_unpacks_to_its_payload():
    serialization = pytest.importorskip("rclpy.serialization")
    image_msg = pytest.importorskip("sensor_msgs.msg").Image
    msg = image_msg(height=6, width=8, encoding="bgr8", step=24, data=BGR.tobytes())
    image = unpack(serialization.serialize_message(msg))
    assert image[:4] == ("bgr8", 6, 8, 24) and bytes(image.data) == BGR.tobytes()


def test_an_nv12_image_shrunk_while_decoding_keeps_its_colours():
    big = cv2.resize(BGR, (64, 48), interpolation=cv2.INTER_NEAREST)
    yuv = cv2.cvtColor(big, cv2.COLOR_BGR2YUV_I420)
    y, u, v = yuv[:48], yuv[48:60].reshape(-1), yuv[60:].reshape(-1)
    nv12 = np.concatenate([y.reshape(-1), np.stack([u, v], axis=1).reshape(-1)])
    frame = decode(RawImage("nv12", 48, 64, 64, nv12.tobytes()), (16, 12))
    assert frame.shape == (12, 16, 3)
    assert np.abs(frame[2, 8].astype(int) - (255, 0, 0)).max() < 40
    assert np.abs(frame[10, 8].astype(int) - (0, 0, 255)).max() < 40
