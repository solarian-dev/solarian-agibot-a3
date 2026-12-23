"""The A3's cameras, from the raw images or the stereo H.265 stream its SDK publishes.

The camera's ``port`` is ``<transport>:<camera>``, like the joints'. The
camera is its name under ``/hal/``. The sensor's ``source`` says which of its
topics the bus reads:

- ``image``: ``/hal/<camera>/image`` (``sensor_msgs/Image``), such as
  ``head_front_left_fisheye_camera``'s. Measured: NV12 2368x1800 at 25 fps,
  6.4 MB a frame, decoded only for the frames read.
- ``nv12``: ``/hal/<camera>/nv12`` (``sensor_msgs/Image``), the same camera
  scaled down by the robot. Measured for ``head_front_left_fisheye_camera``:
  NV12 608x416 at 5 fps, the whole view, 380 kB a frame; nothing to decode.
- ``dual_h265``: ``/hal/<camera>/h265`` (``foxglove_msgs/CompressedVideo``)
  of ``head_front_dual_fisheye_camera``: both front fisheyes in one H.265
  picture, 2400x3616. Measured: 25 fps (Agibot's config says 30), the eye
  the raw ``head_front_left_fisheye_camera`` sees on top (Agibot's config
  names the top one the right fisheye). Every frame is decoded
  (by the HDU's hardware decoder, see :mod:`solarian_agibot_a3.h265`), and
  ``eye`` picks ``left``, ``right`` or ``both`` side by side.

The robot publishes these topics only once they are enabled (the SDK's
``EnableCameraImgTopic``, which turns on both front fisheyes at once and is
reset by a reboot): enabling it is a write on the robot, so a person does it,
never this module. Until then, whenever frames stop, and when no H.265
decoder can run here, a read returns a black frame and logs a warning at
most every 10 s, so the rest of the robot keeps running.

The read-only transport reads the camera like ``ros2``: it only subscribes.
On the ``fake`` transport the camera sees black. In sim the module renders
its ``sim:`` camera like any other.
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from collections import deque
from typing import Any, Dict, Literal, NamedTuple

import numpy as np
from pydantic import model_validator

from solarian.core.camera import Camera
from solarian.core.camera_bus import CameraBus
from solarian.core.configs import CameraConfig, ModuleConfig
from solarian.core.data import Data, ImageData
from solarian.core.execution import ExecutionMode
from solarian.core.module import Module
from solarian_agibot_a3 import h265
from solarian_agibot.camera import STALE_FRAME_S, LatestFrame, rotate
from solarian_agibot_a3.transport import TRANSPORTS
#: s between warnings while a camera sends nothing.
WARN_EVERY_S = 10.0
#: The dual stream's eyes, top to bottom.
EYES = ("left", "right")
#: Rows of one eye in the dual stream (the robot's stereo calibration is
#: 2400x1800 per eye), each in its half of the 3616 rows. ASSUMPTION: the 8
#: rows left over are below each eye.
DUAL_EYE_HEIGHT = 1800
#: s between the dual stream's frames until :class:`UnitGaps` has measured
#: it: 25 fps, measured on the robot (Agibot's config says 30).
DUAL_FRAME_S = 1 / 25
#: Access units the dual stream's subscription queues while the executor is busy.
DUAL_QUEUE_DEPTH = 10
#: Frame periods between two units' stamps past which units were lost in
#: between (best effort drops them unannounced); the decoder then waits for
#: a keyframe. A lost unit makes a gap of 2.
LOST_PERIODS = 1.5
#: The last stamp deltas whose median is the frame period, and how many it
#: takes before they replace DUAL_FRAME_S: a median of a few jittered
#: deltas can land well off the period.
PERIOD_WINDOW = 25
PERIOD_MIN_DELTAS = 9

logger = logging.getLogger(__name__)


class UnitGaps:
    """Tells when access units of the dual stream were lost, from their stamps.

    The frame period is the median of the last :data:`PERIOD_WINDOW` deltas
    between stamps that were no lost unit (:data:`DUAL_FRAME_S` before
    :data:`PERIOD_MIN_DELTAS` of them), so the rule follows whatever rate
    the robot sends: 25 fps measured, Agibot's config says 30, an older
    measurement said 18. A gap is left out of the period, or a sustained
    loss (every other unit) would make two periods the period and hide it.
    A stamp more than :data:`LOST_PERIODS` periods after the last one (or as
    far before it) means units were lost. A unit without a stamp, or after
    one without, is judged by its arrival instead: the subscription's queue
    holds ``depth`` units, so a stall shorter than ``depth - 1`` periods
    loses nothing. Arrivals never set the period: they measure the
    executor, which hands queued units over in bursts, not the robot.

    ASSUMPTION: the robot stamps each unit when its frame was captured, so
    the deltas are frame periods with some jitter. Its camera log shows
    ~50 ms jumps in the capture stamps under load; a jump of a whole period
    or more reads as a lost unit and costs a wait for the next keyframe.
    A stream slower than 1.5 x :data:`DUAL_FRAME_S` (under ~17 fps) would
    read as losing every unit; none has been seen.
    """

    def __init__(self, depth: int = DUAL_QUEUE_DEPTH):
        self.depth = depth
        self._deltas: deque[float] = deque(maxlen=PERIOD_WINDOW)
        #: The last unit's arrival (monotonic s) and robot stamp (s).
        self._at: float | None = None
        self._stamp: float | None = None

    @property
    def period_s(self) -> float:
        if len(self._deltas) < PERIOD_MIN_DELTAS:
            return DUAL_FRAME_S
        return statistics.median(self._deltas)

    def lost(self, received_at: float, stamp: float | None) -> bool:
        """Whether units were lost between the last unit and this one."""
        if stamp is not None and self._stamp is not None:
            delta = stamp - self._stamp
            lost = abs(delta) > LOST_PERIODS * self.period_s
            if 0 < delta and not lost:
                self._deltas.append(delta)
        elif self._at is not None:
            lost = received_at - self._at > (self.depth - 1) * self.period_s
        else:
            lost = False
        self._at, self._stamp = received_at, stamp
        return lost

    def restart(self) -> None:
        """Forget the last unit, as on connect; the period measured stays."""
        self._at = self._stamp = None


class RawImage(NamedTuple):
    """A ``sensor_msgs/Image``'s payload, as it came, and its stamp (s since the epoch)."""

    encoding: str
    height: int
    width: int
    step: int
    data: bytes
    stamp: float | None = None


def unpack(serialized: bytes) -> RawImage:
    """A serialized ``sensor_msgs/Image``'s payload."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image

    msg = deserialize_message(serialized, Image)
    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    # msg.data is a buffer already; bytes() would copy 6 MB again.
    return RawImage(msg.encoding, msg.height, msg.width, msg.step, msg.data, stamp)


def nv12_to_bgr(luma: np.ndarray, chroma: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """A BGR ``uint8`` image from an NV12 picture's planes.

    ``luma`` is (height, width), ``chroma`` (height / 2, width) of interleaved
    UV; either may be a view into rows with padding. With ``size`` (width,
    height, both even) the planes are shrunk before the colour conversion,
    which costs a fraction of converting the full picture.
    """
    import cv2

    height, width = luma.shape
    if size is None or size == (width, height) or size[0] % 2 or size[1] % 2:
        return cv2.cvtColor(np.ascontiguousarray(np.vstack([luma, chroma])), cv2.COLOR_YUV2BGR_NV12)
    chroma = chroma.reshape(height // 2, width // 2, 2)
    if width >= 2 * size[0] and height >= 2 * size[1]:
        # Measured on the HDU for 2368x1800 to 640x480: an area resize of
        # the full plane takes 18 ms, halving it first by dropping every
        # other pixel then area-resizing 8 ms, with little visible aliasing.
        luma = cv2.resize(luma, (width // 2, height // 2), interpolation=cv2.INTER_NEAREST)
        chroma = cv2.resize(chroma, (size[0] // 2, size[1] // 2), interpolation=cv2.INTER_NEAREST)
    else:
        chroma = cv2.resize(chroma, (size[0] // 2, size[1] // 2), interpolation=cv2.INTER_AREA)
    luma = cv2.resize(luma, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColorTwoPlane(luma, chroma, cv2.COLOR_YUV2BGR_NV12)


def decode(image: RawImage, size: tuple[int, int] | None = None) -> np.ndarray:
    """The image as a BGR ``uint8`` array of shape (height, width, 3).

    With ``size`` (width, height), an NV12 image is shrunk plane by plane
    before its colour conversion; other encodings come at their own size.

    The A3 sends NV12 (measured). The others are ones a camera driver
    commonly sends; any other raises ValueError naming it.
    """
    import cv2

    rows = np.frombuffer(image.data, dtype=np.uint8)
    if image.encoding in ("rgb8", "bgr8"):
        pixels = rows.reshape(image.height, image.step)[:, : image.width * 3].reshape(image.height, image.width, 3)
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if image.encoding == "rgb8" else pixels.copy()
    if image.encoding == "mono8":
        return cv2.cvtColor(rows.reshape(image.height, image.step)[:, : image.width], cv2.COLOR_GRAY2BGR)
    if image.encoding == "nv12":
        # The Y plane's rows, then half as many of interleaved UV.
        planes = rows.reshape(image.height * 3 // 2, image.step)[:, : image.width]
        return nv12_to_bgr(planes[: image.height], planes[image.height :], size)
    raise ValueError(f"the A3's camera sent an image in '{image.encoding}'; it reads rgb8, bgr8, mono8 and nv12")


def nv12_planes(frame: h265.Nv12Frame, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The whole picture's (luma, chroma) planes in ``rows``, ``frame``'s bytes, without the row padding."""
    luma = rows[: frame.stride * frame.height].reshape(frame.height, frame.stride)[:, : frame.width]
    chroma_end = frame.uv_offset + frame.stride * (frame.height // 2)
    chroma = rows[frame.uv_offset : chroma_end].reshape(frame.height // 2, frame.stride)[:, : frame.width]
    return luma, chroma


def dual_eyes(frame: h265.Nv12Frame, eye: str, size: tuple[int, int]) -> np.ndarray:
    """One eye of the stacked stereo picture, or both side by side, as BGR of ``size`` (width, height)."""
    half = frame.height // 2
    eye_rows = min(DUAL_EYE_HEIGHT, half)
    with h265.pixels(frame) as rows:
        luma, chroma = nv12_planes(frame, rows)

        def one(index: int, eye_size: tuple[int, int]) -> np.ndarray:
            top = index * half
            return nv12_to_bgr(
                luma[top : top + eye_rows], chroma[top // 2 : (top + eye_rows) // 2], eye_size
            )

        if eye == "both":
            left_width = size[0] // 2
            return np.hstack([one(0, (left_width, size[1])), one(1, (size[0] - left_width, size[1]))])
        return one(EYES.index(eye), size)


class A3CameraSensorConfig(CameraConfig):
    """The A3 camera's ``sensors.camera``: a CameraConfig, and which topic and eye it reads."""

    #: ``image`` and ``nv12`` read ``/hal/<camera>/image`` and
    #: ``/hal/<camera>/nv12``; ``dual_h265`` decodes ``/hal/<camera>/h265``,
    #: the stacked stereo stream.
    source: Literal["image", "nv12", "dual_h265"] = "image"
    #: The ``dual_h265`` eye: ``left`` (unset), ``right``, or ``both`` side by
    #: side, each half the frame's width. With ``image`` the port's camera is the eye.
    eye: Literal["left", "right", "both"] | None = None
    #: s between log lines of the camera's rates and frame ages, for measuring
    #: it; 0 logs none.
    report_every_s: float = 0.0

    @model_validator(mode="after")
    def _eye_needs_the_dual_stream(self):
        if self.eye is not None and self.source != "dual_h265":
            raise ValueError(f"eye picks an eye of source: dual_h265; with source: {self.source} the port names the camera")
        return self


class _Rates:
    """Counts between reports. Bumped from the ROS and decoder threads without a
    lock: a lost increment only blurs a rate."""

    def __init__(self):
        self.since = time.monotonic()
        self.received = self.decoded = self.reads = self.new = self.gaps = 0
        self.ages: list[float] = []
        self.stamp_ages: list[float] = []


class A3CameraBus(CameraBus):
    def __init__(self, port: str, components: Dict[str, Camera], calibration=None):
        super().__init__(port, components, calibration)
        self.transport_name, self.camera = port.split(":", 1)
        if self.transport_name not in TRANSPORTS:
            raise ValueError(f"A3 camera: no transport '{self.transport_name}'; use one of {', '.join(TRANSPORTS)}")
        self.cfg = next(iter(components.values())).cfg
        self.latest = LatestFrame()
        self._subscription = None
        #: The H.265 decoder of a dual_h265 camera; None until connected, and
        #: when none can run here, with the reasons in _no_decoder.
        self._decoder = None
        self._no_decoder = ""
        self._await_keyframe = True
        #: Tells a lost access unit from the stamps.
        self._gaps = UnitGaps(DUAL_QUEUE_DEPTH)
        self._connected = False
        self._warned_at = -math.inf
        #: LatestFrame.pushed at the last read, to count new frames without
        #: holding one (a decoded one keeps a decoder pool buffer).
        self._last_pushed = -1
        self._rates = _Rates()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self):
        if self.transport_name == "fake":
            self._connected = True
            return
        from solarian_agibot import ros

        # Kept once made, across reconnects: see ros.shared_node.
        if self._subscription is None and self.cfg.source in ("image", "nv12"):
            from sensor_msgs.msg import Image

            # raw: the callback keeps the serialized message and a read
            # deserializes the one frame it uses. Observed on the robot: 6.4 MB
            # NV12 frames at 25 FPS; deserializing each on the node's one
            # executor thread delayed the joint states past their 0.5 s limit.
            self._subscription = ros.shared_node().create_subscription(
                Image,
                f"/hal/{self.camera}/{self.cfg.source}",
                self._on_image,
                # Observed on the robot for head_front_left_fisheye_camera:
                # best effort + volatile. ASSUMPTION: the other /hal cameras
                # publish the same. A raw frame is not worth a resend anyway.
                ros.qos(reliable=False, depth=1),
                raw=True,
            )
        elif self._subscription is None and not self._no_decoder:
            self._decoder, self._no_decoder = h265.open_decoder(self._on_decoded)
            if self._decoder is None:
                self._no_decoder = self._no_decoder or "no decoder"
            else:
                if self._no_decoder:
                    logger.warning(f"A3 camera {self.port}: {self._decoder.name}, as {self._no_decoder}")
                try:
                    # On the HDU in /opt/custom_ros/foxglove_msgs, which is not on the ROS paths by default.
                    from foxglove_msgs.msg import CompressedVideo
                except ImportError as exc:
                    self._decoder, self._no_decoder = None, f"no foxglove_msgs ({exc})"
                else:
                    # Measured: best effort + volatile. A deep queue: every frame
                    # matters to the ones after it, so it rides out a busy
                    # executor rather than dropping.
                    self._subscription = ros.shared_node().create_subscription(
                        CompressedVideo,
                        f"/hal/{self.camera}/h265",
                        self._on_video,
                        ros.qos(reliable=False, depth=DUAL_QUEUE_DEPTH),
                    )
            if "dual" not in self.camera:
                logger.warning(f"A3 camera {self.port}: dual_h265 splits a stacked stereo picture; is this the dual camera?")
        if self._decoder is not None:
            self._await_keyframe = True
            self._gaps.restart()
            self._decoder.start()
        self._connected = True

    def disconnect(self):
        self._connected = False
        if self._decoder is not None:
            self._decoder.stop()

    def _on_image(self, serialized: bytes) -> None:
        self._rates.received += 1
        self.latest.push(serialized)

    def _on_video(self, msg: Any) -> None:
        # On the robot's one ROS executor thread, which the joint states share:
        # it must stay quick and never raise.
        received_at = time.monotonic()
        if not self._connected:
            return
        self._rates.received += 1
        try:
            # ASSUMPTION: foxglove's CompressedVideo schema, `timestamp` a
            # builtin_interfaces/Time; `data` is measured. Off the wire, so read
            # defensively: a missing stamp only loses the stamp age.
            stamp = getattr(msg, "timestamp", None)
            seconds = None if stamp is None else stamp.sec + stamp.nanosec * 1e-9
            if self._gaps.lost(received_at, seconds):
                # The units after a lost one refer to it: decoding them garbles the picture.
                self._rates.gaps += 1
                self._await_keyframe = True
            access_unit = bytes(msg.data)
            if self._await_keyframe or self._decoder.keyframes_only:
                if not h265.is_keyframe(access_unit):
                    return
                self._await_keyframe = False
            if not self._decoder.push(access_unit, received_at, seconds):
                self._await_keyframe = True
        except Exception:
            self._await_keyframe = True
            logger.exception(f"A3 camera {self.port}: could not queue an H.265 frame")

    def _on_decoded(self, frame: h265.Nv12Frame) -> None:
        self._rates.decoded += 1
        self.latest.push(frame, at=frame.received_at)

    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        import cv2

        if not issubclass(data_type, ImageData):
            raise ValueError(f"A3CameraBus only supports ImageData, got {data_type}")
        name = next(iter(self.components))
        cfg = self.cfg
        black = RawImage("bgr8", cfg.height, cfg.width, cfg.width * 3, bytes(cfg.height * cfg.width * 3))
        if self.transport_name == "fake":
            self.latest.push(black)
        try:
            if self._no_decoder and self.transport_name != "fake":
                raise ConnectionError(
                    f"no H.265 decoder for the A3's {self.port} camera ({self._no_decoder}); to read a raw "
                    "camera instead, set enabled: false on this module and true on one with source: image"
                )
            stale_s = STALE_FRAME_S if self._decoder is None else self._decoder.stale_s
            image, age = self.latest.get(f"the A3's {self.port} camera", stale_s=stale_s)
            pushed = self.latest.pushed
        except ConnectionError as exc:
            now = time.monotonic()
            if now - self._warned_at > WARN_EVERY_S:
                self._warned_at = now
                logger.warning(f"{exc}; sending black frames (is its topic enabled?)")
            image, age, pushed = black, 0.0, None
        if isinstance(image, bytes):
            image = unpack(image)
        if pushed is not None:
            self._count_read(pushed, image.stamp, age)
        # Downscaled before the rotation, so the rotated frame is the configured size.
        wide, tall = (cfg.height, cfg.width) if cfg.rotation in (90, -90) else (cfg.width, cfg.height)
        if isinstance(image, h265.Nv12Frame):
            frame = dual_eyes(image, cfg.eye or "left", (wide, tall))
        else:
            frame = decode(image, (wide, tall))
        if frame.shape[:2] != (tall, wide):
            frame = cv2.resize(frame, (wide, tall), interpolation=cv2.INTER_AREA)
        self.measured_capture_age = age
        return {name: self.archive_and_finish(name, rotate(frame, cfg.rotation), cfg)}

    def _count_read(self, pushed: int, stamp: float | None, age: float) -> None:
        """Counts a read of the ``pushed``-th frame, and every report_every_s logs the camera's rates."""
        rates = self._rates
        rates.reads += 1
        if pushed != self._last_pushed:
            self._last_pushed = pushed
            rates.new += 1
        rates.ages.append(age)
        if stamp is not None:
            rates.stamp_ages.append(time.time() - stamp)
        span = time.monotonic() - rates.since
        if not self.cfg.report_every_s or span < self.cfg.report_every_s:
            return
        ages_ms = np.array(rates.ages) * 1e3
        # ASSUMPTION: the robot stamps on the HDU's own wall clock, so this
        # age includes the robot's capture and encoding.
        stamp_ms = np.array(rates.stamp_ages) * 1e3
        stamped = (
            f" stamp_age_ms_mean={stamp_ms.mean():.0f} stamp_age_ms_max={stamp_ms.max():.0f}" if len(stamp_ms) else ""
        )
        logger.info(
            f"A3 camera stats {self.port} source={self.cfg.source} eye={self.cfg.eye or '-'}"
            f" decoder={self._decoder.name.replace(' ', '_') if self._decoder else '-'}"
            f" received_per_s={rates.received / span:.1f} decoded_per_s={rates.decoded / span:.1f}"
            f" reads_per_s={rates.reads / span:.1f} new_per_s={rates.new / span:.1f} gaps={rates.gaps}"
            f" age_ms_mean={ages_ms.mean():.0f} age_ms_max={ages_ms.max():.0f}{stamped}"
        )
        self._rates = _Rates()

    def is_calibrated(self) -> bool:
        return True


class A3Camera(Camera):
    bus_class = A3CameraBus

    rgb_image = ImageData()


class A3CameraConfig(ModuleConfig):
    calibration_file: str | None = None
    sensors: dict[str, A3CameraSensorConfig] = {}


class A3CameraModule(Module):
    """One of the A3's cameras, read from ``/hal/<camera>/image`` or its ``h265`` stream.

    The robot publishes those topics only after its ``EnableCameraImgTopic``
    call, a write on the robot that a person makes; this module never makes it.
    A project picks among cameras by declaring one module per camera and
    setting ``enabled`` in each yaml: a disabled one subscribes to and
    decodes nothing.
    """

    kind: str = "camera"
    #: On the robot's one ROS node (solarian_agibot.ros), like the joints.
    execution_mode = ExecutionMode.THREAD

    config_class = A3CameraConfig

    camera = A3Camera()

    def control_step(self):
        """Sensor-only: frames are published by ``update_observations``."""
