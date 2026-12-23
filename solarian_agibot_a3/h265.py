"""H.265 decoders for the A3's compressed camera streams.

The robot publishes ``/hal/<camera>/h265`` as ``foxglove_msgs/CompressedVideo``:
one Annex-B access unit per message, a keyframe (IDR, carrying VPS/SPS/PPS)
about every 60 frames. A decoder takes access units in order, from a keyframe
on, and hands each decoded picture to its ``on_frame`` callback as an
:class:`Nv12Frame`, on a thread of its own.

Two decoders, tried in this order by :func:`open_decoder`:

- :class:`GstH265Decoder`: GStreamer's ``mppvideodec``, the RK3588's hardware
  decoder. Measured on the HDU for the 2400x3616 stereo stream: 1.8 ms of CPU
  per frame, about 0.05 cores at the stream's 25 fps.
- :class:`PyAvKeyframeDecoder`: PyAV in software, keyframes only. Decoding
  every frame of that stream measured 85 ms per frame (2.1 cores), which the
  HDU cannot spare; one keyframe every ~2.4 s costs about 0.04 cores.

With neither, :func:`open_decoder` says why and the camera sends black.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import logging
import math
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Iterator, NamedTuple

import numpy as np

from solarian_agibot.camera import STALE_FRAME_S

logger = logging.getLogger(__name__)

#: The pipeline measured on the HDU (GStreamer 1.22, rockchipmpp), with the
#: sink keeping only the newest picture. One access unit per buffer.
GST_PIPELINE = (
    "appsrc name=src is-live=false format=time "
    "caps=video/x-h265,stream-format=byte-stream,alignment=au "
    "! h265parse ! mppvideodec ! video/x-raw,format=NV12 "
    "! appsink name=sink sync=false max-buffers=1 drop=true emit-signals=true"
)
#: Elements the pipeline needs; a missing one names its GStreamer plugin.
GST_ELEMENTS = ("appsrc", "h265parse", "mppvideodec", "appsink")
#: Bytes queued in front of the decoder before new access units are dropped:
#: about 1.6 s of the ~25 kB frames at 25 fps. A dropped unit breaks the frames that
#: refer to it, so the camera then waits for the next keyframe.
MAX_BACKLOG_BYTES = 1_000_000
#: s a keyframe-only picture stays readable: keyframes come every ~2.4 s (60 frames at 25 fps).
KEYFRAME_STALE_S = 4.0
#: s between a decoder's repeated warnings.
WARN_EVERY_S = 10.0
#: NAL unit types of an H.265 random access point (BLA, IDR, CRA): decoding can start there.
IRAP_TYPES = range(16, 22)


class DecoderUnavailable(RuntimeError):
    """This computer cannot run the decoder; the message says what is missing."""


class Nv12Frame(NamedTuple):
    """A decoded picture: a Y plane of ``height`` rows of ``stride`` bytes, then
    interleaved UV rows of the same stride, half as many, from ``uv_offset``.

    ``data`` is bytes-like, or a context manager that yields it (a mapped
    GStreamer buffer). ``received_at`` is when its access unit arrived, on
    the monotonic clock; ``stamp`` the robot's time on it, s since the epoch,
    or None.
    """

    width: int
    height: int
    stride: int
    uv_offset: int
    data: Any
    received_at: float
    stamp: float | None


@contextmanager
def pixels(frame: Nv12Frame) -> Iterator[np.ndarray]:
    """``frame``'s bytes as a flat ``uint8`` array, valid inside the block only."""
    source = frame.data if hasattr(frame.data, "__enter__") else nullcontext(frame.data)
    with source as data:
        yield np.frombuffer(data, dtype=np.uint8)


def is_keyframe(access_unit: bytes) -> bool:
    """Whether the Annex-B ``access_unit`` holds a random access point."""
    i = access_unit.find(b"\x00\x00\x01")
    while 0 <= i < len(access_unit) - 3:
        if (access_unit[i + 3] >> 1) & 0x3F in IRAP_TYPES:
            return True
        i = access_unit.find(b"\x00\x00\x01", i + 3)
    return False


class _Throttled:
    """A warning logged at most every WARN_EVERY_S."""

    def __init__(self):
        self._at = -math.inf

    def warn(self, message: str) -> None:
        now = time.monotonic()
        if now - self._at > WARN_EVERY_S:
            self._at = now
            logger.warning(message)


class _GstMapInfo(ctypes.Structure):
    """GStreamer 1.x's ``GstMapInfo``."""

    _fields_ = [
        ("memory", ctypes.c_void_p),
        ("flags", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("maxsize", ctypes.c_size_t),
        ("user_data", ctypes.c_void_p * 4),
        ("_gst_reserved", ctypes.c_void_p * 4),
    ]


@functools.cache
def _libgstreamer() -> ctypes.CDLL | None:
    """libgstreamer through ctypes, to map a buffer in place; None where it does not load."""
    try:
        lib = ctypes.CDLL("libgstreamer-1.0.so.0")
    except OSError:
        return None
    lib.gst_buffer_get_size.argtypes = [ctypes.c_void_p]
    lib.gst_buffer_get_size.restype = ctypes.c_size_t
    lib.gst_buffer_map.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GstMapInfo), ctypes.c_int]
    lib.gst_buffer_map.restype = ctypes.c_int
    lib.gst_buffer_unmap.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GstMapInfo)]
    return lib


class _MappedBuffer:
    """A GStreamer sample's buffer, mapped for reading while in a ``with`` block.

    Mapped through ctypes, so the block reads the decoder's memory in place.
    Without gst-python's overrides (the HDU has none) PyGObject's
    ``MapInfo.data`` is a copy: 7.6 ms for the 13 MB stereo picture, all of
    it holding the GIL, which starved the robot process's voice and
    microphone threads. PyGObject's map stays as the fallback.
    """

    def __init__(self, sample: Any, gst: Any):
        # The sample holds the buffer, which goes back to the decoder's pool when released.
        self._sample, self._gst = sample, gst
        self._buffer = None
        self._info = None
        self._pointer: int | None = None

    def __enter__(self):
        self._buffer = self._sample.get_buffer()
        lib = _libgstreamer()
        # PyGObject hashes a boxed value by its C pointer, an implementation
        # detail, so the pointer is trusted only when the sizes agree.
        pointer = hash(self._buffer)
        if lib is not None and pointer > 0 and lib.gst_buffer_get_size(pointer) == self._buffer.get_size():
            info = _GstMapInfo()
            if not lib.gst_buffer_map(pointer, ctypes.byref(info), int(self._gst.MapFlags.READ)):
                raise RuntimeError("could not map a decoded GStreamer buffer")
            self._info, self._pointer = info, pointer
            return (ctypes.c_uint8 * info.size).from_address(info.data)
        ok, self._info = self._buffer.map(self._gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("could not map a decoded GStreamer buffer")
        return self._info.data

    def __exit__(self, *exc):
        if self._pointer is not None:
            _libgstreamer().gst_buffer_unmap(self._pointer, ctypes.byref(self._info))
        else:
            self._buffer.unmap(self._info)
        self._buffer = self._info = self._pointer = None
        return False


class GstH265Decoder:
    """``mppvideodec`` through GStreamer, from Python with PyGObject (``gi``).

    On the HDU, the system's PyGObject is visible in the venv through
    ``--system-site-packages``, and ``rockchipmpp`` provides ``mppvideodec``.
    """

    name = "GStreamer mppvideodec (hardware)"
    #: Every access unit goes in: a frame refers to the ones before it.
    keyframes_only = False
    #: s a picture stays readable.
    stale_s = STALE_FRAME_S

    def __init__(self, on_frame: Callable[[Nv12Frame], None]):
        try:
            import gi

            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except (ImportError, ValueError) as exc:
            raise DecoderUnavailable(f"no GStreamer for Python ({exc})") from exc
        Gst.init(None)
        missing = [name for name in GST_ELEMENTS if Gst.ElementFactory.find(name) is None]
        if missing:
            raise DecoderUnavailable(f"GStreamer has no {', '.join(missing)}")
        self._gst = Gst
        self._on_frame = on_frame
        self._lock = threading.Lock()
        #: pts (ns) -> the robot's stamp of the access unit with it.
        self._stamps: OrderedDict[int, float | None] = OrderedDict()
        self._warning = _Throttled()
        self._layout_logged = False
        self._pipeline = Gst.parse_launch(GST_PIPELINE)
        self._src = self._pipeline.get_by_name("src")
        self._sink = self._pipeline.get_by_name("sink")
        self._sink.connect("new-sample", self._new_sample)
        atexit.register(self.stop)

    def start(self) -> None:
        with self._lock:
            self._pipeline.set_state(self._gst.State.PLAYING)

    def stop(self) -> None:
        """Stops the pipeline and its threads; ``start`` runs it again."""
        with self._lock:
            self._pipeline.set_state(self._gst.State.NULL)
            self._stamps.clear()

    def push(self, access_unit: bytes, received_at: float, stamp: float | None) -> bool:
        """Queues ``access_unit``; False when it was dropped (backlog, or the pipeline failed)."""
        Gst = self._gst
        with self._lock:
            error = self._pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            if error is not None:
                err, debug = error.parse_error()
                self._warning.warn(f"{self.name} failed ({err.message}; {debug}); restarting it")
                self._pipeline.set_state(Gst.State.NULL)
                self._stamps.clear()
                self._pipeline.set_state(Gst.State.PLAYING)
                return False
            if self._src.get_property("current-level-bytes") > MAX_BACKLOG_BYTES:
                self._warning.warn(f"{self.name} is behind by {MAX_BACKLOG_BYTES} bytes; dropping frames")
                return False
            buffer = Gst.Buffer.new_wrapped(access_unit)
            # The arrival time rides through the decoder as the pts.
            buffer.pts = int(received_at * 1e9)
            self._stamps[buffer.pts] = stamp
            while len(self._stamps) > 64:
                self._stamps.popitem(last=False)
            return self._src.emit("push-buffer", buffer) == Gst.FlowReturn.OK

    def _new_sample(self, sink: Any) -> Any:
        # On GStreamer's streaming thread.
        Gst = self._gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buffer = sample.get_buffer()
        caps = sample.get_caps().get_structure(0)
        width, height = caps.get_value("width"), caps.get_value("height")
        stride, uv_offset, source = self._layout(buffer, width, height)
        if not self._layout_logged:
            self._layout_logged = True
            logger.info(f"{self.name}: {width}x{height} NV12, stride {stride}, UV at byte {uv_offset} ({source})")
        # ASSUMPTION: h265parse and mppvideodec carry each buffer's pts to its picture.
        if buffer.pts == Gst.CLOCK_TIME_NONE:
            received_at, stamp = time.monotonic(), None
        else:
            received_at = buffer.pts / 1e9
            # No lock: push holds self._lock while it feeds the pipeline, and
            # OrderedDict.pop is atomic under the GIL.
            stamp = self._stamps.pop(buffer.pts, None)
        self._on_frame(Nv12Frame(width, height, stride, uv_offset, _MappedBuffer(sample, Gst), received_at, stamp))
        return Gst.FlowReturn.OK

    @staticmethod
    def _layout(buffer: Any, width: int, height: int) -> tuple[int, int, str]:
        """(row stride, UV plane offset) of a decoded NV12 buffer, and where they came from.

        Measured: mppvideodec's rows are 2816 bytes for 2400 pixels, so the
        width is not the stride. Its video meta says so; without one the
        stride follows from the size.
        """
        try:
            from gi.repository import GstVideo

            meta = GstVideo.buffer_get_video_meta(buffer)
            if meta is not None:
                return int(meta.stride[0]), int(meta.offset[1]), "video meta"
        except (ImportError, ValueError, TypeError, AttributeError, IndexError):
            pass
        # ASSUMPTION: no rows of padding below either plane.
        stride = buffer.get_size() * 2 // (3 * height)
        return stride, stride * height, "buffer size"


class PyAvKeyframeDecoder:
    """PyAV (FFmpeg) in software, on a thread of its own, decoding keyframes only.

    A picture every ~2.4 s rather than 2 cores of the HDU. Each keyframe
    decodes alone, so the newest one waiting replaces any older.
    """

    name = "PyAV (software, keyframes only)"
    keyframes_only = True
    stale_s = KEYFRAME_STALE_S

    def __init__(self, on_frame: Callable[[Nv12Frame], None]):
        try:
            import av
        except ImportError as exc:
            raise DecoderUnavailable(f"no PyAV ({exc})") from exc
        self._av = av
        self._on_frame = on_frame
        self._condition = threading.Condition()
        self._pending: tuple[bytes, float, float | None] | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._warning = _Throttled()

    def start(self) -> None:
        with self._condition:
            if self._running:
                return
            self._running = True
        self._thread = threading.Thread(target=self._run, name="a3-h265-pyav", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._condition:
            self._running = False
            self._pending = None
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def push(self, access_unit: bytes, received_at: float, stamp: float | None) -> bool:
        with self._condition:
            self._pending = (access_unit, received_at, stamp)
            self._condition.notify_all()
        return True

    def _run(self) -> None:
        av = self._av
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or not self._running)
                if not self._running:
                    return
                access_unit, received_at, stamp = self._pending
                self._pending = None
            try:
                # A fresh decoder per keyframe, flushed: one that reorders
                # frames would otherwise hold the picture until the next one.
                context = av.CodecContext.create("hevc", "r")
                decoded = context.decode(av.Packet(access_unit)) + context.decode(None)
            except av.FFmpegError as exc:
                self._warning.warn(f"{self.name} could not decode a keyframe: {exc}")
                continue
            for picture in decoded:
                self._on_frame(self._nv12(picture, received_at, stamp))

    @staticmethod
    def _nv12(picture: Any, received_at: float, stamp: float | None) -> Nv12Frame:
        nv12 = picture.reformat(format="nv12")
        width, height = nv12.width, nv12.height
        luma, chroma = nv12.planes[0], nv12.planes[1]
        rows = np.vstack([
            np.frombuffer(luma, dtype=np.uint8).reshape(-1, luma.line_size)[:height, :width],
            np.frombuffer(chroma, dtype=np.uint8).reshape(-1, chroma.line_size)[: height // 2, :width],
        ])
        return Nv12Frame(width, height, width, width * height, rows, received_at, stamp)


#: Tried in order by open_decoder.
DECODERS = (GstH265Decoder, PyAvKeyframeDecoder)


def open_decoder(on_frame: Callable[[Nv12Frame], None]) -> tuple[Any | None, str]:
    """The first decoder this computer can run, and why the ones before it could not.

    ``(None, reasons)`` when none can.
    """
    reasons = []
    for decoder_class in DECODERS:
        try:
            return decoder_class(on_frame), "; ".join(reasons)
        except DecoderUnavailable as exc:
            reasons.append(f"{decoder_class.name}: {exc}")
    return None, "; ".join(reasons)
