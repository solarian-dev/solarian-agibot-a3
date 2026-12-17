"""Removing the robot's own voice from its raw microphones.

Agibot's raw capture interleaves the microphone channels with the speaker's
reference channels. :class:`EchoCanceller` cancels one microphone against
that reference, with WebRTC's audio processing (the ``aec`` extra) or
LocalVQE, a small neural canceller. The rest is for the capture process a
robot plugin runs on its own (``python -m <plugin>.capture``): it writes the
cleaned microphone as S16LE mono to stdout until stdin closes.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from typing import BinaryIO, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from solarian_voice.backends import OnAudio

from solarian_agibot_a3.common.audio import SAMPLE_RATE

logger = logging.getLogger(__name__)

#: The audio processing module takes exactly 10 ms per call.
APM_FRAME = SAMPLE_RATE // 100
#: The raw capture's queue, in messages of 30 ms: audio read late is heard late.
CAPTURE_DEPTH = 10
#: s a capture message may wait before the capture says it is behind, and how often it says so.
CAPTURE_LATE_S = 0.5
CAPTURE_WARN_EVERY_S = 10.0
NO_AEC = (
    "The robot's raw microphones hear the robot's own voice: pip install the plugin's [aec] extra (livekit) "
    "to cancel it, or set live.duplex: half, or backend_options.input: assistant."
)
#: Hz, the range ``highpass_hz`` may take.
HIGHPASS_RANGE_HZ = (20.0, 1000.0)
NO_LOCALVQE = (
    "backend_options.canceller: localvqe needs backend_options.localvqe_library and localvqe_model; "
    "or set canceller: webrtc."
)


class VoiceOptions(BaseModel):
    """``backend_options`` of an Agibot robot's voice backend; robot plugins subclass it to change defaults."""

    model_config = ConfigDict(extra="forbid")

    input: Literal["raw", "assistant"] = "raw"
    #: Which of the robot's microphones ``raw`` listens to. On the X2 all four
    #: hear the same within 1 dB; channel 1 tracks the speaker's echo best.
    mic_channel: int = 1
    #: What removes the robot's voice. ``webrtc`` (the ``aec`` extra) also
    #: mutes the person while the robot talks, so they cannot interrupt it:
    #: on the X2 the robot's voice reaches the microphones 25 dB louder than
    #: theirs. ``localvqe``, a small neural canceller, keeps them; it needs the
    #: two files below.
    canceller: Literal["webrtc", "localvqe"] = "webrtc"
    #: LocalVQE's ``liblocalvqe.so`` and its echo-only model
    #: (``localvqe-v1.4-aec-200K-f32.gguf``).
    localvqe_library: str | None = None
    localvqe_model: str | None = None
    #: WebRTC's noise suppression after the echo is removed. After LocalVQE
    #: it garbles the speech, so turn it off there.
    noise_suppression: bool = True
    #: WebRTC's adaptive gain. On the X2, speech a metre away reaches the
    #: microphones at about -50 dBFS; this lifts it to about -30, and the
    #: room's noise with it.
    auto_gain_control: bool = False
    #: Hz, the cutoff of a high-pass (:class:`HighPass`) on the microphone and
    #: the reference alike, before the canceller; None or 0 is none. For
    #: noise below speech that no canceller removes, such as wind.
    highpass_hz: float | None = None

    @field_validator("highpass_hz")
    @classmethod
    def _highpass_in_range(cls, value: float | None) -> float | None:
        if not value:
            return None
        low, high = HIGHPASS_RANGE_HZ
        if not low <= value <= high:
            raise ValueError(f"highpass_hz must be None, 0 or {low:.0f}-{high:.0f} Hz, got {value}")
        return value


#: One frame of the microphone and of the speaker's reference in, the
#: microphone without the echo out; S16LE mono at 16 kHz.
Cancel = Callable[[bytes, bytes], bytes]


def _webrtc_apm(options: VoiceOptions, echo_cancellation: bool):
    try:
        from livekit import rtc
    except ImportError:
        raise RuntimeError(NO_AEC) from None
    return rtc, rtc.AudioProcessingModule(
        echo_cancellation=echo_cancellation,
        noise_suppression=options.noise_suppression,
        high_pass_filter=True,
        auto_gain_control=options.auto_gain_control,
    )


def webrtc_canceller(options: VoiceOptions) -> Cancel:
    """Cancels 10 ms frames (``APM_FRAME``)."""
    rtc, apm = _webrtc_apm(options, echo_cancellation=True)

    def cancel(mic: bytes, ref: bytes) -> bytes:
        apm.process_reverse_stream(rtc.AudioFrame(ref, SAMPLE_RATE, 1, APM_FRAME))
        apm.set_stream_delay_ms(0)
        near = rtc.AudioFrame(bytearray(mic), SAMPLE_RATE, 1, APM_FRAME)
        apm.process_stream(near)
        return bytes(near.data)

    return cancel


def localvqe_canceller(options: VoiceOptions) -> tuple[Cancel, int]:
    """LocalVQE's echo canceller, and the frame it takes in samples (256)."""
    import ctypes

    if not (options.localvqe_library and options.localvqe_model):
        raise RuntimeError(NO_LOCALVQE)
    lib = ctypes.CDLL(options.localvqe_library)
    handle = ctypes.c_void_p
    pcm = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
    lib.localvqe_options_new.restype = handle
    lib.localvqe_options_set_model_path.argtypes = [handle, ctypes.c_char_p]
    lib.localvqe_options_set_threads.argtypes = [handle, ctypes.c_int]
    lib.localvqe_options_free.argtypes = [handle]
    lib.localvqe_new_with_options.restype = handle
    lib.localvqe_new_with_options.argtypes = [handle]
    lib.localvqe_hop_length.argtypes = [handle]
    lib.localvqe_last_error.restype = ctypes.c_char_p
    lib.localvqe_last_error.argtypes = [handle]
    lib.localvqe_process_frame_s16.argtypes = [handle, pcm, pcm, ctypes.c_int, pcm]
    settings = lib.localvqe_options_new()
    lib.localvqe_options_set_model_path(settings, options.localvqe_model.encode())
    # More threads only add jitter on the robot's busy computer: on the X2,
    # 5 ms per 16 ms frame on one core, a p99 of 70 ms on four.
    lib.localvqe_options_set_threads(settings, 1)
    ctx = lib.localvqe_new_with_options(settings)
    lib.localvqe_options_free(settings)
    if not ctx:
        raise RuntimeError(f"LocalVQE could not load {options.localvqe_model}")
    hop = lib.localvqe_hop_length(ctx)
    out = np.zeros(hop, dtype=np.int16)

    def cancel(mic: bytes, ref: bytes) -> bytes:
        if lib.localvqe_process_frame_s16(
            ctx, np.frombuffer(mic, dtype=np.int16), np.frombuffer(ref, dtype=np.int16), hop, out
        ):
            raise RuntimeError(f"LocalVQE: {lib.localvqe_last_error(ctx).decode()}")
        return out.tobytes()

    return cancel, hop


def webrtc_cleanup(options: VoiceOptions) -> Callable[[bytes], bytes] | None:
    """WebRTC's noise suppression and gain on audio whose echo is already
    removed; None when both are off. Holds back what does not fill 10 ms."""
    if not (options.noise_suppression or options.auto_gain_control):
        return None
    rtc, apm = _webrtc_apm(options, echo_cancellation=False)
    pending = b""

    def clean(pcm: bytes) -> bytes:
        nonlocal pending
        pcm = pending + pcm
        whole = len(pcm) - len(pcm) % (2 * APM_FRAME)
        out = []
        for start in range(0, whole, 2 * APM_FRAME):
            frame = rtc.AudioFrame(bytearray(pcm[start : start + 2 * APM_FRAME]), SAMPLE_RATE, 1, APM_FRAME)
            apm.process_stream(frame)
            out.append(bytes(frame.data))
        pending = pcm[whole:]
        return b"".join(out)

    return clean


class HighPass:
    """A 4th-order Butterworth high-pass on int16 channels, its state carried from call to call.

    Two biquads (bilinear transform, the cutoff prewarped, so -3 dB there),
    with the Qs of a 4th-order Butterworth. 4th order rather than 2nd: wind
    on the A3's microphones peaks near 60 Hz at up to -20 dBFS (measured),
    which a 2nd order at 150 Hz lowers by about 15 dB and this by about 31,
    while 300 Hz loses under 0.02 dB and 1 kHz nothing.

    Each call filters a block of samples by ``y = T x + O s`` and carries the
    state on by ``s = A x + P s`` (matrices built once per block length), so
    numpy does the work and the result does not depend on how the signal was
    cut into calls. Each column of the input is a channel with its own state.
    """

    #: The Qs of a 4th-order Butterworth's two sections.
    QS = (1 / (2 * np.cos(np.pi / 8)), 1 / (2 * np.cos(3 * np.pi / 8)))
    #: Samples per block, at most; longer calls are filtered in blocks.
    BLOCK = 512

    def __init__(self, cutoff_hz: float, rate: int = SAMPLE_RATE, channels: int = 1):
        self.cutoff_hz = cutoff_hz
        self.rate = rate
        a, b, c, d = self._state_space(cutoff_hz, rate)
        self._a, self._b, self._c, self._d = a, b, c, d
        self._state = np.zeros((len(a), channels))
        self._blocks: dict[int, tuple[np.ndarray, ...]] = {}

    @classmethod
    def _state_space(cls, cutoff_hz: float, rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """The two sections in series as ``s' = A s + B x``, ``y = C s + D x``."""
        w0 = 2 * np.pi * cutoff_hz / rate
        sections = []
        for q in cls.QS:
            alpha, cos = np.sin(w0) / (2 * q), np.cos(w0)
            a0 = 1 + alpha
            b0, b1, b2 = (1 + cos) / 2 / a0, -(1 + cos) / a0, (1 + cos) / 2 / a0
            a1, a2 = -2 * cos / a0, (1 - alpha) / a0
            # Transposed direct form II: y = b0 x + s1.
            sections.append((
                np.array([[-a1, 1.0], [-a2, 0.0]]), np.array([b1 - a1 * b0, b2 - a2 * b0]), np.array([1.0, 0.0]), b0,
            ))
        (a1_, b1_, c1_, d1_), (a2_, b2_, c2_, d2_) = sections
        a = np.block([[a1_, np.zeros((2, 2))], [np.outer(b2_, c1_), a2_]])
        b = np.concatenate([b1_, b2_ * d1_])
        c = np.concatenate([d2_ * c1_, c2_])
        return a, b, c, d2_ * d1_

    def _block(self, n: int) -> tuple[np.ndarray, ...]:
        if n not in self._blocks:
            if len(self._blocks) >= 8:
                # The capture's messages are all one length; anything else is rare.
                self._blocks.clear()
            a, b, c, d = self._a, self._b, self._c, self._d
            powers = [np.eye(len(a))]
            for _ in range(n):
                powers.append(a @ powers[-1])
            # h[0] = D, h[m] = C A^(m-1) B.
            h = np.array([d] + [c @ powers[m - 1] @ b for m in range(1, n)])
            index = np.arange(n)
            lag = index[:, None] - index[None, :]
            t = np.where(lag >= 0, h[np.clip(lag, 0, None)], 0.0)
            o = np.array([c @ powers[m] for m in range(n)])
            to_state = np.column_stack([powers[n - 1 - k] @ b for k in range(n)])
            self._blocks[n] = (t, o, to_state, powers[n])
        return self._blocks[n]

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        """``samples`` (n, channels) or (n,) int16, filtered and clipped to int16."""
        x = np.asarray(samples, dtype=np.float64)
        flat = x.ndim == 1
        # Not reshape(len(x), -1): an empty block (a short capture message) has no -1.
        x = x.reshape(len(x), 1 if flat else x.shape[1])
        out = np.empty_like(x)
        for start in range(0, len(x), self.BLOCK):
            chunk = x[start : start + self.BLOCK]
            t, o, to_state, carry = self._block(len(chunk))
            out[start : start + len(chunk)] = t @ chunk + o @ self._state
            self._state = to_state @ chunk + carry @ self._state
        out = np.clip(np.rint(out), -32768, 32767).astype(np.int16)
        return out[:, 0] if flat else out

    def reset(self) -> None:
        self._state[:] = 0.0


class EchoCanceller:
    """One microphone of the robot's raw capture, with the robot's own voice removed.

    Each capture message interleaves the microphone channels and then the
    speaker's reference channels, sampled together: on the X2 the echo
    reaches the microphones about 1 ms after its reference, so the delay is
    fixed and the canceller needs no alignment. The reference is the mean of
    its channels (the X2 speaker's two, identical within 0.1 %).

    With ``highpass_hz``, the microphone and the reference both go through
    the same :class:`HighPass` first: the canceller models the echo path as
    linear, and one filter on both keeps it so.
    """

    def __init__(
        self,
        on_audio: OnAudio,
        mic_channel: int,
        cancel: Cancel,
        frame: int = APM_FRAME,
        robot: str = "robot",
        highpass_hz: float | None = None,
    ):
        self._on_audio = on_audio
        self.mic_channel = mic_channel
        self._cancel = cancel
        self.frame = frame
        #: Names the robot in the log and errors: "the <robot>'s capture".
        self.robot = robot
        self._layout: tuple[int, int] | None = None
        self._pending = np.zeros((0, 2), dtype=np.int16)
        #: Filters the microphone and reference columns, each with its own state.
        self.highpass = HighPass(highpass_hz, channels=2) if highpass_hz else None

    def push(self, mic_channels: int, ref_channels: int, data: bytes) -> None:
        layout = (mic_channels, ref_channels)
        if layout != self._layout:
            if self._layout is not None:
                logger.warning(
                    "The %s's capture changed from %d+%d to %d+%d channels", self.robot, *self._layout, *layout
                )
            if self.mic_channel >= mic_channels or ref_channels == 0:
                raise ValueError(
                    f"The {self.robot} captures {mic_channels} microphones and {ref_channels} references; "
                    f"backend_options.mic_channel {self.mic_channel} cannot be cancelled"
                )
            self._layout = layout
            self._pending = self._pending[:0]
            if self.highpass is not None:
                self.highpass.reset()
        width = mic_channels + ref_channels
        samples = np.frombuffer(data, dtype="<i2")
        samples = samples[: len(samples) - len(samples) % width].reshape(-1, width)
        pair = np.empty((len(samples), 2), dtype=np.int16)
        pair[:, 0] = samples[:, self.mic_channel]
        pair[:, 1] = samples[:, mic_channels:].astype(np.int32).mean(axis=1)
        if self.highpass is not None:
            pair = self.highpass(pair)
        pending = np.concatenate([self._pending, pair])
        whole = len(pending) - len(pending) % self.frame
        if whole:
            frames = pending[:whole].reshape(-1, self.frame, 2)
            self._on_audio(b"".join(self._cancel(f[:, 0].tobytes(), f[:, 1].tobytes()) for f in frames))
        self._pending = pending[whole:]


def can_cancel(options: VoiceOptions, duplex: str) -> bool:
    """Whether the capture removes the robot's voice: webrtc needs the aec extra, localvqe its two files.

    ``duplex`` is the voice config's ``live.duplex``; without a canceller
    only ``half`` is allowed.
    """
    if options.canceller == "localvqe":
        files = (options.localvqe_library, options.localvqe_model)
        available, missing = all(path and os.path.exists(path) for path in files), NO_LOCALVQE
    else:
        available, missing = importlib.util.find_spec("livekit") is not None, NO_AEC
    if available:
        return True
    if duplex != "half":
        raise RuntimeError(missing)
    # Half duplex mutes the input while the robot talks: the echo is not heard either way.
    logger.info("No echo cancellation (%s is missing); half duplex keeps the echo out.", options.canceller)
    return False


def capture_stdout() -> BinaryIO:
    """The capture's stdout pipe, and file descriptor 1 pointed at stderr.

    The pipe gets the sound and nothing else: LocalVQE and Fast DDS print to
    file descriptor 1, and one odd byte shifts every sample after it.
    """
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    return out


def warn(text: str) -> None:
    """A line for the voice backend's log, from the capture process."""
    print(f"WARNING:{text}", file=sys.stderr, flush=True)


def make_capture_pipeline(settings: dict, out: BinaryIO, robot: str) -> EchoCanceller:
    """The capture's canceller, from the backend's ``{"options": ..., "cancel": bool}``.

    The cleaned S16LE goes to ``out``, flushed after every message; once the
    backend is gone (a broken pipe) the process exits.
    """
    options = VoiceOptions.model_validate(settings["options"])
    clean = None
    if not settings["cancel"]:
        cancel, frame = (lambda mic, ref: mic), APM_FRAME
    elif options.canceller == "localvqe":
        (cancel, frame), clean = localvqe_canceller(options), webrtc_cleanup(options)
    else:
        cancel, frame = webrtc_canceller(options), APM_FRAME

    def on_audio(pcm: bytes) -> None:
        try:
            out.write(clean(pcm) if clean else pcm)
            out.flush()
        except BrokenPipeError:
            os._exit(0)

    return EchoCanceller(on_audio, options.mic_channel, cancel, frame, robot, options.highpass_hz)
