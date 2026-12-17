"""The A3's microphones and speaker, as a solarian-voice backend (``backend: agibot-a3``).

What it hears: the robot's raw microphones, always on, for the live engine
only. The capture interleaves 8 microphones and 2 speaker references
(observed); a process of its own (``capture.py``) removes the robot's voice
from one microphone with ``solarian_agibot_a3.common.echo`` and streams it here.

Agibot's assistant keeps listening for its wake word unless a person has put
it in ``only_voice`` and restarted the robot; the backend reads its mode and
warns, but never changes it.

What it says goes to the speaker as a PCM stream on ``/audiohal/audio/playback``,
after asking the robot's audio focus for it.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import uuid
from typing import Literal

from pydantic import Field

from solarian_voice.backends import AudioBackend, AudioPlayer

from solarian_agibot_a3.common.audio import (
    PLAYBACK_LATENCY_S,
    SAMPLE_RATE,
    CaptureProcess,
    StreamPlayer,
    to_pcm,
)
from solarian_agibot_a3.common.echo import VoiceOptions, can_cancel
from solarian_agibot_a3.rpc import A3Rpc, RpcError

#: The only mode in which Agibot's assistant does not answer what Solarian's voice hears.
ASSISTANT_QUIET = "only_voice"
NO_CANCELLER = (
    "The A3's raw microphones hear the robot's own voice: install solarian-agibot-a3[aec] (WebRTC), "
    "set backend_options.canceller: localvqe with its two files, or set live.duplex: half."
)

logger = logging.getLogger(__name__)

CAPTURE_TOPIC = "/audiohal/audio/capture"
PLAYBACK_TOPIC = "/audiohal/audio/playback"
REQUEST_FOCUS = "/audio_5Fmsgs/srv/RequestAudioFocus"
ABANDON_FOCUS = "/audio_5Fmsgs/srv/AbandonAudioFocus"
GET_VOLUME = "/audio_5Fmsgs/srv/GetVolume"
#: Names this program to the robot's audio focus and playback.
PKG_NAME = "solarian"
#: As in the audio_play example of Agibot's A3 developer guide.
FOCUS_PRIORITY = 6
#: As on the X2: the focus service answers one request at a time.
FOCUS_CALL = {"attempts": 3, "timeout_s": 0.5}
#: Agibot's limit for the speaker: louder may damage it.
MAX_VOLUME = 70
#: The capture's queue, in messages. The A3 sends 8 ms messages (observed,
#: 125 a second), so this is about 0.5 s: audio read late is heard late.
CAPTURE_DEPTH = 64
#: s, the robot process's GIL switch interval once the voice streams; CPython's
#: default is 5 ms. The microphone reaches the live engine through two Python
#: threads of the robot process (the capture reader, then the voice loop),
#: and each 10 ms chunk takes the GIL several times. With the robot process's
#: main thread busy in pure Python and a handful of other busy threads, each
#: take waited up to a whole interval: the live engine counted 28-41 gaps of
#: over 100 ms in every 10 s on the HDU, with the audio intact but in bursts.
#: An offline reproduction (the real capture pipeline and reader, a loop that
#: sends each chunk, six pure-Python threads at 100%, 10 s per run, varying
#: run to run) went from 31-41 such gaps and a p99 of 200-291 ms at 5 ms to
#: 0-1 and 47-68 ms at 1 ms. ASSUMPTION: the extra GIL hand-offs cost the
#: RK3588 a few percent of a core; not measured there.
GIL_SWITCH_INTERVAL_S = 0.001


class A3VoiceOptions(VoiceOptions):
    """``backend_options`` of ``backend: agibot-a3``."""

    #: Only the raw microphones: the assistant's own stream is not wired.
    input: Literal["raw"] = "raw"
    #: Which of the 8 microphones (0-7) to listen to; 8 and 9 are the
    #: speaker's references. Measured with the robot standing and a person
    #: in front of it: the robot's echo reaches all 8 alike, the
    #: person reaches 0-3 about 10 dB louder than 4-7, and WebRTC with noise
    #: suppression leaves no echo above the room's noise; 2 is one of 0-3.
    #: Which group hears the person best depends on the robot's pose and
    #: where the person stands (lying down, 4-7 did).
    mic_channel: int = Field(2, ge=0, le=7)
    #: Hz, a high-pass on the microphone and the reference before the
    #: canceller; None or 0 turns it off. Outdoors, wind on 0-3 peaked near
    #: 62 Hz at up to -20 dBFS, all of it below 300 Hz, and no canceller
    #: removed it; 150 Hz keeps the speech above it.
    highpass_hz: float | None = 150.0
    #: The 127.0.0.1 port of the robot's ``AgentControlService``, to read the
    #: assistant's mode on start; a deployment fact, so set it from
    #: conf/deployment. Unset, the mode is not checked.
    agent_port: int | None = None

    def capture_settings(self) -> dict:
        """What the capture process needs: the options ``solarian_agibot_a3.common.echo`` knows."""
        return self.model_dump(include=set(VoiceOptions.model_fields))


def shorten_gil_switch_interval(interval_s: float = GIL_SWITCH_INTERVAL_S) -> None:
    """Lowers this process's GIL switch interval to ``interval_s``; never raises it.

    Process-wide: every thread of the robot process (the bridge, the camera
    callbacks, the modules) then hands the GIL over sooner. Logged once.
    """
    current = sys.getswitchinterval()
    if current <= interval_s:
        return
    sys.setswitchinterval(interval_s)
    logger.info(
        "GIL switch interval lowered from %.1f to %.1f ms for the A3's microphone stream.",
        current * 1e3,
        interval_s * 1e3,
    )


class A3AudioBackend(AudioBackend):
    streams = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.options = A3VoiceOptions.model_validate(cfg.backend_options)
        self.rpc = A3Rpc(agent_port=self.options.agent_port)
        self._capture: CaptureProcess | None = None
        self._playback = None
        self._holds_focus = False

    def start(self, on_speech_start, on_utterance) -> None:
        raise ValueError(
            "The A3's raw microphones stream to the live engine only: set engine: live, "
            "or backend: none for a robot without sound."
        )

    def start_stream(self, rate, on_audio) -> None:
        if rate != SAMPLE_RATE:
            raise ValueError(f"The A3's microphones stream at {SAMPLE_RATE} Hz; set live.audio_rate to {SAMPLE_RATE}.")
        try:
            cancel = can_cancel(self.options, self.cfg.live.duplex)
        except RuntimeError:
            raise RuntimeError(NO_CANCELLER) from None
        self._capture = CaptureProcess(
            "solarian_agibot_a3.capture", {"options": self.options.capture_settings(), "cancel": cancel}, "a3-voice"
        )
        self._capture.start(on_audio)
        shorten_gil_switch_interval()
        # Read only, and never in the way of the voice: each logs what it finds.
        self._check_assistant()
        self._warn_if_loud()

    def _check_assistant(self) -> None:
        """Warn when Agibot's assistant may answer what Solarian's voice hears; never changes its mode."""
        if self.options.agent_port is None:
            return
        try:
            mode = self.rpc.agent_run_mode()
        except RpcError as exc:
            logger.info("Could not read the mode of Agibot's assistant (%s).", exc)
            return
        if mode != ASSISTANT_QUIET:
            logger.warning(
                "Agibot's assistant is in %s mode: it still listens for its wake word and may answer beside "
                "Solarian. A person sets it to %s and restarts the robot (see the microphone page of Agibot's "
                "A3 developer guide).",
                mode or "an unknown",
                ASSISTANT_QUIET,
            )

    def _warn_if_loud(self) -> None:
        """Read the speaker's volume and warn above Agibot's limit; never changes it."""
        try:
            from audio_msgs.srv import GetVolume

            from solarian_agibot_a3.common import ros

            client = ros.shared_node().create_client(GetVolume, GET_VOLUME)
            # The request's default type, 0, is the built-in speaker.
            request = GetVolume.Request()
            response = ros.call(client, request, request.header, attempts=2, timeout_s=0.5)
        except Exception as exc:  # a check only: the voice runs without it
            logger.info("Could not read the A3's speaker volume (%s).", exc)
            return
        if response.audio_volume > MAX_VOLUME:
            logger.warning(
                "The A3's speaker is at volume %d, above Agibot's limit of %d: lower it in Agibot's app.",
                response.audio_volume,
                MAX_VOLUME,
            )

    def open_player(self, rate, delay_s) -> AudioPlayer:
        self._open_speaker()
        self._request_speaker()
        return StreamPlayer(rate, delay_s, lambda pcm, token: self._publish(pcm, rate, token))

    def _open_speaker(self) -> None:
        from audio_msgs.msg import AudioPlayback
        from audio_msgs.srv import AbandonAudioFocus, RequestAudioFocus

        from solarian_agibot_a3.common import ros

        if self._playback is not None:
            return
        node = ros.shared_node()
        # Observed on the robot: the speaker subscribes reliable + volatile.
        self._playback = node.create_publisher(AudioPlayback, PLAYBACK_TOPIC, ros.qos(reliable=True))
        self._request_focus = node.create_client(RequestAudioFocus, REQUEST_FOCUS)
        self._abandon_focus = node.create_client(AbandonAudioFocus, ABANDON_FOCUS)

    def _focus_request(self, kind):
        request = kind.Request()
        # The release is matched against the request field by field.
        request.focus_requester.pkg_name = PKG_NAME
        request.focus_requester.priority = FOCUS_PRIORITY
        return request

    def _request_speaker(self) -> None:
        from audio_msgs.srv import RequestAudioFocus

        from solarian_agibot_a3.common import ros

        request = self._focus_request(RequestAudioFocus)
        try:
            response = ros.call(self._request_focus, request, request.header, **FOCUS_CALL)
        except TimeoutError as exc:
            # ASSUMPTION, as on the X2: focus only ranks who plays.
            logger.warning("The A3 did not answer about its speaker (%s); playing anyway.", exc)
        else:
            if not response.focus_response.focus_gain:
                logger.warning("The A3 did not give Solarian the speaker; something with higher priority is playing.")
        self._holds_focus = True

    def _release_speaker(self, wait: bool = True) -> None:
        from audio_msgs.srv import AbandonAudioFocus

        from solarian_agibot_a3.common import ros

        release = self._focus_request(AbandonAudioFocus)
        if not wait:
            release.header.stamp = ros.now_msg()
            self._abandon_focus.call_async(release)
        else:
            try:
                ros.call(self._abandon_focus, release, release.header, **FOCUS_CALL)
            except TimeoutError as exc:
                logger.warning("The A3 did not answer when Solarian released its speaker (%s).", exc)
        self._holds_focus = False

    def play(self, chunks, sample_rate, stop: threading.Event) -> None:
        self._open_speaker()
        self._request_speaker()
        token = uuid.uuid4().hex
        first_at, seconds = None, 0.0
        try:
            for chunk in chunks:
                if stop.is_set():
                    self._interrupt(sample_rate)
                    return
                self._publish(to_pcm(chunk), sample_rate, token)
                first_at = time.monotonic() if first_at is None else first_at
                seconds += len(chunk) / sample_rate
            if first_at is not None:
                done_at = max(first_at + seconds, time.monotonic()) + PLAYBACK_LATENCY_S
                if stop.wait(max(0.0, done_at - time.monotonic())):
                    self._interrupt(sample_rate)
        finally:
            self._release_speaker()

    def _publish(self, pcm: bytes, sample_rate: int, token: str) -> None:
        from audio_msgs.msg import AudioPlayback

        from solarian_agibot_a3.common import ros

        msg = AudioPlayback()
        msg.stamps = ros.now_msg()
        msg.info.channels = 1
        msg.info.sample_rate = sample_rate
        # ASSUMPTION: the names AudioInfo's comments give as examples.
        msg.info.sample_format = "S16LE"
        msg.info.coding_format = "pcm"
        msg.data.data = pcm
        msg.pkg_name = PKG_NAME
        # A new token makes the speaker drop what it still holds of the old.
        msg.token_id = token
        self._playback.publish(msg)

    def _interrupt(self, sample_rate: int) -> None:
        self._publish(b"", sample_rate, uuid.uuid4().hex)

    def close(self) -> None:
        if self._capture is not None:
            capture, self._capture = self._capture, None
            capture.close()
        if self._playback is not None:
            # The speaker keeps playing what it holds; a new token drops it.
            self._interrupt(SAMPLE_RATE)
        if self._holds_focus:
            # Sent once, unanswered: shutdown does not wait seconds on the focus service.
            self._release_speaker(wait=False)
