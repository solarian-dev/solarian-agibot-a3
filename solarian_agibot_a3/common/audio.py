"""An Agibot robot's microphones and speaker, the parts of a solarian-voice backend no robot changes.

The speech stream Agibot's assistant sends (:class:`UtteranceAssembler`,
:class:`SilenceFill`), the speaker's PCM stream (:class:`StreamPlayer`), and
the process that reads the raw microphones (:class:`CaptureProcess`).
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from typing import Callable

import numpy as np

from solarian_voice.backends import AudioPlayer, OnAudio

logger = logging.getLogger(__name__)

#: ``audio_vad_state`` values on ``/agent/process_audio_output``.
VAD_BEGIN, VAD_PROCESSING, VAD_END = 1, 2, 3
SAMPLE_RATE = 16_000
#: s between the last sample going out and it being heard.
PLAYBACK_LATENCY_S = 0.3
#: The capture's last stderr lines, logged if it dies.
CAPTURE_STDERR_LINES = 20


class UtteranceAssembler:
    """Joins the robot's speech stream into utterances."""

    def __init__(self):
        self._chunks: list[bytes] | None = None

    def push(self, state: int, pcm: bytes) -> tuple[bool, np.ndarray | None]:
        """One message: whether speech just started, and the utterance if it just ended."""
        if state == VAD_BEGIN:
            self._chunks = [pcm]
            return True, None
        if self._chunks is None:
            return False, None
        self._chunks.append(pcm)
        if state != VAD_END:
            return False, None
        samples = np.frombuffer(b"".join(self._chunks), dtype="<i2").astype(np.float32) / 32768.0
        self._chunks = None
        return False, samples

    def reset(self) -> None:
        self._chunks = None


def to_pcm(chunk: np.ndarray) -> bytes:
    """Mono float samples in [-1, 1] as the S16LE bytes the speaker takes."""
    return (np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class SilenceFill:
    """Makes the robot's speech segments one stream that keeps pace with real time.

    Speech goes out as it arrives; :meth:`tick` adds the zeros that keep the
    samples handed over level with the time passed. A burst (the robot sends
    the start of each utterance at once) puts the stream ahead, and the next
    silence lets real time catch up.
    """

    def __init__(self, rate: int, on_audio: OnAudio, clock: Callable[[], float] = time.monotonic):
        self.rate = rate
        self._on_audio = on_audio
        self._clock = clock
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._sent = 0

    def push(self, pcm: bytes) -> None:
        with self._lock:
            self._on_audio(pcm)
            self._sent += len(pcm) // 2

    def tick(self) -> None:
        with self._lock:
            now = self._clock()
            if self._started_at is None:
                self._started_at = now
            owed = int((now - self._started_at) * self.rate) - self._sent
            # Empty while a burst keeps the stream ahead: the session counts a
            # gap between calls as this process stalling, and it is not.
            self._on_audio(bytes(2 * max(owed, 0)))
            self._sent += max(owed, 0)


class StreamPlayer(AudioPlayer):
    """A continuous stream to a speaker that queues what it is sent.

    The speaker does not say how much it holds, so that is counted from what
    was published: it plays in real time from the first sample on. One token
    for the whole stream; a new one makes the speaker drop the old.
    """

    def __init__(
        self,
        rate: int,
        delay_s: float,
        publish: Callable[[bytes, str], None],
        latency_s: float = PLAYBACK_LATENCY_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(rate, delay_s)
        self._publish = publish
        self.latency_s = latency_s
        self._clock = clock
        self._lock = threading.Lock()
        self._token = uuid.uuid4().hex
        self._held: list[bytes] = []
        self._held_s = 0.0
        #: When what was published runs out, on the clock.
        self._plays_until = 0.0
        #: When the last speech published has been heard.
        self._voiced_until = 0.0

    def write(self, pcm: bytes, silent: bool = False) -> float:
        if not pcm:
            return 0.0
        with self._lock:
            now = self._clock()
            if silent and not self._held and self._voiced_until <= now:
                # Between turns. The speaker falls behind a little on every
                # message, so a stream of silence would build a backlog that
                # the next turn waits behind, unseen by this count.
                if self._plays_until <= now:
                    self._plays_until = 0.0
                return -len(pcm) / 2 / self.rate
            if self._plays_until > now:
                shift = 0.0
                if silent:
                    shift = self._recentre(self._plays_until - now, len(pcm) / 2 / self.rate)
                    if shift < 0:
                        return shift
                    pcm = bytes(2 * round(shift * self.rate)) + pcm
                self._send(pcm, now)
                if not silent:
                    self._voiced_until = self._plays_until
                return shift
            if self._plays_until and not self._held:
                self.gaps += 1
            self._held.append(pcm)
            self._held_s += len(pcm) / 2 / self.rate
            if self._held_s >= self.delay_s:
                self._send(b"".join(self._held), now)
                self._held, self._held_s = [], 0.0
                self._voiced_until = self._plays_until
        return 0.0

    def _send(self, pcm: bytes, now: float) -> None:
        self._publish(pcm, self._token)
        self._plays_until = max(self._plays_until, now) + len(pcm) / 2 / self.rate

    def clear(self) -> None:
        with self._lock:
            self._held, self._held_s = [], 0.0
            self._plays_until = self._voiced_until = 0.0
            self._token = uuid.uuid4().hex
            self._publish(b"", self._token)

    @property
    def buffered_s(self) -> float:
        with self._lock:
            ahead = max(0.0, self._plays_until - self._clock())
            held = 0.0 if ahead else max(0.0, self.delay_s - self._held_s)
            return held + self._held_s + ahead + self.latency_s


class CaptureProcess:
    """The raw microphones, read by ``python -m <module> <settings as JSON>`` in a process of its own.

    The child writes S16LE mono to stdout and runs until its stdin closes.
    Its stderr lines that start with ``WARNING:`` go to this log as warnings;
    if it exits with an error, its last :data:`CAPTURE_STDERR_LINES` lines are
    logged with it.
    """

    def __init__(self, module: str, settings: dict, name: str):
        self.module = module
        self.settings = settings
        #: Labels the threads (``<name>-capture``, ``<name>-capture-log``) and the log.
        self.name = name
        self._process: subprocess.Popen | None = None

    def start(self, on_audio: OnAudio) -> None:
        self._process = subprocess.Popen(
            [sys.executable, "-m", self.module, json.dumps(self.settings)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        threading.Thread(
            target=self._read, args=(self._process, on_audio), name=f"{self.name}-capture", daemon=True
        ).start()

    def _read(self, process: subprocess.Popen, on_audio: OnAudio) -> None:
        stderr: deque[str] = deque(maxlen=CAPTURE_STDERR_LINES)

        def relay_stderr() -> None:
            for raw in process.stderr:
                line = raw.decode(errors="replace").rstrip()
                if line.startswith("WARNING:"):
                    logger.warning(line.removeprefix("WARNING:"))
                stderr.append(line)

        relay = threading.Thread(target=relay_stderr, name=f"{self.name}-capture-log", daemon=True)
        relay.start()
        # read1: whatever the pipe holds, so a late read catches up in one call.
        while pcm := process.stdout.read1(65536):
            on_audio(pcm)
        code = process.wait()
        relay.join(timeout=1.0)
        if code and process is self._process:
            logger.error("The microphone capture (%s) stopped (exit %d):\n%s", self.name, code, "\n".join(stderr))

    def close(self) -> None:
        if self._process is None:
            return
        process, self._process = self._process, None
        process.stdin.close()
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            process.kill()
