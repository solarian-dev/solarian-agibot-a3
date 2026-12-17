"""The latest frame of a robot's camera stream, for a camera bus to read."""

from __future__ import annotations

import threading
import time
from typing import Any

#: s a read waits for the first frame before it fails.
FIRST_FRAME_TIMEOUT_S = 3.0
#: s without a new frame before a read fails.
STALE_FRAME_S = 1.0


class LatestFrame:
    """The newest frame a subscription pushed, and when it came, on the monotonic clock."""

    def __init__(self):
        self._condition = threading.Condition()
        self._frame: Any = None
        self._frame_at = -float("inf")
        #: Frames pushed so far: which one a read got, without holding it.
        self.pushed = 0

    def push(self, frame: Any, at: float | None = None) -> None:
        """A new frame from the camera, which arrived ``at`` (monotonic s; now when None).

        A frame that took time to decode passes when its data arrived, so its
        age counts the decoding too.
        """
        with self._condition:
            self._frame = frame
            self._frame_at = time.monotonic() if at is None else at
            self.pushed += 1
            self._condition.notify_all()

    def get(
        self, label: str, timeout_s: float = FIRST_FRAME_TIMEOUT_S, stale_s: float = STALE_FRAME_S
    ) -> tuple[Any, float]:
        """The latest frame and its age in s.

        ``label`` names the camera in the errors, like ``the X2's ros2:rgb_head camera``.
        Raises ConnectionError when no frame comes within ``timeout_s`` or the
        latest is older than ``stale_s``.
        """
        with self._condition:
            if self._frame is None and not self._condition.wait_for(lambda: self._frame is not None, timeout=timeout_s):
                raise ConnectionError(f"no image from {label} in {timeout_s:.0f} s")
            frame, age = self._frame, time.monotonic() - self._frame_at
        if age > stale_s:
            raise ConnectionError(f"{label} sent nothing for {age:.1f} s")
        return frame, age


def rotate(frame, rotation: int):
    """``frame`` turned by ``rotation`` degrees clockwise (90, 180 or -90); any other value leaves it."""
    import cv2

    rotations = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, -90: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if rotation in rotations:
        return cv2.rotate(frame, rotations[rotation])
    return frame
