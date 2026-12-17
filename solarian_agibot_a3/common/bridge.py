"""What every Agibot robot's link to its motion controller shares.

A robot's modules are separate, but the motion controller takes some of
their commands together, so every bus of the robot in the robot process
attaches to one bridge (:class:`BridgeRegistry`), which publishes on a
thread of its own (:class:`PeriodicBridge`). The modules therefore run as
threads of the robot process; a second process attaching to the robot is
refused.

The rest is the bridge's math: the low-pass and rate limit on published
joint targets, the odometry integrated from the twist sent, and how long a
walking twist streams.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class PeriodicBridge:
    """Runs :meth:`step` every :attr:`period_s` on a daemon thread.

    A subclass opens its transport and then calls :meth:`start`, and calls
    :meth:`stop` before it closes the transport.
    """

    #: s between cycles.
    period_s = 0.02
    thread_name = "agibot-bridge"

    def __init__(self):
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._warned_at: dict[str, float] = {}

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=self.thread_name, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        # Scheduled from the first cycle, not the last, so a slow cycle does
        # not shift every later one.
        next_at = time.monotonic()
        while not self._stop.is_set():
            try:
                self.step(time.monotonic())
            except Exception:  # noqa: BLE001 - one bad cycle must not end the stream
                logger.exception("%s cycle failed", self.thread_name)
            next_at += self.period_s
            self._stop.wait(max(0.0, next_at - time.monotonic()))

    def step(self, now: float) -> None:
        """One cycle at ``now``, a ``time.monotonic()`` reading."""
        raise NotImplementedError

    def warn(self, key: str, message: str) -> None:
        """Log ``message`` at most once every 10 s for each ``key``."""
        now = time.monotonic()
        if now - self._warned_at.get(key, -math.inf) > 10.0:
            self._warned_at[key] = now
            logger.warning(message)


class BridgeRegistry:
    """This process's bridges, one per transport, shared by every bus that attaches.

    ``make_bridge(transport_name)`` builds a bridge with ``open()`` and
    ``close()``. Over a transport in ``locked_transports`` (the real robot),
    the registry holds a file lock at ``lock_path`` while any of them is
    attached, so a second process is refused. Of the transports in
    ``exclusive_transports`` (those that command the robot), one process opens
    at most one: two bridges would each stream every joint to the robot.
    """

    def __init__(
        self,
        robot: str,
        make_bridge: Callable[[str], Any],
        lock_path: str,
        locked_transports: frozenset[str] = frozenset({"ros2"}),
        exclusive_transports: frozenset[str] = frozenset(),
    ):
        self.robot = robot
        self.make_bridge = make_bridge
        self.lock_path = lock_path
        self.locked_transports = locked_transports
        self.exclusive_transports = exclusive_transports
        self._lock = threading.Lock()
        self._bridges: dict[str, tuple[Any, int]] = {}
        self._lock_fd: int | None = None
        # A forked child (a video writer, a module process) inherits the fd,
        # and flock holds while any copy is open: without this, a child that
        # outlives the robot process keeps the robot locked.
        forget = weakref.WeakMethod(self._forget_lock_in_child)
        os.register_at_fork(after_in_child=lambda: (method := forget()) and method())

    def attach(self, transport_name: str) -> Any:
        """This process's bridge over ``transport_name``, opened on first use."""
        with self._lock:
            if transport_name in self._bridges:
                bridge, users = self._bridges[transport_name]
                self._bridges[transport_name] = (bridge, users + 1)
                return bridge
            if transport_name in self.exclusive_transports:
                other = self.exclusive_transports.intersection(self._bridges)
                if other:
                    raise RuntimeError(
                        f"{self.robot}: this process already commands the robot over "
                        f"'{min(other)}', so not also over '{transport_name}': give every module the same "
                        f"transport (the deployment's a3_transport; check for an overridden actuator_port)"
                    )
            # One lock for every locked transport: flock is per open file, so a
            # second fd on the same path would be refused by this very process.
            takes_lock = transport_name in self.locked_transports and self._lock_fd is None
            if takes_lock:
                self._lock_fd = self._lock_robot()
            try:
                bridge = self.make_bridge(transport_name)
                bridge.open()
            except Exception:
                if takes_lock:
                    self._unlock_robot()
                raise
            self._bridges[transport_name] = (bridge, 1)
            return bridge

    def detach(self, transport_name: str) -> None:
        with self._lock:
            bridge, users = self._bridges[transport_name]
            if users > 1:
                self._bridges[transport_name] = (bridge, users - 1)
                return
            del self._bridges[transport_name]
            bridge.close()
            if not self.locked_transports.intersection(self._bridges):
                self._unlock_robot()

    def _lock_robot(self) -> int:
        import fcntl

        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RuntimeError(
                f"Another process already commands the {self.robot}. Its modules share one "
                f"link to the robot, so they run as threads of the robot process: remove "
                "any `execution: process` from their conf/modules/*.yaml, and stop any "
                "other Solarian robot running on this computer."
            ) from None
        return fd

    def _forget_lock_in_child(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None
        self._bridges.clear()
        self._lock = threading.Lock()

    def _unlock_robot(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None


def smooth_toward(
    sent: np.ndarray, target: np.ndarray, dt: float, smoothing_s: float, max_speed: float,
) -> np.ndarray:
    """The next target to publish after ``sent``, toward ``target``.

    A low-pass with time constant ``smoothing_s`` (s), then at most
    ``max_speed * dt`` (rad/s times s) per joint. ``dt == 0`` does not move.
    """
    step = (target - sent) * (dt / (smoothing_s + dt) if dt else 0.0)
    limit = max_speed * dt
    return sent + np.clip(step, -limit, limit)


def integrate_odometry(pose: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
    """``pose`` (x, y in m, yaw in rad) after ``dt`` s at the body ``twist``
    (forward, lateral in m/s, angular in rad/s)."""
    x, y, yaw = pose
    forward, lateral, angular = twist
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        x + (c * forward - s * lateral) * dt,
        y + (s * forward + c * lateral) * dt,
        yaw + angular * dt,
    ])


class TwistStream:
    """When a bridge publishes the walking twist, and which.

    A twist lasts ``timeout_s`` after it was last set, and zeros keep
    streaming ``stop_stream_s`` after it stops, so the controller hears the
    stop. Thread-safe.
    """

    def __init__(self, timeout_s: float, stop_stream_s: float):
        self.timeout_s = timeout_s
        self.stop_stream_s = stop_stream_s
        self._lock = threading.Lock()
        self._twist = np.zeros(3)
        #: A twist set since the last step; it is stamped on the cycle's clock.
        self._twist_now = False
        self._twist_at = -math.inf
        self._streaming_until = -math.inf

    def set(self, forward: float, lateral: float, angular: float) -> None:
        with self._lock:
            self._twist = np.array([forward, lateral, angular], dtype=float)
            self._twist_now = True

    def step(self, now: float) -> tuple[np.ndarray, bool]:
        """The twist to publish at ``now``, and whether to publish this cycle."""
        with self._lock:
            if self._twist_now:
                self._twist_at, self._twist_now = now, False
            twist = self._twist.copy() if now - self._twist_at <= self.timeout_s else np.zeros(3)
            if np.any(twist):
                self._streaming_until = now + self.stop_stream_s
            return twist, now <= self._streaming_until

    def cancel(self) -> None:
        """Drop the twist and stop streaming now, as when a person takes the robot.

        Call it instead of :meth:`step` while the bridge publishes nothing.
        """
        with self._lock:
            self._twist = np.zeros(3)
            self._twist_now = False
            self._streaming_until = -math.inf

    @property
    def streamed(self) -> bool:
        """Whether a twist ever streamed since the last cancel; close sends a last zero then."""
        with self._lock:
            return self._streaming_until > -math.inf
