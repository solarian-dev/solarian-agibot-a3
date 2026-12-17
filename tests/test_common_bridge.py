import logging
import math
import threading
import time

import numpy as np
import pytest

from solarian_agibot_a3.common.bridge import (
    BridgeRegistry,
    PeriodicBridge,
    TwistStream,
    integrate_odometry,
    smooth_toward,
)

# The X2's numbers.
PERIOD_S = 0.02
MAX_JOINT_SPEED = 2.0
SMOOTHING_S = 0.04
TWIST_TIMEOUT_S = 0.3
STOP_STREAM_S = 1.0


# ---- PeriodicBridge -----------------------------------------------------------
class Counting(PeriodicBridge):
    period_s = 0.005
    thread_name = "test-bridge"

    def __init__(self, fail_every=0):
        super().__init__()
        self.steps: list[float] = []
        self.fail_every = fail_every

    def step(self, now):
        self.steps.append(now)
        if self.fail_every and len(self.steps) % self.fail_every == 0:
            raise ValueError("bad cycle")


def wait_for(condition, timeout=2.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.005)
    assert condition()


def test_the_bridge_steps_on_its_own_thread_until_stopped():
    bridge = Counting()
    bridge.start()
    wait_for(lambda: len(bridge.steps) >= 5)
    assert bridge._thread.name == "test-bridge" and bridge._thread.daemon

    bridge.stop()
    assert not bridge._thread.is_alive()
    count = len(bridge.steps)
    time.sleep(0.03)
    assert len(bridge.steps) == count
    assert all(b > a for a, b in zip(bridge.steps, bridge.steps[1:]))


def test_a_failing_cycle_does_not_end_the_stream(caplog):
    bridge = Counting(fail_every=2)
    with caplog.at_level(logging.ERROR):
        bridge.start()
        wait_for(lambda: len(bridge.steps) >= 6)
        bridge.stop()
    assert "test-bridge cycle failed" in caplog.text


def test_a_warning_is_throttled_per_key(caplog):
    bridge = Counting()
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            bridge.warn("mode", "not standing")
        bridge.warn("head", "head waits")
    assert [r.getMessage() for r in caplog.records] == ["not standing", "head waits"]


# ---- BridgeRegistry -----------------------------------------------------------
class FakeBridge:
    def __init__(self, transport_name, fail=False):
        self.transport_name = transport_name
        self.fail = fail
        self.opened = 0
        self.closed = 0

    def open(self):
        if self.fail:
            raise ConnectionError("no robot")
        self.opened += 1

    def close(self):
        self.closed += 1


@pytest.fixture
def made():
    return []


@pytest.fixture
def registry(tmp_path, made):
    def make(name):
        made.append(FakeBridge(name))
        return made[-1]

    return BridgeRegistry("A3", make, str(tmp_path / "a3.lock"))


def test_every_attach_shares_one_bridge_closed_on_the_last_detach(registry, made):
    first = registry.attach("ros2")
    assert registry.attach("ros2") is first
    assert len(made) == 1 and first.opened == 1

    registry.detach("ros2")
    assert first.closed == 0
    registry.detach("ros2")
    assert first.closed == 1

    assert registry.attach("ros2") is not first, "a fresh bridge after the last detach"


def test_a_second_registry_on_the_same_lock_is_refused(registry, tmp_path):
    registry.attach("ros2")
    other = BridgeRegistry("A3", FakeBridge, str(tmp_path / "a3.lock"))

    with pytest.raises(RuntimeError, match="already commands the A3") as refused:
        other.attach("ros2")
    assert "run as threads" in str(refused.value)

    registry.detach("ros2")
    other.attach("ros2")
    other.detach("ros2")


def test_a_forked_child_does_not_keep_the_robot_locked(registry, tmp_path):
    import os
    import time

    registry.attach("ros2")
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child
        os.close(read)
        os.write(write, b"1")
        time.sleep(2.0)
        os._exit(0)
    try:
        os.close(write)
        assert os.read(read, 1) == b"1"
        registry.detach("ros2")
        other = BridgeRegistry("A3", FakeBridge, str(tmp_path / "a3.lock"))
        other.attach("ros2")  # the child is still alive
        other.detach("ros2")
    finally:
        os.close(read)
        os.kill(pid, 9)
        os.waitpid(pid, 0)


def test_the_lock_is_released_when_the_bridge_does_not_open(tmp_path):
    lock = str(tmp_path / "a3.lock")
    failing = BridgeRegistry("A3", lambda name: FakeBridge(name, fail=True), lock)

    with pytest.raises(ConnectionError):
        failing.attach("ros2")

    working = BridgeRegistry("A3", FakeBridge, lock)
    working.attach("ros2")
    working.detach("ros2")


def test_the_lock_is_released_when_the_bridge_cannot_be_made(tmp_path):
    lock = str(tmp_path / "a3.lock")

    def make(name):
        raise ImportError("no rclpy")

    with pytest.raises(ImportError):
        BridgeRegistry("A3", make, lock).attach("ros2")

    working = BridgeRegistry("A3", FakeBridge, lock)
    working.attach("ros2")
    working.detach("ros2")


def test_a_failing_unlocked_attach_keeps_the_robot_locked(tmp_path):
    lock = str(tmp_path / "a3.lock")
    registry = BridgeRegistry("A3", lambda name: FakeBridge(name, fail=name == "fake"), lock)
    registry.attach("ros2")

    with pytest.raises(ConnectionError):
        registry.attach("fake")

    with pytest.raises(RuntimeError, match="already commands the A3"):
        BridgeRegistry("A3", FakeBridge, lock).attach("ros2")
    registry.detach("ros2")


def test_two_locked_transports_share_one_lock_until_both_detach(tmp_path):
    lock = str(tmp_path / "a3.lock")
    registry = BridgeRegistry("A3", FakeBridge, lock, frozenset({"ros2", "zenoh"}))
    other = BridgeRegistry("A3", FakeBridge, lock)
    registry.attach("ros2")
    registry.attach("zenoh")

    registry.detach("ros2")
    with pytest.raises(RuntimeError, match="already commands the A3"):
        other.attach("ros2")

    registry.detach("zenoh")
    other.attach("ros2")
    other.detach("ros2")


def test_an_unlocked_transport_takes_no_lock(registry, tmp_path):
    registry.attach("fake")
    other = BridgeRegistry("A3", FakeBridge, str(tmp_path / "a3.lock"))
    other.attach("fake")
    other.attach("ros2")
    other.detach("ros2")


# ---- smooth_toward ------------------------------------------------------------
def test_published_targets_converge_within_the_rate_limit():
    sent, target = np.array([-0.4, 0.0]), np.array([1.0, 0.0])
    path = [sent]
    for _ in range(round(2.0 / PERIOD_S)):
        path.append(smooth_toward(path[-1], target, PERIOD_S, SMOOTHING_S, MAX_JOINT_SPEED))

    first = np.array([p[0] for p in path])
    assert first[1] == pytest.approx(-0.4, abs=MAX_JOINT_SPEED * PERIOD_S)
    assert np.max(np.abs(np.diff(first))) <= MAX_JOINT_SPEED * PERIOD_S + 1e-9
    assert first[-1] == pytest.approx(1.0, abs=0.01)
    assert np.allclose([p[1] for p in path], 0.0), "a joint at its target stays"


def test_a_small_step_is_low_passed_not_jumped():
    sent = smooth_toward(np.zeros(1), np.array([0.01]), PERIOD_S, SMOOTHING_S, MAX_JOINT_SPEED)
    assert sent[0] == pytest.approx(0.01 * PERIOD_S / (SMOOTHING_S + PERIOD_S))


def test_no_time_no_move():
    sent = np.array([0.1, -0.2])
    assert np.array_equal(smooth_toward(sent, np.array([1.0, 1.0]), 0.0, SMOOTHING_S, MAX_JOINT_SPEED), sent)


# ---- integrate_odometry -------------------------------------------------------
def test_odometry_walks_straight_ahead():
    assert np.allclose(integrate_odometry(np.zeros(3), np.array([0.2, 0.0, 0.0]), 0.5), [0.1, 0.0, 0.0])


def test_odometry_is_in_the_odometry_frame_when_turned():
    pose = np.array([1.0, 2.0, math.pi / 2])
    # Facing +y: forward is +y, left is -x.
    assert np.allclose(integrate_odometry(pose, np.array([0.2, 0.1, 0.0]), 1.0), [0.9, 2.2, math.pi / 2])


def test_odometry_of_a_turning_walk():
    pose = np.zeros(3)
    for _ in range(50):
        pose = integrate_odometry(pose, np.array([0.2, 0.0, math.pi / 2]), PERIOD_S)
    x, y, yaw = pose
    assert yaw == pytest.approx(math.pi / 2, abs=0.05)
    assert math.hypot(x, y) == pytest.approx(0.2 * 2 / math.pi * math.sqrt(2), abs=0.02)


# ---- TwistStream --------------------------------------------------------------
@pytest.fixture
def stream():
    return TwistStream(TWIST_TIMEOUT_S, STOP_STREAM_S)


def run(stream, seconds, start=0.0):
    """Step as the bridge does; the cycles that publish, as (t, twist)."""
    t, sent = start, []
    for _ in range(round(seconds / PERIOD_S)):
        t += PERIOD_S
        twist, publish = stream.step(t)
        if publish:
            sent.append((t, tuple(twist)))
    return t, sent


def test_nothing_streams_before_a_twist(stream):
    _, sent = run(stream, 1.0)
    assert sent == [] and not stream.streamed


def test_the_twist_times_out_and_zeros_stream_for_a_while(stream):
    stream.set(0.2, 0.0, 0.3)
    t, sent = run(stream, 0.1)
    assert sent[-1][1] == (0.2, 0.0, 0.3)

    t, sent = run(stream, 0.5, t)
    assert sent[-1][1] == (0.0, 0.0, 0.0)
    last_walking = max(at for at, twist in sent if any(twist))
    assert last_walking == pytest.approx(PERIOD_S + TWIST_TIMEOUT_S, abs=PERIOD_S)

    t, sent = run(stream, STOP_STREAM_S + 0.5, t)
    assert sent and sent[-1][0] <= last_walking + STOP_STREAM_S + 1e-9
    _, sent = run(stream, 0.5, t)
    assert sent == [], "streaming ends after the stop"
    assert stream.streamed


def test_cancel_stops_streaming_at_once(stream):
    stream.set(0.2, 0.0, 0.0)
    t, _ = run(stream, 0.1)
    stream.cancel()
    _, sent = run(stream, 0.5, t)
    assert sent == [] and not stream.streamed


def test_a_twist_set_from_another_thread_is_stamped_at_the_next_step(stream):
    setter = threading.Thread(target=stream.set, args=(0.2, 0.0, 0.0))
    setter.start()
    setter.join()
    # Set long before, by the cycle's clock, it still lasts from the next step.
    twist, publish = stream.step(100.0)
    assert publish and tuple(twist) == (0.2, 0.0, 0.0)
    twist, _ = stream.step(100.0 + TWIST_TIMEOUT_S)
    assert tuple(twist) == (0.2, 0.0, 0.0)
    twist, publish = stream.step(100.0 + TWIST_TIMEOUT_S + PERIOD_S)
    assert publish and not np.any(twist)


def test_the_published_twist_is_a_copy(stream):
    stream.set(0.2, 0.0, 0.0)
    twist, _ = stream.step(0.0)
    twist[0] = 9.0
    assert stream.step(0.01)[0][0] == 0.2
