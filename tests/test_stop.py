"""A3Bridge.stop_motion: what it sends for each kind of movement, and what it says came of it."""

import concurrent.futures
import time

import numpy as np
import pytest

from solarian_agibot.operator import (
    STOP_FULL_BODY,
    STOP_NOT_UPRIGHT,
    STOP_REFUSED,
    STOP_UNCONFIRMED,
    STOPPED,
    StopOutcome,
)
from solarian_agibot_a3.bridge import (
    HANDBACK_IDLE_S,
    STOP_CONFIRM_S,
    STOP_MOVING_S,
    STOP_ZERO_S,
    A3Bridge,
    ReadOnlyRpc,
)
from solarian_agibot_a3.rpc import FakeRpc, RpcError
from solarian_agibot_a3.transport import FakeTransport

PERIOD_S = A3Bridge.period_s
STANDING = StopOutcome(standing=True)


class Clock:
    def __init__(self):
        self.t = time.monotonic()

    def __call__(self):
        return self.t


class Robot(FakeTransport):
    """An A3 with odometry; ``sway`` keeps its arms moving, as a motion of its own would."""

    def __init__(self, clock, **kwargs):
        super().__init__(**kwargs)
        self.clock = clock
        self.sway = False

    def odometry(self):
        return np.zeros(3), self.clock()

    def arm_state(self):
        if self.sway:
            self.arms.positions[0] = np.sin(5.0 * self.clock())
        return super().arm_state()


def make(clock, action="MOTION", **kwargs):
    robot = Robot(clock, action="PD_STAND", **kwargs)
    bridge = A3Bridge(robot, ReadOnlyRpc() if robot.read_only else FakeRpc())
    bridge.clock = clock
    for group in ("left_arm", "right_arm", "head"):
        bridge.hold(group)
    run(bridge, 0.05)
    robot.action = action
    run(bridge, 0.05)
    return bridge


def run(bridge, seconds):
    for _ in range(round(seconds / PERIOD_S)):
        bridge.clock.t += PERIOD_S
        bridge.step(bridge.clock.t)
        if bridge.pending_stop is not None:
            concurrent.futures.wait([bridge.pending_stop], timeout=2.0)


def called(bridge):
    return [name for name, _ in bridge.rpc.calls]


@pytest.fixture
def bridge():
    bridge = make(Clock())
    assert bridge.operator is None
    yield bridge
    bridge._rpc_pool.shutdown(wait=True)
    bridge._stop_pool.shutdown(wait=True)


def test_a_gesture_stops_where_it_is(bridge):
    robot = bridge.transport
    bridge.set_targets("right_arm", {3: 1.0})
    run(bridge, 0.2)
    sent = len(robot.arm_commands)

    bridge.stop_motion()
    run(bridge, 3.0)

    assert len(robot.arm_commands) == sent
    assert called(bridge) == ["arm_motion"], "no motion of the robot's plays, so its arms are not reset"
    assert bridge.stop_outcome == STANDING


def test_solarians_walk_brakes_then_hears_zero_for_a_while(bridge):
    robot = bridge.transport
    for _ in range(20):
        bridge.set_twist(0.2, 0.0, 0.0)
        run(bridge, PERIOD_S)
    before = len(robot.velocities)

    bridge.stop_motion()
    bridge.set_twist(0.2, 0.0, 0.0)
    run(bridge, STOP_ZERO_S + 1.0)

    forward = [v[0] for v in robot.velocities[before:]]
    assert 0.1 < forward[0] < 0.2 and forward[-1] == 0.0
    assert all(a >= b for a, b in zip(forward, forward[1:]))
    assert len(forward) == pytest.approx(STOP_ZERO_S / PERIOD_S, abs=2), "then the velocity topic is left alone"


def test_the_remotes_walk_hears_zero_velocity(bridge):
    robot = bridge.transport
    bridge.hand_over()
    run(bridge, 0.1)
    assert robot.velocities == []
    bridge.stop_motion()
    run(bridge, 3.0)
    assert robot.velocities and set(robot.velocities) == {(0.0, 0.0, 0.0)}
    assert bridge.operator == STOPPED and bridge.stop_outcome == STANDING


def test_the_robots_own_arm_motion_is_reset(bridge):
    bridge.rpc.playing = (True, "speech_10s")
    bridge.stop_motion(full_body=True)
    run(bridge, 3.0)
    assert bridge.rpc.calls == [("arm_motion", ()), ("reset_arm_motion", ("speech_10s",))], "and no dance is stopped"
    assert bridge.stop_outcome == STANDING


def test_an_arm_motion_is_reset_when_the_robot_does_not_say_whether_one_plays(bridge, monkeypatch):
    def arm_motion():
        raise RpcError("no such method")

    monkeypatch.setattr(bridge.rpc, "arm_motion", arm_motion)
    bridge.stop_motion()
    run(bridge, 3.0)
    assert called(bridge) == ["reset_arm_motion"]


def test_a_reset_that_fails_is_tried_twice_and_reported(bridge, monkeypatch):
    tried = []

    def reset(motion_id):
        tried.append(motion_id)
        raise RpcError("refused")

    monkeypatch.setattr(bridge.rpc, "reset_arm_motion", reset)
    bridge.rpc.playing = (True, "speech_10s")
    bridge.transport.sway = True
    bridge.stop_motion()
    run(bridge, STOP_CONFIRM_S + 1.0)
    assert tried == ["speech_10s"] * 2
    assert bridge.stop_outcome == StopOutcome(False, STOP_REFUSED)


def test_a_dance_inside_motion_is_not_cut_by_default_and_is_told_by_its_moving(bridge):
    bridge.transport.sway = True
    bridge.stop_motion()
    run(bridge, STOP_MOVING_S + 1.0)
    assert called(bridge) == ["arm_motion"]
    assert bridge.stop_outcome == StopOutcome(False, STOP_FULL_BODY)

    bridge.transport.sway = False
    run(bridge, HANDBACK_IDLE_S + 1.0)
    assert bridge.operator == STOPPED, "once it ends, the robot stays still"


def test_a_reported_dance_is_left_alone_by_default():
    bridge = make(Clock(), action="DANCE")
    bridge.stop_motion()
    run(bridge, 3.0)
    assert bridge.rpc.calls == [] and bridge.transport.velocities == []
    assert bridge.stop_outcome == StopOutcome(False, STOP_FULL_BODY)


def test_a_dance_is_stopped_only_when_enabled():
    bridge = make(Clock(), action="DANCE")
    bridge.stop_motion(full_body=True)
    run(bridge, 1.0)
    assert called(bridge) == ["stop_dance"], "its arms are not reset"
    assert bridge.stop_outcome is None
    bridge.transport.action = "MOTION"
    run(bridge, 2.0)
    assert bridge.stop_outcome == STANDING


@pytest.mark.parametrize(
    "action, reason", [("PASSIVE", STOP_NOT_UPRIGHT), ("LIE_DOWN", STOP_NOT_UPRIGHT), (None, STOP_UNCONFIRMED)]
)
def test_a_robot_not_known_to_be_on_its_feet_is_sent_nothing(action, reason):
    bridge = make(Clock(), action=action)
    bridge.stop_motion(full_body=True)
    run(bridge, 3.0)
    assert bridge.rpc.calls == [] and bridge.transport.velocities == []
    assert bridge.stop_outcome == StopOutcome(False, reason)


def test_falling_out_of_motion_during_a_stop_is_not_standing(bridge):
    bridge.stop_motion()
    run(bridge, 0.5)
    bridge.transport.action = "DAMPING"
    run(bridge, 0.5)
    assert bridge.stop_outcome == StopOutcome(False, STOP_NOT_UPRIGHT)


def test_without_odometry_a_walk_cannot_be_ruled_out(bridge, monkeypatch):
    monkeypatch.setattr(bridge.transport, "odometry", lambda: None)
    bridge.stop_motion()
    run(bridge, STOP_CONFIRM_S + 1.0)
    assert bridge.stop_outcome == StopOutcome(False, STOP_UNCONFIRMED)


def test_over_the_read_only_transport_nothing_is_sent_or_claimed():
    bridge = make(Clock(), read_only=True)
    bridge.stop_motion(full_body=True)
    run(bridge, 3.0)
    assert bridge.stop_outcome == StopOutcome(False, STOP_UNCONFIRMED)


def test_it_stays_stopped_until_resumed_even_put_back_in_motion(bridge):
    robot = bridge.transport
    bridge.stop_motion()
    run(bridge, 3.0)
    for action in ("PD_STAND", "MOTION"):
        robot.action = action
        run(bridge, 0.1)
    run(bridge, HANDBACK_IDLE_S + 1.0)
    assert bridge.operator == STOPPED

    bridge.resume()
    run(bridge, 0.1)
    assert bridge.operator is None and bridge.can_command


def test_what_was_wanted_before_or_during_the_stop_is_not_done_after_it(bridge):
    robot = bridge.transport
    bridge.set_targets("right_arm", {3: 1.0})
    run(bridge, 0.2)
    bridge.stop_motion()
    run(bridge, 0.1)
    bridge.set_targets("right_arm", {3: 0.4})
    bridge.resume()
    sent = len(robot.arm_commands)
    bridge.set_targets("right_arm", {3: 0.4})
    run(bridge, 0.5)
    assert len(robot.arm_commands) == sent


def test_app_mode_ends_a_stop(bridge):
    bridge.stop_motion()
    run(bridge, 0.1)
    bridge.hand_over()
    sent = len(bridge.transport.velocities)
    run(bridge, 0.5)
    assert bridge.operator == "hand_over" and len(bridge.transport.velocities) == sent


def test_a_second_stop_starts_over(bridge):
    bridge.transport.sway = True
    bridge.stop_motion()
    run(bridge, STOP_MOVING_S + 1.0)
    bridge.transport.sway = False
    bridge.stop_motion()
    assert bridge.stop_outcome is None
    run(bridge, 3.0)
    assert bridge.stop_outcome == STANDING


def test_closing_mid_brake_sends_a_last_zero(bridge):
    for _ in range(20):
        bridge.set_twist(0.2, 0.0, 0.0)
        run(bridge, PERIOD_S)
    bridge.stop_motion()
    run(bridge, 0.05)
    assert bridge.transport.velocities[-1][0] > 0.0
    bridge.close()
    assert bridge.transport.velocities[-1] == (0.0, 0.0, 0.0)
