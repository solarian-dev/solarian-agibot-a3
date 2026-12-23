import concurrent.futures
import logging
import math
import threading
import time

import numpy as np
import pytest

from solarian_agibot_a3 import bridge as bridge_module
from solarian_agibot_a3.bridge import (
    ACTION_LOST_S,
    ACTION_MAX_AGE_S,
    HANDBACK_IDLE_S,
    MAX_JOINT_SPEED,
    MAX_NORMALIZED,
    PLAYER_RETRY_S,
    REGISTRY,
    STATE_LOST_S,
    STATE_MAX_AGE_S,
    STOP_STREAM_S,
    VELOCITY_FULL_SCALE,
    A3Bridge,
    ReadOnlyRpc,
    make_bridge,
)
from solarian_agibot.bridge import BridgeRegistry
from solarian_agibot_a3.rpc import FakeRpc, RpcError, RpcRefused
from solarian_agibot_a3.transport import FakeTransport, RclpyTransport

PERIOD_S = A3Bridge.period_s


class Rpc:
    """motion_player's app manager: records calls, and fails while ``fail``."""

    def __init__(self):
        self.calls: list[str] = []
        self.fail = False

    def stop_motion_player(self):
        self.calls.append("stop")
        if self.fail:
            raise RpcError("app manager down")
        return {}

    def start_motion_player(self):
        self.calls.append("start")
        if self.fail:
            raise RpcError("app manager down")
        return {}


class GatedRpc(Rpc):
    """Each call is recorded at once and returns only when ``gate`` is set."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.gate.set()

    def stop_motion_player(self):
        self.calls.append("stop")
        self.gate.wait(5.0)
        return {}

    def start_motion_player(self):
        self.calls.append("start")
        self.gate.wait(5.0)
        return {}


class LateFailRpc(Rpc):
    """Its stop takes effect on the robot and then raises, as a timeout after the request would."""

    def stop_motion_player(self):
        self.calls.append("stop")
        raise RpcError("timed out")


class Clock:
    def __init__(self):
        self.t = time.monotonic()

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def robot(clock):
    robot = FakeTransport(action="PD_STAND")
    robot.clock = clock
    return robot


@pytest.fixture
def rpc():
    return Rpc()


def handed_over(robot, rpc, clock):
    """A bridge that saw a person put the robot from PD_STAND in MOTION."""
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    bridge.clock = clock
    run(bridge, clock, PERIOD_S)
    robot.action = "MOTION"
    run(bridge, clock, PERIOD_S)
    return bridge


@pytest.fixture
def bridge(robot, rpc, clock):
    bridge = handed_over(robot, rpc, clock)
    for group in ("left_arm", "right_arm", "head"):
        bridge.hold(group)
    yield bridge
    bridge._rpc_pool.shutdown(wait=True)


def run(bridge, clock, seconds):
    """Step the bridge as its thread would, letting each RPC call finish."""
    for _ in range(round(seconds / PERIOD_S)):
        clock.t += PERIOD_S
        bridge.step(clock.t)
        if bridge.pending_rpc is not None:
            concurrent.futures.wait([bridge.pending_rpc], timeout=2.0)


def wait_for_calls(rpc, count):
    """Wait for the RPC thread to have made ``count`` calls."""
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and len(rpc.calls) < count:
        time.sleep(0.001)


def sent_nothing(robot):
    return robot.arm_commands == [] and robot.neck_commands == [] and robot.velocities == []


# ---- the action gates every command -------------------------------------------
@pytest.mark.parametrize("action", ["PD_STAND", "PASSIVE", "stale", None])
def test_nothing_is_sent_and_nothing_called_outside_a_fresh_motion(robot, rpc, clock, caplog, action):
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    bridge.clock = clock
    for group in ("left_arm", "right_arm", "head"):
        bridge.hold(group)
    if action == "stale":
        robot.action, robot.action_at = "MOTION", clock.t - 2 * ACTION_MAX_AGE_S
    else:
        robot.action = action
    run(bridge, clock, 0.05)
    bridge.set_targets("right_arm", {3: 0.5})
    bridge.set_twist(0.2, 0.0, 0.0)

    with caplog.at_level(logging.WARNING):
        run(bridge, clock, 0.5)

    assert sent_nothing(robot)
    assert rpc.calls == []
    assert "a person puts it in MOTION before Solarian moves it" in caplog.text
    assert bridge.operator is None, "never having been in MOTION is no takeover"
    bridge._rpc_pool.shutdown(wait=True)


def test_commands_start_once_the_robot_is_put_in_motion_with_no_key(robot, rpc, clock):
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    bridge.clock = clock
    bridge.hold("right_arm")
    operators = []
    for _ in range(10):
        run(bridge, clock, PERIOD_S)
        operators.append(bridge.operator)
    robot.action = "MOTION"
    for _ in range(5):
        run(bridge, clock, PERIOD_S)
        operators.append(bridge.operator)
    bridge.set_targets("right_arm", {3: 0.5})
    bridge.set_twist(0.2, 0.0, 0.0)

    run(bridge, clock, 1.0)

    assert set(operators) == {None}, "no takeover, so no OPERATOR_TOOK_OVER nor CONTROL_RESUMED"
    assert rpc.calls == ["stop"]
    assert robot.arm_commands[-1][10] == pytest.approx(0.5, abs=0.01)
    assert robot.velocities
    bridge._rpc_pool.shutdown(wait=True)


@pytest.mark.parametrize("before", ["MOTION", "no report", "stale MOTION"])
def test_a_bridge_that_starts_with_the_robot_in_motion_waits_for_a_person(robot, rpc, clock, caplog, before):
    # A robot process started, or restarted, with the A3 already in MOTION.
    if before == "no report":
        robot.action = None
    else:
        robot.action = "MOTION"
        robot.action_at = clock.t - 2 * ACTION_MAX_AGE_S if before == "stale MOTION" else None
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    bridge.clock = clock
    bridge.hold("right_arm")
    run(bridge, clock, 0.1)
    robot.action, robot.action_at = "MOTION", None
    with caplog.at_level(logging.WARNING):
        run(bridge, clock, 0.1)
        bridge.set_targets("right_arm", {3: 0.5})
        bridge.set_twist(0.2, 0.0, 0.0)
        run(bridge, clock, 1.0)

    assert bridge.operator == "action" and not bridge.can_command
    assert "no person was seen putting it there" in caplog.text
    assert sent_nothing(robot) and rpc.calls == []

    robot.action = "PD_STAND"
    run(bridge, clock, 0.1)
    assert bridge.operator == "action"
    robot.action = "MOTION"
    run(bridge, clock, 0.1)
    assert bridge.operator is None
    bridge.set_targets("right_arm", {3: 0.4})
    run(bridge, clock, 1.0)
    assert rpc.calls == ["stop"]
    assert robot.arm_commands[-1][10] == pytest.approx(0.4, abs=0.01)
    bridge._rpc_pool.shutdown(wait=True)


def test_resume_hands_over_a_bridge_that_started_with_the_robot_in_motion(robot, rpc, clock):
    robot.action = "MOTION"
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    bridge.clock = clock
    bridge.hold("right_arm")
    run(bridge, clock, 0.1)
    assert bridge.operator == "action"

    bridge.resume()
    run(bridge, clock, 0.1)
    assert bridge.operator is None and bridge.can_command
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 1.0)

    assert rpc.calls == ["stop"]
    assert robot.arm_commands[-1][10] == pytest.approx(0.5, abs=0.01)
    bridge._rpc_pool.shutdown(wait=True)


def test_a_target_set_before_motion_is_dropped(bridge, robot, clock):
    robot.action = "PD_STAND"
    run(bridge, clock, 0.05)
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.1)
    robot.action = "MOTION"

    run(bridge, clock, 0.5)

    assert robot.arm_commands == []


# ---- read-only -----------------------------------------------------------------
def test_read_only_never_sends_nor_calls_whatever_happens(clock, rpc, caplog):
    robot = FakeTransport(read_only=True)
    robot.clock = clock
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    for group in ("left_arm", "right_arm", "head"):
        bridge.hold(group)

    with caplog.at_level(logging.WARNING):
        for action in ("MOTION", "PD_STAND", "MOTION"):
            robot.action = action
            bridge.set_targets("right_arm", {3: 0.5})
            bridge.set_targets("head", {0: 0.3})
            bridge.set_twist(0.2, 0.0, 0.0)
            run(bridge, clock, 0.5)
        bridge.resume()
        bridge.release("right_arm")
        bridge.release("left_arm")
        bridge.release("head")
        run(bridge, clock, 0.5)
        bridge.close()

    assert rpc.calls == []
    assert robot.arm_commands == robot.neck_commands == robot.velocities == []
    assert "before Solarian moves it" not in caplog.text


def test_the_read_only_bridge_has_a_transport_and_rpc_that_refuse():
    bridge = make_bridge("ros2_read_only")
    assert isinstance(bridge.transport, RclpyTransport) and bridge.transport.read_only
    assert isinstance(bridge.rpc, ReadOnlyRpc)
    for call in (bridge.rpc.stop_motion_player, bridge.rpc.start_motion_player):
        with pytest.raises(RpcRefused):
            call()
    bridge._rpc_pool.shutdown()


def test_make_bridge_picks_the_rpc_for_the_transport():
    fake = make_bridge("fake")
    assert isinstance(fake.transport, FakeTransport) and isinstance(fake.rpc, FakeRpc)
    robot = make_bridge("ros2")
    assert isinstance(robot.transport, RclpyTransport) and not robot.transport.read_only
    assert type(robot.rpc).__name__ == "A3Rpc"
    stamp0 = make_bridge("ros2_stamp0")
    assert isinstance(stamp0.transport, RclpyTransport) and not stamp0.transport.read_only
    assert stamp0.transport.zero_stamp and not robot.transport.zero_stamp
    assert type(stamp0.rpc).__name__ == "A3Rpc"
    assert {"ros2", "ros2_stamp0", "ros2_read_only"} <= REGISTRY.locked_transports
    assert "fake" not in REGISTRY.locked_transports
    assert REGISTRY.exclusive_transports == {"ros2", "ros2_stamp0", "ros2_player_neck", "ros2_pnc"}
    player = make_bridge("ros2_player_neck")
    assert player.transport.neck_topic == "/motion/player/neck_joint_command"
    assert robot.transport.neck_topic == "/motion/control/neck_joint_command"
    for bridge in (fake, robot, stamp0, player):
        bridge._rpc_pool.shutdown()


def test_one_process_commands_the_robot_over_one_transport_only(tmp_path):
    opened = []

    class Bridge:
        def __init__(self, name):
            self.name = name

        def open(self):
            opened.append(self.name)

        def close(self):
            pass

    registry = BridgeRegistry(
        "A3",
        Bridge,
        str(tmp_path / "lock"),
        locked_transports=frozenset({"ros2", "ros2_stamp0", "ros2_read_only"}),
        exclusive_transports=frozenset({"ros2", "ros2_stamp0"}),
    )
    registry.attach("ros2")
    registry.attach("ros2")
    registry.attach("ros2_read_only")
    with pytest.raises(RuntimeError, match="already commands the robot over 'ros2'"):
        registry.attach("ros2_stamp0")
    assert opened == ["ros2", "ros2_read_only"]
    registry.detach("ros2")
    registry.detach("ros2")
    registry.attach("ros2_stamp0")
    assert opened[-1] == "ros2_stamp0"
    registry.detach("ros2_stamp0")
    registry.detach("ros2_read_only")


# ---- motion_player ----------------------------------------------------------------
def test_motion_player_is_stopped_once_before_the_first_arm_command(bridge, robot, rpc, clock):
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.5)
    bridge.set_targets("head", {0: 0.2})
    run(bridge, clock, 0.5)

    assert rpc.calls == ["stop"]
    assert robot.neck_commands[-1][0] == pytest.approx(0.2, abs=0.01)


def test_nothing_is_commanded_until_the_stop_succeeded(bridge, robot, rpc, clock):
    clock.t += PERIOD_S
    bridge.step(clock.t)
    bridge.set_targets("left_arm", {0: 0.5})
    clock.t += PERIOD_S
    bridge.step(clock.t)
    assert bridge.pending_rpc is not None
    assert robot.arm_commands == [], "the cycle that asks for the stop does not command"

    concurrent.futures.wait([bridge.pending_rpc])
    clock.t += PERIOD_S
    bridge.step(clock.t)
    assert len(robot.arm_commands) == 1


def test_a_failed_stop_is_retried_no_faster_than_every_two_seconds(bridge, robot, rpc, clock, caplog):
    rpc.fail = True
    bridge.set_targets("right_arm", {3: 0.5})

    with caplog.at_level(logging.WARNING):
        run(bridge, clock, 3 * PLAYER_RETRY_S - PERIOD_S)

    assert rpc.calls == ["stop"] * 3
    assert robot.arm_commands == []
    assert "motion_player did not answer" in caplog.text

    rpc.fail = False
    run(bridge, clock, PLAYER_RETRY_S + 0.5)
    assert rpc.calls == ["stop"] * 4
    assert robot.arm_commands


def test_walking_alone_leaves_motion_player_running(bridge, robot, rpc, clock):
    for _ in range(50):
        bridge.set_twist(0.2, 0.0, 0.0)
        run(bridge, clock, PERIOD_S)

    assert rpc.calls == []
    assert robot.velocities and robot.arm_commands == []


def test_holding_a_pose_leaves_motion_player_running_until_a_group_moves(bridge, robot, rpc, clock):
    # An arm module holds where the joints stand from its first tick.
    bridge.set_targets("right_arm", {3: 0.0})
    bridge.set_targets("head", {0: 0.0})
    run(bridge, clock, 1.0)
    assert rpc.calls == []
    assert robot.arm_commands == [] and robot.neck_commands == []

    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.5)
    assert rpc.calls == ["stop"]
    assert robot.arm_commands


def test_a_move_asked_before_motion_does_not_stop_motion_player(bridge, robot, rpc, clock):
    robot.action = "PD_STAND"
    run(bridge, clock, 0.1)
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.2)
    robot.action = "MOTION"
    run(bridge, clock, 1.0)

    assert rpc.calls == [], "the target was dropped on entry into MOTION"
    assert robot.arm_commands == []


def test_motion_player_is_restored_when_the_last_group_is_released(bridge, robot, rpc, clock):
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.3)
    bridge.release("right_arm")
    bridge.release("left_arm")
    run(bridge, clock, 0.3)
    assert rpc.calls == ["stop"], "the head is still held"

    bridge.release("head")
    run(bridge, clock, 0.3)
    assert rpc.calls == ["stop", "start"]
    assert not bridge.player_stopped


def test_close_restores_motion_player_and_stops_the_walk(bridge, robot, rpc, clock):
    bridge.set_targets("right_arm", {3: 0.5})
    bridge.set_twist(0.2, 0.0, 0.0)
    run(bridge, clock, 0.3)
    robot.open()

    bridge.close()

    assert rpc.calls == ["stop", "start"]
    assert robot.velocities[-1] == (0.0, 0.0, 0.0)
    assert not robot.is_open


def test_the_exit_hook_restores_motion_player(robot, rpc, clock, monkeypatch):
    hooks = []
    monkeypatch.setattr(bridge_module.atexit, "register", hooks.append)
    monkeypatch.setattr(bridge_module.atexit, "unregister", hooks.remove)
    bridge = handed_over(robot, rpc, clock)
    bridge.open()
    bridge.stop()
    bridge.hold("left_arm")
    bridge.set_targets("left_arm", {0: 0.3})
    run(bridge, clock, 0.1)
    assert rpc.calls == ["stop"]

    [hook] = hooks
    hook()
    assert rpc.calls == ["stop", "start"]
    hook()
    assert rpc.calls == ["stop", "start"], "restored once"

    bridge.close()
    assert hooks == []


def test_no_arm_or_neck_command_while_motion_player_restarts(robot, clock):
    rpc = GatedRpc()
    bridge = handed_over(robot, rpc, clock)
    bridge.hold("right_arm")
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.3)
    bridge.release("right_arm")
    rpc.gate.clear()
    clock.t += PERIOD_S
    bridge.step(clock.t)
    wait_for_calls(rpc, 2)
    assert rpc.calls == ["stop", "start"] and not bridge.pending_rpc.done()

    bridge.hold("right_arm")
    bridge.hold("head")
    bridge.set_targets("right_arm", {3: -0.5})
    bridge.set_targets("head", {0: 0.2})
    published = len(robot.arm_commands), len(robot.neck_commands)
    for _ in range(50):
        clock.t += PERIOD_S
        bridge.step(clock.t)
    assert (len(robot.arm_commands), len(robot.neck_commands)) == published, "start_app is in flight"

    rpc.gate.set()
    concurrent.futures.wait([bridge.pending_rpc], timeout=2.0)
    clock.t += PERIOD_S
    bridge.step(clock.t)
    wait_for_calls(rpc, 3)
    assert rpc.calls == ["stop", "start", "stop"]
    assert (len(robot.arm_commands), len(robot.neck_commands)) == published, "until the new stop succeeded"

    run(bridge, clock, 1.0)
    assert robot.arm_commands[-1][10] == pytest.approx(-0.5, abs=0.01)
    assert robot.neck_commands[-1][0] == pytest.approx(0.2, abs=0.01)
    bridge._rpc_pool.shutdown(wait=True)


def test_a_stop_that_raised_is_still_undone_on_close(robot, clock):
    rpc = LateFailRpc()
    bridge = handed_over(robot, rpc, clock)
    bridge.hold("left_arm")
    bridge.set_targets("left_arm", {0: 0.3})
    run(bridge, clock, 0.1)
    assert rpc.calls == ["stop"] and robot.arm_commands == []

    bridge.close()

    assert rpc.calls == ["stop", "start"]


def test_a_stop_that_raised_is_still_undone_on_a_takeover(robot, clock):
    rpc = LateFailRpc()
    bridge = handed_over(robot, rpc, clock)
    bridge.hold("left_arm")
    bridge.set_targets("left_arm", {0: 0.3})
    run(bridge, clock, 0.1)
    robot.action = "PD_STAND"
    run(bridge, clock, PLAYER_RETRY_S + 0.1)

    assert bridge.operator == "action"
    assert rpc.calls == ["stop", "start"]
    assert not bridge.player_maybe_stopped
    assert robot.arm_commands == []
    bridge._rpc_pool.shutdown(wait=True)


def test_the_exit_hook_stops_the_running_bridge_before_restoring_motion_player(robot, clock, monkeypatch):
    hooks = []
    monkeypatch.setattr(bridge_module.atexit, "register", hooks.append)
    monkeypatch.setattr(bridge_module.atexit, "unregister", hooks.remove)
    rpc = Rpc()
    sent_at_start = []
    rpc.start_motion_player = lambda: (rpc.calls.append("start"), sent_at_start.append(len(robot.arm_commands)))
    bridge = handed_over(robot, rpc, clock)
    bridge.hold("left_arm")
    bridge.open()
    try:
        bridge.set_targets("left_arm", {0: 0.3})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not robot.arm_commands:
            time.sleep(0.01)
        assert robot.arm_commands, "the thread commands the arm"

        [hook] = hooks
        hook()
        time.sleep(0.1)

        assert rpc.calls == ["stop", "start"]
        assert not bridge._thread.is_alive()
        assert sent_at_start == [len(robot.arm_commands)], "no arm command once the restart is asked"
    finally:
        bridge.close()


def test_a_bridge_that_never_stopped_motion_player_never_restarts_it(bridge, rpc, clock):
    run(bridge, clock, 0.2)
    bridge.close()
    assert rpc.calls == []


# ---- takeover --------------------------------------------------------------------
def test_leaving_motion_is_a_takeover_until_the_robot_is_back_in_motion(bridge, robot, rpc, clock, caplog):
    bridge.set_targets("right_arm", {3: 0.5})
    for _ in range(30):
        bridge.set_twist(0.2, 0.0, 0.0)
        run(bridge, clock, PERIOD_S)
    assert rpc.calls == ["stop"]

    robot.action = "PD_STAND"
    with caplog.at_level(logging.WARNING):
        run(bridge, clock, 0.1)
    assert all(target is None for target in bridge._targets.values())
    arms, velocities = len(robot.arm_commands), len(robot.velocities)
    bridge.set_targets("right_arm", {3: -0.5})
    bridge.set_twist(0.2, 0.0, 0.0)
    run(bridge, clock, 0.5)

    assert bridge.operator == "action"
    assert "the robot left MOTION for PD_STAND" in caplog.text
    assert rpc.calls == ["stop", "start"]
    assert (len(robot.arm_commands), len(robot.velocities)) == (arms, velocities)
    assert not bridge.twist.streamed

    robot.action = "MOTION"
    run(bridge, clock, 0.1)
    assert bridge.operator is None
    assert len(robot.velocities) == velocities, "the twist set during the takeover is dropped"
    assert len(robot.arm_commands) == arms, "each group waits for its module's next target"

    # The target its module held before is no request to go back there.
    for _ in range(20):
        bridge.set_targets("right_arm", {3: -0.5})
        run(bridge, clock, PERIOD_S)
    assert rpc.calls == ["stop", "start"] and len(robot.arm_commands) == arms

    bridge.set_targets("right_arm", {3: -0.4})
    run(bridge, clock, 1.0)
    assert rpc.calls == ["stop", "start", "stop"]
    assert robot.arm_commands[-1][10] == pytest.approx(-0.4, abs=0.01)


def test_a_short_gap_in_the_action_reports_commands_nothing_and_yields_nothing(bridge, robot, rpc, clock, caplog):
    bridge.set_targets("left_arm", {0: 1.0})
    bridge.set_targets("head", {0: 0.3})
    run(bridge, clock, 0.2)
    assert rpc.calls == ["stop"] and robot.arm_commands and robot.neck_commands
    robot.arms.positions[0] = -0.5  # where the arm went while the reports were missing
    robot.action_at = clock.t - ACTION_MAX_AGE_S
    arms, neck = len(robot.arm_commands), len(robot.neck_commands)

    with caplog.at_level(logging.WARNING):
        run(bridge, clock, ACTION_LOST_S - ACTION_MAX_AGE_S - 0.1)
        bridge.set_twist(0.2, 0.0, 0.0)
        run(bridge, clock, 0.05)

    assert bridge.action_gap and not bridge.can_command
    assert (len(robot.arm_commands), len(robot.neck_commands), robot.velocities) == (arms, neck, [])
    assert bridge.operator is None
    assert rpc.calls == ["stop"], "motion_player stays stopped"
    assert bridge._targets["left_arm"] is not None, "the held targets are kept"
    assert len([r for r in caplog.records if "last action report" in r.getMessage()]) == 1, "throttled"
    assert "Solarian stops moving the robot" not in caplog.text

    robot.action_at = None
    run(bridge, clock, 2.0)

    assert not bridge.action_gap and bridge.operator is None
    assert rpc.calls == ["stop"]
    after = np.array([arms[0] for arms in robot.arm_commands[arms:]])
    assert after[0] == pytest.approx(-0.5, abs=MAX_JOINT_SPEED * PERIOD_S + 1e-9), "from where the joints stand"
    assert np.max(np.abs(np.diff(after))) <= MAX_JOINT_SPEED * PERIOD_S + 1e-9
    assert after[-1] == pytest.approx(1.0, abs=0.01)
    assert robot.neck_commands[-1] == pytest.approx([0.3, 0.0], abs=0.01)


def test_the_events_see_no_takeover_in_a_short_gap(robot, rpc, clock):
    bridge = handed_over(robot, rpc, clock)
    seen = []
    try:
        run(bridge, clock, 0.1)
        robot.action_at = clock.t
        for _ in range(round((ACTION_LOST_S - 0.1) / PERIOD_S)):
            run(bridge, clock, PERIOD_S)
            seen.append(bridge.operator)
        robot.action_at = None
        run(bridge, clock, 0.1)
        seen.append(bridge.operator)
    finally:
        bridge._rpc_pool.shutdown(wait=True)
    assert set(seen) == {None}, "OperatorEvents would emit neither OPERATOR_TOOK_OVER nor CONTROL_RESUMED"


def test_a_gap_past_the_lost_threshold_is_a_takeover(bridge, robot, rpc, clock, caplog):
    bridge.set_targets("left_arm", {0: 1.0})
    run(bridge, clock, 0.2)
    robot.action_at = clock.t
    with caplog.at_level(logging.WARNING):
        run(bridge, clock, ACTION_LOST_S + 0.1)
    assert bridge.operator == "action"
    assert "left MOTION for no report" in caplog.text
    assert rpc.calls == ["stop", "start"], "motion_player is restored"
    assert all(target is None for target in bridge._targets.values())


def lost_gap(bridge, robot, clock):
    """Command the left arm, then lose the action reports past ACTION_LOST_S, then have them come back in MOTION."""
    bridge.set_targets("left_arm", {0: 1.0})
    run(bridge, clock, 0.2)
    robot.action_at = clock.t
    run(bridge, clock, ACTION_LOST_S + 0.1)
    assert bridge.operator == "action"
    robot.action_at = None


def test_motion_reports_back_after_a_lost_gap_wait_for_a_person(bridge, robot, rpc, clock, caplog):
    lost_gap(bridge, robot, clock)
    commands = len(robot.arm_commands)
    with caplog.at_level(logging.WARNING):
        run(bridge, clock, 0.1)
        bridge.set_targets("left_arm", {0: -0.5})
        bridge.set_twist(0.2, 0.0, 0.0)
        run(bridge, clock, 1.0)

    assert bridge.operator == "action" and not bridge.can_command
    assert "reports came back" in caplog.text
    assert len(robot.arm_commands) == commands and robot.velocities == []
    assert rpc.calls == ["stop", "start"]

    # A person takes it out of MOTION and back.
    robot.action = "PD_STAND"
    run(bridge, clock, 0.1)
    assert bridge.operator == "action"
    robot.action = "MOTION"
    run(bridge, clock, 0.1)
    assert bridge.operator is None and bridge.can_command
    assert len(robot.arm_commands) == commands, "each group waits for its module's next target"
    bridge.set_targets("left_arm", {0: -0.4})
    run(bridge, clock, 1.0)
    assert rpc.calls == ["stop", "start", "stop"]
    assert robot.arm_commands[-1][0] == pytest.approx(-0.4, abs=0.01)


def test_resume_hands_back_after_a_lost_gap(bridge, robot, rpc, clock):
    lost_gap(bridge, robot, clock)
    run(bridge, clock, 0.1)
    assert bridge.operator == "action"

    bridge.resume()
    run(bridge, clock, 0.1)
    assert bridge.operator is None and bridge.can_command
    commands = len(robot.arm_commands)
    bridge.set_targets("left_arm", {0: 1.0})
    run(bridge, clock, 0.2)
    assert len(robot.arm_commands) == commands, "the target held before the takeover is not driven again"
    bridge.set_targets("left_arm", {0: -0.4})
    run(bridge, clock, 1.0)
    assert robot.arm_commands[-1][0] == pytest.approx(-0.4, abs=0.01)


def test_a_person_seen_in_another_action_before_a_gap_hands_over_on_motion(bridge, robot, rpc, clock):
    robot.action = "PD_STAND"
    run(bridge, clock, 0.1)
    assert bridge.operator == "action"
    robot.action = None
    run(bridge, clock, ACTION_LOST_S + 0.1)
    robot.action = "MOTION"
    run(bridge, clock, 0.1)

    assert bridge.operator is None, "the last report seen was PD_STAND: a person put it in MOTION"


def test_a_fresh_report_of_another_action_yields_at_once_even_in_a_gap(bridge, robot, rpc, clock):
    bridge.set_targets("left_arm", {0: 1.0})
    run(bridge, clock, 0.2)
    robot.action_at = clock.t
    run(bridge, clock, 1.0)
    assert bridge.operator is None

    robot.action, robot.action_at = "PD_STAND", None
    run(bridge, clock, PERIOD_S)

    assert bridge.operator == "action"
    run(bridge, clock, 0.1)
    assert rpc.calls == ["stop", "start"]


def test_app_mode_commands_nothing_in_motion_until_a_person_takes_it_out_and_back(bridge, robot, rpc, clock):
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.1)
    assert rpc.calls == ["stop"]

    bridge.hand_over()
    run(bridge, clock, 0.1)
    arms = len(robot.arm_commands)
    bridge.set_targets("right_arm", {3: -0.5})
    bridge.set_twist(0.2, 0.0, 0.0)
    run(bridge, clock, 0.5)

    assert bridge.operator == "hand_over"
    assert rpc.calls == ["stop", "start"], "motion_player gets the arms and neck back"
    assert len(robot.arm_commands) == arms and robot.velocities == []

    robot.action = "PD_STAND"
    run(bridge, clock, 0.1)
    assert bridge.operator == "hand_over", "leaving MOTION keeps app mode"
    robot.action = "MOTION"
    run(bridge, clock, 0.1)
    assert bridge.operator is None


def standing(bridge, robot, clock, seconds, pose=(0.0, 0.0, 0.0)):
    """Step the bridge with the robot's odometry reporting ``pose``, freshly."""
    for _ in range(round(seconds / PERIOD_S)):
        robot.pose = (np.array(pose), clock.t + PERIOD_S)
        run(bridge, clock, PERIOD_S)


def test_app_mode_ends_once_the_robot_stands_still_for_a_minute(bridge, robot, rpc, clock):
    bridge.hand_over()

    standing(bridge, robot, clock, HANDBACK_IDLE_S - 1.0)
    assert bridge.operator == "hand_over"
    standing(bridge, robot, clock, 1.5)

    assert bridge.operator is None


def test_a_walk_or_an_arm_move_in_app_mode_starts_the_minute_again(bridge, robot, rpc, clock):
    bridge.hand_over()

    standing(bridge, robot, clock, HANDBACK_IDLE_S - 10.0)
    standing(bridge, robot, clock, 10.0, pose=(0.3, 0.0, 0.0))
    standing(bridge, robot, clock, HANDBACK_IDLE_S - 10.0, pose=(0.3, 0.0, 0.0))
    robot.arms.positions[3] = 0.4
    standing(bridge, robot, clock, HANDBACK_IDLE_S - 1.0, pose=(0.3, 0.0, 0.0))
    assert bridge.operator == "hand_over"

    standing(bridge, robot, clock, 1.5, pose=(0.3, 0.0, 0.0))
    assert bridge.operator is None


def test_app_mode_does_not_end_by_itself_without_odometry_or_outside_motion(bridge, robot, rpc, clock):
    bridge.hand_over()
    run(bridge, clock, HANDBACK_IDLE_S + 5.0)
    assert bridge.operator == "hand_over", "without odometry a walk does not show"

    robot.action = "PD_STAND"
    standing(bridge, robot, clock, HANDBACK_IDLE_S + 5.0)
    assert bridge.operator == "hand_over"


def test_only_app_mode_ends_by_itself(robot, rpc, clock):
    # Found in MOTION as it starts: nobody was seen putting it there.
    robot.action = "MOTION"
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    bridge.clock = clock

    standing(bridge, robot, clock, HANDBACK_IDLE_S + 5.0)

    assert bridge.operator == "action"


def test_app_mode_ends_on_resume(bridge, robot, rpc, clock):
    bridge.hand_over()
    run(bridge, clock, 0.1)

    bridge.resume()

    assert bridge.operator is None


def test_resume_takes_back(bridge, robot, rpc, clock):
    run(bridge, clock, 0.1)
    robot.action = "DAMPING"
    run(bridge, clock, 0.1)
    assert bridge.operator == "action"

    bridge.resume()

    assert bridge.operator is None
    run(bridge, clock, 0.1)
    assert bridge.operator is None, "in DAMPING, Solarian still does not command"
    assert sent_nothing(robot)


# ---- the upper body -----------------------------------------------------------------
def test_published_targets_start_from_the_joints_and_obey_the_rate_limit(bridge, robot, clock):
    robot.arms.positions[0] = -0.4
    bridge.set_targets("left_arm", {0: 1.0})

    run(bridge, clock, 2.0)

    left = np.array([arms[0] for arms in robot.arm_commands])
    assert left[0] == pytest.approx(-0.4, abs=MAX_JOINT_SPEED * PERIOD_S + 1e-9)
    assert np.max(np.abs(np.diff(left))) <= MAX_JOINT_SPEED * PERIOD_S + 1e-9
    assert left[-1] == pytest.approx(1.0, abs=0.01)


def test_a_stalled_cycle_does_not_license_a_jump(bridge, robot, clock):
    bridge.set_targets("left_arm", {0: 1.0})
    run(bridge, clock, 0.05)
    before = robot.arm_commands[-1][0]
    clock.t += 1.0
    bridge.step(clock.t)
    assert robot.arm_commands[-1][0] - before <= MAX_JOINT_SPEED * 2 * PERIOD_S + 1e-9


def test_an_untargeted_arm_is_sent_where_it_stands_and_the_neck_only_when_held(bridge, robot, clock):
    robot.arms.positions[:7] = 0.25
    robot.neck.positions[:] = [0.1, 0.1]
    bridge.release("head")
    bridge.set_targets("right_arm", {3: 0.5})

    run(bridge, clock, 0.5)

    assert np.allclose(robot.arm_commands[-1][:7], 0.25)
    assert robot.neck_commands == []


def test_a_head_target_alone_sends_the_neck_and_no_arms(bridge, robot, clock):
    bridge.set_targets("head", {1: -0.2})
    run(bridge, clock, 0.5)
    assert robot.arm_commands == []
    assert robot.neck_commands[-1] == pytest.approx([0.0, -0.2], abs=0.01)


def test_a_released_group_is_left_to_the_robot(bridge, robot, clock):
    bridge.set_targets("right_arm", {3: 0.5})
    run(bridge, clock, 0.5)
    bridge.release("right_arm")
    published = len(robot.arm_commands)
    run(bridge, clock, 0.3)
    assert len(robot.arm_commands) == published


def test_positions_fail_on_a_missing_state_or_a_lost_link(bridge, robot, clock):
    assert bridge.positions("right_arm").shape == (7,)
    assert bridge.velocities("head").shape == (2,)
    robot.state_at = clock.t - STATE_LOST_S - 0.1
    for read in (bridge.positions, bridge.velocities, bridge.measured_at):
        with pytest.raises(ConnectionError, match="lost"):
            read("head")
    with pytest.raises(ConnectionError, match="lost"):
        bridge.set_targets("left_arm", {0: 0.1})
    robot.arm_state = lambda: None
    with pytest.raises(ConnectionError, match="no joint state"):
        bridge.positions("left_arm")


# ---- a gap in the joint states -------------------------------------------------------
def test_a_short_gap_serves_the_last_state_and_commands_nothing(bridge, robot, clock, caplog):
    bridge.set_targets("left_arm", {0: 1.0})
    bridge.set_targets("head", {0: 0.3})
    run(bridge, clock, 0.2)
    assert robot.arm_commands and robot.neck_commands
    last_arms, last_neck = len(robot.arm_commands), len(robot.neck_commands)
    robot.state_at = clock.t - STATE_MAX_AGE_S - 0.01
    held = robot.arm_state().positions[:7].copy()

    with caplog.at_level(logging.WARNING):
        run(bridge, clock, 1.0)
        assert np.array_equal(bridge.positions("left_arm"), held)
        assert bridge.velocities("head").shape == (2,)
        assert bridge.measured_at("left_arm") == robot.state_at
        bridge.set_targets("left_arm", {0: -1.0})
        run(bridge, clock, 0.5)

    assert len(robot.arm_commands) == last_arms and len(robot.neck_commands) == last_neck
    assert len([r for r in caplog.records if "left_arm joint state" in r.getMessage()]) == 1, "throttled"


def test_after_a_gap_commands_resume_from_where_the_joints_stand(bridge, robot, clock):
    bridge.set_targets("left_arm", {0: 1.0})
    run(bridge, clock, 0.2)
    robot.state_at = clock.t - 1.0
    robot.arms.positions[0] = -0.5  # where the arm went while the states were missing
    run(bridge, clock, 0.5)
    sent = len(robot.arm_commands)

    robot.state_at = None
    run(bridge, clock, 2.0)

    after = np.array([arms[0] for arms in robot.arm_commands[sent:]])
    assert after[0] == pytest.approx(-0.5, abs=MAX_JOINT_SPEED * PERIOD_S + 1e-9)
    assert np.max(np.abs(np.diff(after))) <= MAX_JOINT_SPEED * PERIOD_S + 1e-9
    assert after[-1] == pytest.approx(1.0, abs=0.01)


def test_a_first_target_is_never_built_on_a_stale_state(bridge, robot, clock):
    robot.arms.positions[:7] = 0.3
    robot.state_at = clock.t - 1.0
    bridge.set_targets("left_arm", {0: 1.0})
    robot.arms.positions[:7] = -0.2
    robot.state_at = None
    run(bridge, clock, 0.5)
    assert robot.arm_commands == [], "the target asked during the gap was dropped"

    bridge.set_targets("left_arm", {0: 1.0})
    run(bridge, clock, 0.5)
    assert np.allclose(robot.arm_commands[-1][1:7], -0.2)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_targets_are_refused(bridge, value):
    with pytest.raises(ValueError, match="finite"):
        bridge.set_targets("right_arm", {3: value})
    assert bridge._targets["right_arm"] is None


# ---- walking --------------------------------------------------------------------------
def test_the_twist_is_normalized_and_clamped(bridge, robot, clock):
    bridge.set_twist(0.1, -10.0, 0.2)
    run(bridge, clock, PERIOD_S)

    forward, lateral, angular = robot.velocities[-1]
    assert forward == pytest.approx(0.1 / VELOCITY_FULL_SCALE[0])
    assert lateral == -MAX_NORMALIZED
    assert angular == pytest.approx(0.2 / VELOCITY_FULL_SCALE[2])
    assert all(abs(v) <= MAX_NORMALIZED for sent in robot.velocities for v in sent)


@pytest.mark.parametrize("twist", [(math.nan, 0.0, 0.0), (0.0, math.inf, 0.0), (0.0, 0.0, -math.inf)])
def test_non_finite_twists_are_refused(bridge, robot, clock, twist):
    with pytest.raises(ValueError, match="finite"):
        bridge.set_twist(*twist)
    run(bridge, clock, 0.1)
    assert robot.velocities == []
    assert np.all(np.isfinite(bridge.odometry))


def test_the_twist_times_out_and_zeros_stream_for_a_while(bridge, robot, clock):
    bridge.set_twist(0.2, 0.0, 0.3)
    run(bridge, clock, 0.1)
    assert robot.velocities[-1] != (0.0, 0.0, 0.0)

    run(bridge, clock, 0.5)
    assert robot.velocities[-1] == (0.0, 0.0, 0.0)
    run(bridge, clock, STOP_STREAM_S)
    tail = len(robot.velocities)
    run(bridge, clock, 0.5)
    assert len(robot.velocities) == tail, "streaming ends after the stop"


def test_odometry_integrates_the_twist_sent_after_the_clamp(bridge, clock):
    for _ in range(100):
        bridge.set_twist(0.2, 0.0, 10.0)
        run(bridge, clock, PERIOD_S)

    x, y, yaw = bridge.odometry
    angular = MAX_NORMALIZED * VELOCITY_FULL_SCALE[2]
    assert yaw == pytest.approx(angular * 1.0, abs=0.02)
    assert math.hypot(x, y) == pytest.approx(2 * 0.2 / angular * math.sin(angular / 2), abs=0.01)


def test_the_robots_odometry_is_used_while_fresh(bridge, robot, clock):
    robot.pose = (np.array([1.0, 2.0, 0.5]), clock.t)
    bridge.set_twist(0.2, 0.0, 0.0)
    run(bridge, clock, 0.1)
    assert bridge.odometry.tolist() == [1.0, 2.0, 0.5]

    run(bridge, clock, 1.0)
    bridge.set_twist(0.2, 0.0, 0.0)
    run(bridge, clock, 0.1)
    assert bridge.odometry[0] > 1.0, "stale: integrated from the last pose"


# ---- the thread and the registry ---------------------------------------------------------
def test_the_bridge_runs_at_100_hz_on_its_thread(robot, rpc):
    robot.clock = time.monotonic
    bridge = A3Bridge(robot, rpc, stop_motion_player=True)
    bridge.step(time.monotonic())
    robot.action = "MOTION"
    bridge.hold("left_arm")
    bridge.open()
    try:
        assert robot.is_open
        bridge.set_targets("left_arm", {0: 0.3})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not (robot.arm_commands and robot.arm_commands[-1][0] > 0.29):
            time.sleep(0.01)
        assert bridge._thread.name == "a3-bridge"
        assert robot.arm_commands[-1][0] == pytest.approx(0.3, abs=0.01)
    finally:
        bridge.close()
    assert rpc.calls == ["stop", "start"]


def test_two_attaches_share_one_bridge_and_the_robot_transports_share_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(REGISTRY, "lock_path", str(tmp_path / "a3.lock"))
    first, second = REGISTRY.attach("fake"), REGISTRY.attach("fake")
    try:
        assert first is second
        assert REGISTRY._lock_fd is None, "the fake takes no lock"
    finally:
        REGISTRY.detach("fake")
        REGISTRY.detach("fake")
    assert REGISTRY._bridges == {}

    opened = []
    monkeypatch.setattr(A3Bridge, "open", lambda self: opened.append(self))
    monkeypatch.setattr(A3Bridge, "close", lambda self: None)
    robot = REGISTRY.attach("ros2")
    observer = REGISTRY.attach("ros2_read_only")
    try:
        assert robot is not observer and opened == [robot, observer]
        assert REGISTRY._lock_fd is not None
        REGISTRY.detach("ros2")
        assert REGISTRY._lock_fd is not None, "held while either is attached"
    finally:
        REGISTRY.detach("ros2_read_only")
    assert REGISTRY._lock_fd is None
    assert REGISTRY.lock_path == str(tmp_path / "a3.lock")


def test_on_the_a3_motion_player_is_never_called_and_a_moved_group_streams(robot, rpc, clock):
    bridge = A3Bridge(robot, rpc)
    bridge.clock = clock
    run(bridge, clock, PERIOD_S)
    robot.action = "MOTION"
    run(bridge, clock, PERIOD_S)
    bridge.hold("head")
    run(bridge, clock, 0.2)
    assert robot.neck_commands == [], "holding alone leaves the head to the robot"

    bridge.set_targets("head", {0: 0.1})
    run(bridge, clock, 0.5)
    streamed = len(robot.neck_commands)
    assert streamed >= 45, "every cycle, so motion_player does not take the head back"
    assert robot.neck_commands[-1][0] == pytest.approx(0.1, abs=1e-3)

    robot.action = "PD_STAND"
    run(bridge, clock, 0.2)
    assert len(robot.neck_commands) == streamed, "nothing once a person takes it"
    bridge.close()
    assert rpc.calls == []


def test_the_arm_not_commanded_is_held_where_it_stood_while_it_sags(robot, rpc, clock):
    bridge = A3Bridge(robot, rpc)
    bridge.clock = clock
    run(bridge, clock, PERIOD_S)
    robot.action = "MOTION"
    run(bridge, clock, PERIOD_S)
    robot.arms.positions[:7] = 0.3
    bridge.hold("right_arm")
    bridge.set_targets("right_arm", {3: 0.5})
    for _ in range(100):
        sagged = robot.arms.positions.copy()  # the fake keeps the command it was sent
        sagged[:7] += 0.003  # gravity, below every target
        robot.arms.positions = sagged
        run(bridge, clock, PERIOD_S)
    left = np.array([command[:7] for command in robot.arm_commands])
    assert np.allclose(left, left[0]) and left[0][0] < 0.31, "held where it stood, not where it sagged to"
    assert robot.arm_commands[-1][10] == pytest.approx(0.5, abs=1e-3)

    bridge.release("right_arm")
    run(bridge, clock, 0.1)
    bridge.hold("right_arm")
    bridge.set_targets("right_arm", {3: 0.2})
    run(bridge, clock, PERIOD_S * 3)
    assert robot.arm_commands[-1][0] == pytest.approx(robot.arms.positions[0], abs=0.01), "a new start takes it anew"
