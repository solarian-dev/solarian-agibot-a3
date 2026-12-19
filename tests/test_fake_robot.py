"""The four A3 modules, built from the seeded configs, drive the fake A3 end to end.

Module classes, bus, bridge and FakeTransport are the real ones; only the
bridge's thread is replaced by :func:`run`, which steps the modules and the
bridge in turn on the real clock, so each test sees every cycle.
"""

import concurrent.futures
import logging
import time
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf
from solarian.core import Robot
from solarian.core.action import ActionType, ActuatorField, ModuleAction
from solarian.core.data import PosData
from solarian.utils.configs import load_yaml
from solarian_agibot.action import AgibotAction
from solarian_agibot.event import AgibotEvent

from solarian_agibot_a3 import ARM_JOINTS, ARM_SDK_NAMES, HEAD_JOINTS, NECK_SDK_NAMES
from solarian_agibot_a3 import bridge as bridge_module
from solarian_agibot_a3.bridge import (
    MAX_JOINT_SPEED,
    MAX_NORMALIZED,
    PLAYER_RETRY_S,
    REGISTRY,
    STATE_MAX_AGE_S,
    STOP_STREAM_S,
    TWIST_TIMEOUT_S,
    VELOCITY_FULL_SCALE,
    A3Bridge,
)
from solarian_agibot_a3.bus import joint_limits
from solarian_agibot_a3.module import A3BaseModule, A3HeadModule, A3LeftArmModule, A3RightArmModule
from solarian_agibot_a3.rpc import FakeRpc, RpcError
from solarian_agibot_a3.transport import FakeTransport, JointState

TEMPLATES = Path(__file__).resolve().parents[1] / "solarian_agibot_a3" / "templates" / "modules"
MODULES = {
    "left_arm": A3LeftArmModule,
    "right_arm": A3RightArmModule,
    "head": A3HeadModule,
    "base": A3BaseModule,
}
#: s per module tick, as the seeded configs' 50 Hz.
TICK_S = 0.02
#: rad/s, the seeded arms' and head's max_joint_speed.
SEEDED_JOINT_SPEED = 0.8


@pytest.fixture(autouse=True)
def stopping_motion_player(monkeypatch):
    """These tests cover the bridge that stops motion_player; the A3's default does not."""
    monkeypatch.setattr(bridge_module, "STOP_MOTION_PLAYER", True)


class A3(Robot):
    left_arm = A3LeftArmModule()
    head = A3HeadModule()


class ArmAction(ModuleAction):
    """Both arms' joints have the same names."""

    shoulder_pitch = ActuatorField(A3.left_arm.shoulder_pitch.pos)
    shoulder_roll = ActuatorField(A3.left_arm.shoulder_roll.pos)
    shoulder_yaw = ActuatorField(A3.left_arm.shoulder_yaw.pos)
    elbow = ActuatorField(A3.left_arm.elbow.pos)
    wrist_roll = ActuatorField(A3.left_arm.wrist_roll.pos)
    wrist_pitch = ActuatorField(A3.left_arm.wrist_pitch.pos)
    wrist_yaw = ActuatorField(A3.left_arm.wrist_yaw.pos)


class PoseAction(ModuleAction):
    """Both arms' Cartesian axes have the same names."""

    x = ActuatorField(A3.left_arm.x.pos)
    y = ActuatorField(A3.left_arm.y.pos)
    z = ActuatorField(A3.left_arm.z.pos)
    rx = ActuatorField(A3.left_arm.rx.pos)
    ry = ActuatorField(A3.left_arm.ry.pos)
    rz = ActuatorField(A3.left_arm.rz.pos)


class HeadAction(ModuleAction):
    yaw = ActuatorField(A3.head.yaw.pos)
    pitch = ActuatorField(A3.head.pitch.pos)


class FailingRpc(FakeRpc):
    """Records each call like FakeRpc, and raises while ``fail``."""

    def __init__(self):
        super().__init__()
        self.fail = True

    def stop_motion_player(self):
        super().stop_motion_player()
        if self.fail:
            raise RpcError("app manager down")
        return {}

    def start_motion_player(self):
        super().start_motion_player()
        if self.fail:
            raise RpcError("app manager down")
        return {}


class FakeA3:
    """The modules on one fake A3, and what reached it."""

    def __init__(self, modules: dict, bridge: A3Bridge):
        self.modules = modules
        self.bridge = bridge
        self.robot: FakeTransport = bridge.transport
        #: ``(time.monotonic(), what)`` for each RPC call and each arm or neck command, in order.
        self.log: list[tuple[float, str]] = []
        self.arm_times: list[float] = []
        send_arms, send_neck = self.robot.send_arms, self.robot.send_neck

        def logged_arms(positions):
            self.log.append((time.monotonic(), "arms"))
            self.arm_times.append(time.monotonic())
            send_arms(positions)

        def logged_neck(positions):
            self.log.append((time.monotonic(), "neck"))
            send_neck(positions)

        self.robot.send_arms, self.robot.send_neck = logged_arms, logged_neck
        self.events: list = []
        base = modules["base"]
        base.emit = lambda event_type, **data: self.events.append((event_type, data))

    @property
    def calls(self) -> list[str]:
        return [name for name, _ in self.bridge.rpc.calls]

    def run(self, seconds: float, during=None, modules=None) -> None:
        """Tick ``modules`` (default all) at 50 Hz and the bridge at 100 Hz for ``seconds`` of real time."""
        ticking = self.modules.values() if modules is None else [self.modules[name] for name in modules]
        for _ in range(round(seconds / TICK_S)):
            if during is not None:
                during()
            for module in ticking:
                module.control_step()
            for _ in range(round(TICK_S / A3Bridge.period_s)):
                calls = len(self.bridge.rpc.calls)
                self.bridge.step(time.monotonic())
                if self.bridge.pending_rpc is not None:
                    concurrent.futures.wait([self.bridge.pending_rpc], timeout=2.0)
                for name, _ in self.bridge.rpc.calls[calls:]:
                    self.log.append((time.monotonic(), name))
                time.sleep(A3Bridge.period_s)

    def disconnect(self, *names: str) -> None:
        for name in names or list(self.modules):
            self.modules.pop(name).disconnect()


def build(transport: str = "fake") -> dict:
    """The four modules from the seeded configs, the deployment's a3_transport set to ``transport``."""
    modules = {}
    for name, cls in MODULES.items():
        merged = OmegaConf.merge({"deployment": {"a3_transport": transport}}, load_yaml(TEMPLATES / f"{name}.yaml"))
        data = OmegaConf.to_container(merged, resolve=True)
        data.pop("deployment")
        data.pop("actuator_port")
        modules[name] = cls(cls.config_class(**data), name)
    return modules


def connect(modules: dict, hand_over: bool = True) -> FakeA3:
    """Connect ``modules``; with ``hand_over``, a person puts the fake A3 from PD_STAND in MOTION."""
    for module in modules.values():
        module.load_calibration()
        module.connect()
    bridge = modules["base"].bridge()
    # run() steps it instead, so every cycle is seen.
    bridge.stop()
    if hand_over:
        bridge.transport.action = "PD_STAND"
        bridge.step(time.monotonic())
        bridge.transport.action = "MOTION"
        bridge.step(time.monotonic())
    a3 = FakeA3(modules, bridge)
    for module in modules.values():
        module.initialize()
    return a3


@pytest.fixture
def a3():
    a3 = connect(build())
    yield a3
    a3.disconnect()
    assert REGISTRY._bridges == {}


def move_j(module, targets: dict[str, float], speed: float = 2.0) -> None:
    """A MOVE_J to normalized ``targets``, which name every joint of the module."""
    schema = HeadAction if module.name == "head" else ArmAction
    action = schema(
        action_type=ActionType.MOVE_J,
        data={joint: {"value": value} for joint, value in targets.items()},
        params={"speed": speed},
    )
    assert module._dispatch_action(action, time.monotonic())


def move_l(module, pose) -> None:
    action = PoseAction(
        action_type=ActionType.MOVE_L,
        data={axis: {"value": float(v)} for axis, v in zip(("x", "y", "z", "rx", "ry", "rz"), pose)},
    )
    assert module._dispatch_action(action, time.monotonic())


def set_velocity(base, vx=0.0, vy=0.0, wz=0.0) -> None:
    action = ModuleAction(action_type=AgibotAction.SET_VELOCITY, params={"vx": vx, "vy": vy, "wz": wz})
    assert base._dispatch_action(action, time.monotonic())


def radians(module, targets: dict[str, float]) -> np.ndarray:
    """``targets``, normalized, as the radians the module's joints are commanded to, by actuator id."""
    limits = joint_limits()
    out = {}
    for joint, value in targets.items():
        low, high = limits[module.actuators[joint].cfg.id]
        out[module.actuators[joint].cfg.id] = low + (value + 100.0) / 200.0 * (high - low)
    return out


#: A left-arm pose 0.2-0.6 rad from the zero the fake starts at, inside every limit.
LEFT_POSE = {"shoulder_pitch": -10.0, "shoulder_roll": 10.0, "shoulder_yaw": 8.0, "elbow": 20.0,
             "wrist_roll": -8.0, "wrist_pitch": 15.0, "wrist_yaw": -15.0}
HEAD_POSE = {"yaw": 25.0, "pitch": 40.0}


# ---- the joint commands ----------------------------------------------------------
def test_the_modules_ids_are_the_sdk_names_in_order():
    modules = build()
    for side in ("left", "right"):
        module = modules[f"{side}_arm"]
        for joint in ARM_JOINTS:
            assert ARM_SDK_NAMES[module.actuators[joint].cfg.id] == f"{side}_{joint}_joint"
    for joint in HEAD_JOINTS:
        assert NECK_SDK_NAMES[modules["head"].actuators[joint].cfg.id - 14] == f"head_{joint}_joint"
    assert all(module.actuators[a].cfg.port == f"fake:{name}" for name, module in modules.items()
               for a in module.actuators)


def test_connecting_and_holding_commands_nothing_and_leaves_motion_player(a3):
    a3.run(0.5)
    assert a3.calls == []
    assert a3.robot.arm_commands == [] and a3.robot.neck_commands == []
    assert all(v == (0.0, 0.0, 0.0) for v in a3.robot.velocities)


def test_a_move_j_on_an_arm_and_the_head_reaches_the_robot_in_radians(a3):
    left, head = a3.modules["left_arm"], a3.modules["head"]
    move_j(left, LEFT_POSE)
    move_j(head, HEAD_POSE)
    a3.run(2.5)

    arms, neck = a3.robot.arm_commands[-1], a3.robot.neck_commands[-1]
    for actuator_id, rad in radians(left, LEFT_POSE).items():
        assert arms[actuator_id] == pytest.approx(rad, abs=0.01), ARM_SDK_NAMES[actuator_id]
    assert np.allclose(arms[7:], 0.0), "the right arm is sent where it stands"
    for actuator_id, rad in radians(head, HEAD_POSE).items():
        assert neck[actuator_id - 14] == pytest.approx(rad, abs=0.01), NECK_SDK_NAMES[actuator_id - 14]
    read = left.read_sensors(PosData, list(LEFT_POSE))
    assert {joint: read[joint]["value"] for joint in LEFT_POSE} == pytest.approx(LEFT_POSE, abs=0.5)


def test_published_joints_move_no_faster_than_the_modules_joint_speed(a3):
    left = a3.modules["left_arm"]
    move_j(left, {**dict.fromkeys(ARM_JOINTS, 0.0), "elbow": 60.0}, speed=5.0)
    a3.run(2.0)

    elbow = np.array([arms[3] for arms in a3.robot.arm_commands])
    at = np.array(a3.arm_times)
    assert elbow[0] == pytest.approx(0.0, abs=MAX_JOINT_SPEED * 2 * A3Bridge.period_s)
    assert elbow[-1] == pytest.approx(radians(left, {"elbow": 60.0})[3], abs=0.01)
    # The MOVE_J's speed of 5 rad/s is capped at the seeded 0.8; over 0.1 s
    # windows, so timing jitter does not count.
    window = at >= at[0] + 0.1
    later = np.searchsorted(at, at[window] - 0.1)
    speeds = np.abs(elbow[window] - elbow[later]) / (at[window] - at[later])
    assert speeds.max() <= SEEDED_JOINT_SPEED * 1.15
    assert np.max(np.abs(np.diff(elbow))) <= MAX_JOINT_SPEED * 2 * A3Bridge.period_s + 1e-9


def test_a_streamed_target_is_followed_no_faster_than_the_modules_joint_speed(a3):
    left = a3.modules["left_arm"]
    target = {**dict.fromkeys(ARM_JOINTS, 0.0), "elbow": 60.0}

    def servo():
        action = ArmAction(action_type=ActionType.SERVO_J, data={j: {"value": v} for j, v in target.items()})
        assert left._dispatch_action(action, time.monotonic())

    a3.run(2.5, during=servo)

    elbow = np.array([arms[3] for arms in a3.robot.arm_commands])
    at = np.array(a3.arm_times)
    assert elbow[-1] == pytest.approx(radians(left, {"elbow": 60.0})[3], abs=0.01)
    window = at >= at[0] + 0.1
    later = np.searchsorted(at, at[window] - 0.1)
    speeds = np.abs(elbow[window] - elbow[later]) / (at[window] - at[later])
    assert speeds.max() <= SEEDED_JOINT_SPEED * 1.15


@pytest.mark.parametrize("action", ["PD_STAND", "PASSIVE", None])
def test_nothing_is_commanded_outside_motion(a3, action):
    a3.robot.action = action
    move_j(a3.modules["left_arm"], LEFT_POSE)
    move_j(a3.modules["head"], HEAD_POSE)
    a3.run(0.6, during=lambda: set_velocity(a3.modules["base"], vx=0.2))

    assert a3.robot.arm_commands == [] and a3.robot.neck_commands == [] and a3.robot.velocities == []
    assert a3.calls == []


def test_read_only_commands_nothing_and_calls_nothing(monkeypatch):
    rpc = FakeRpc()
    monkeypatch.setattr(REGISTRY, "make_bridge", lambda name: A3Bridge(FakeTransport(read_only=True), rpc))
    a3 = connect(build())
    try:
        move_j(a3.modules["left_arm"], LEFT_POSE)
        move_j(a3.modules["head"], HEAD_POSE)
        a3.run(0.6, during=lambda: set_velocity(a3.modules["base"], vx=0.2))
        a3.robot.action = "PD_STAND"
        a3.run(0.1)
        a3.robot.action = "MOTION"
        a3.run(0.1)
        assert a3.robot.arm_commands == [] and a3.robot.neck_commands == [] and a3.robot.velocities == []
        a3.disconnect()
    finally:
        for module in a3.modules.values():
            module.disconnect()
    assert rpc.calls == []
    assert REGISTRY._bridges == {}


# ---- the Cartesian hold -------------------------------------------------------------
#: rad, each arm joint in the middle of its range: there mink's posture task,
#: which pulls toward the model's zeros, moves the joints most when it solves
#: a hold from them (about 0.28 rad).
MID_RANGE = np.array([sum(joint_limits()[i]) / 2 for i in range(14)])


def on_fake(monkeypatch, read_only: bool = False) -> FakeA3:
    """The four modules on a fake A3 whose arms stand mid-range."""
    robot = FakeTransport(read_only=read_only)
    robot.arms = JointState(MID_RANGE.copy(), np.zeros(14))
    monkeypatch.setattr(REGISTRY, "make_bridge", lambda name: A3Bridge(robot, FakeRpc()))
    return connect(build())


def counted(a3, *arms: str) -> dict[str, int]:
    """IK solve passes and IK bus writes on ``arms``, counted as the modules run."""
    counts = {"solves": 0, "writes": 0}
    for name in arms:
        bus = a3.modules[name]._ik_bus()
        solve, write = bus.backend.solve, bus.write

        def counted_solve(*args, solve=solve):
            counts["solves"] += 1
            return solve(*args)

        def counted_write(*args, write=write, **kwargs):
            counts["writes"] += 1
            return write(*args, **kwargs)

        bus.backend.solve, bus.write = counted_solve, counted_write
    return counts


def test_a_read_only_hold_solves_no_ik(monkeypatch):
    a3 = on_fake(monkeypatch, read_only=True)
    try:
        counts = counted(a3, "left_arm", "right_arm")
        a3.run(1.0)
        assert counts == {"solves": 0, "writes": 0}
    finally:
        a3.disconnect()


def test_holding_with_no_cartesian_command_moves_nothing_and_leaves_motion_player(monkeypatch):
    a3 = on_fake(monkeypatch)
    try:
        counts = counted(a3, "left_arm", "right_arm")
        a3.run(1.5)
        assert counts == {"solves": 0, "writes": 0}
        assert a3.robot.arm_commands == [] and a3.calls == []
        assert a3.robot.arms.positions == pytest.approx(MID_RANGE)
    finally:
        a3.disconnect()


@pytest.mark.parametrize(("up", "error"), [(0.10, 0.5e-3), (0.30, 2e-3)])
def test_a_cartesian_move_reaches_its_pose_and_then_holds_it_with_no_solve(monkeypatch, up, error):
    a3 = on_fake(monkeypatch)
    try:
        left = a3.modules["left_arm"]
        a3.run(0.1)
        target = left.read_pose() + np.array([0.0, 0.0, up, 0.0, 0.0, 0.0])
        move_l(left, target)
        a3.run(4.0)
        counts = counted(a3, "left_arm")
        a3.run(1.0)

        assert a3.calls == ["stop_motion_player"]
        # As before the hold stopped re-solving: 0.31 mm and 1.75 mm.
        assert np.max(np.abs(left.read_pose()[:3] - target[:3])) < error
        assert counts == {"solves": 0, "writes": 0}
    finally:
        a3.disconnect()


def test_a_hold_safe_writes_the_held_pose_again(monkeypatch):
    a3 = on_fake(monkeypatch)
    try:
        left = a3.modules["left_arm"]
        a3.run(0.1)
        move_l(left, left.read_pose() + np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0]))
        a3.run(2.0)
        counts = counted(a3, "left_arm")
        a3.run(0.2, modules=["left_arm"])
        assert counts["writes"] == 0

        assert left._dispatch_action(ModuleAction(action_type=ActionType.HOLD_SAFE), time.monotonic())
        a3.run(0.2, modules=["left_arm"])
        assert counts["writes"] == 1
    finally:
        a3.disconnect()


def test_a_cartesian_move_asked_during_a_takeover_is_not_driven_after_it(monkeypatch):
    a3 = on_fake(monkeypatch)
    try:
        left = a3.modules["left_arm"]
        a3.robot.action = "PD_STAND"
        a3.run(0.1)
        # Planning the move solves IK on the dispatch; nothing after it does.
        move_l(left, left.read_pose() + np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0]))
        counts = counted(a3, "left_arm")
        a3.run(1.0)
        assert counts == {"solves": 0, "writes": 0}

        a3.robot.action = "MOTION"
        a3.run(1.0)
        assert a3.bridge.operator is None
        assert a3.robot.arm_commands == [] and a3.calls == []
        assert a3.robot.arms.positions == pytest.approx(MID_RANGE)
    finally:
        a3.disconnect()



def test_a_cartesian_move_after_a_hold_is_timed_by_the_ticks_not_the_hold(monkeypatch):
    a3 = on_fake(monkeypatch)
    try:
        left = a3.modules["left_arm"]
        a3.run(0.1)
        move_l(left, left.read_pose() + np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0]))
        a3.run(2.0)
        # The hold writes nothing for a second.
        a3.run(1.0)
        move_l(left, left.read_pose() + np.array([0.0, 0.0, -0.05, 0.0, 0.0, 0.0]))
        a3.run(TICK_S, modules=["left_arm"])
        # Fed the second-long gap, the average would be at least 0.2 s and the
        # IK step clamped at 1/30 s per tick for many ticks, faster than
        # max_joint_speed at the seeded rate. The bound leaves room for slow
        # ticks on a loaded machine, which the real-time loop measures too.
        assert left._ik_bus()._dt_ema < 0.1
    finally:
        a3.disconnect()


def test_a_joint_move_asked_during_a_takeover_is_not_driven_after_it(monkeypatch, caplog):
    a3 = on_fake(monkeypatch)
    try:
        left = a3.modules["left_arm"]
        a3.robot.action = "PD_STAND"
        a3.run(0.1)
        move_j(left, dict.fromkeys(ARM_JOINTS, 60.0), speed=0.2)
        a3.run(0.3)
        assert "a person puts it in MOTION before Solarian moves it" in caplog.text

        a3.robot.action = "MOTION"
        a3.run(1.0)
        assert a3.bridge.operator is None
        assert a3.robot.arm_commands == [] and a3.calls == []
        assert a3.robot.arms.positions == pytest.approx(MID_RANGE)
    finally:
        a3.disconnect()


def test_a_head_move_asked_while_yielded_at_start_is_not_driven_after_resume(caplog):
    a3 = connect(build(), hand_over=False)
    try:
        head, base = a3.modules["head"], a3.modules["base"]
        a3.run(0.1)
        assert a3.bridge.operator == "action"
        move_j(head, HEAD_POSE, speed=0.2)
        a3.run(0.2)
        assert "takes it out of MOTION and back, or sends AgibotAction.RESUME_CONTROL" in caplog.text
        assert "before Solarian moves it" in caplog.text
        assert "a person puts it in MOTION before" not in caplog.text, "it is in MOTION already"

        assert base._dispatch_action(ModuleAction(action_type=AgibotAction.RESUME_CONTROL), time.monotonic())
        a3.run(1.0)
        assert a3.robot.neck_commands == [] and a3.calls == []
    finally:
        a3.disconnect()


def test_a_walk_cut_by_a_takeover_does_not_resume_on_a_quick_hand_back(monkeypatch):
    a3 = on_fake(monkeypatch)
    try:
        base = a3.modules["base"]
        a3.run(1.0, during=lambda: set_velocity(base, vx=0.2))
        assert a3.robot.velocities[-1][0] > 0.0
        walked = len(a3.robot.velocities)
        a3.robot.action = "PD_STAND"
        a3.run(0.1)
        a3.robot.action = "MOTION"
        a3.run(0.6)
        assert all(v[0] == 0.0 for v in a3.robot.velocities[walked:])
        # A SET_VELOCITY after the hand-back walks.
        a3.run(1.0, during=lambda: set_velocity(base, vx=0.2))
        assert a3.robot.velocities[-1][0] > 0.0
    finally:
        a3.disconnect()


# ---- motion_player ---------------------------------------------------------------
def test_motion_player_is_stopped_before_the_first_command_and_started_on_release(a3):
    move_j(a3.modules["head"], HEAD_POSE)
    a3.run(0.5)
    kinds = [what for _, what in a3.log]
    assert kinds[0] == "stop_motion_player" and "neck" in kinds
    assert a3.calls == ["stop_motion_player"]

    a3.disconnect("left_arm", "head")
    a3.run(0.3)
    assert a3.calls == ["stop_motion_player"], "the right arm is still held"
    a3.disconnect("right_arm")
    a3.run(0.3)
    assert a3.calls == ["stop_motion_player", "start_motion_player"]
    sent = len(a3.robot.arm_commands), len(a3.robot.neck_commands)
    a3.run(0.2)
    assert (len(a3.robot.arm_commands), len(a3.robot.neck_commands)) == sent


def test_close_restarts_motion_player(a3):
    move_j(a3.modules["left_arm"], LEFT_POSE)
    a3.run(0.3)
    rpc = a3.bridge.rpc
    a3.disconnect()
    assert [name for name, _ in rpc.calls] == ["stop_motion_player", "start_motion_player"]


def test_the_exit_hook_restarts_motion_player(monkeypatch):
    hooks = []
    monkeypatch.setattr(bridge_module.atexit, "register", hooks.append)
    a3 = connect(build())
    try:
        move_j(a3.modules["left_arm"], LEFT_POSE)
        a3.run(0.3)
        [hook] = hooks
        hook()
        assert a3.calls == ["stop_motion_player", "start_motion_player"]
    finally:
        a3.disconnect()
    assert a3.calls == ["stop_motion_player", "start_motion_player"], "close does not restart it twice"


def test_a_takeover_restarts_motion_player_and_stops_every_command(a3):
    move_j(a3.modules["left_arm"], LEFT_POSE)
    a3.run(0.3, during=lambda: set_velocity(a3.modules["base"], vx=0.2))
    assert a3.robot.velocities and a3.calls == ["stop_motion_player"]

    a3.robot.action = "PD_STAND"
    a3.run(0.1)
    sent = len(a3.robot.arm_commands), len(a3.robot.velocities)
    move_j(a3.modules["head"], HEAD_POSE)
    a3.run(0.5, during=lambda: set_velocity(a3.modules["base"], vx=0.2))

    assert a3.calls == ["stop_motion_player", "start_motion_player"]
    assert (len(a3.robot.arm_commands), len(a3.robot.velocities)) == sent
    assert a3.robot.neck_commands == []
    assert a3.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "action"})]


def test_a_failing_stop_commands_nothing_and_is_retried(a3, caplog):
    a3.bridge.rpc = rpc = FailingRpc()
    move_j(a3.modules["left_arm"], LEFT_POSE)
    with caplog.at_level(logging.WARNING):
        a3.run(1.0)
    assert a3.robot.arm_commands == []
    assert a3.calls == ["stop_motion_player"]
    assert "motion_player did not answer" in caplog.text

    rpc.fail = False
    a3.run(PLAYER_RETRY_S)
    assert a3.calls == ["stop_motion_player", "stop_motion_player"]
    assert a3.robot.arm_commands, "commands start once a stop succeeded"


def test_a_failing_restart_on_close_is_logged_and_close_completes(a3, caplog):
    move_j(a3.modules["left_arm"], LEFT_POSE)
    a3.run(0.3)
    a3.bridge.rpc = rpc = FailingRpc()
    with caplog.at_level(logging.ERROR):
        a3.disconnect()
    assert [name for name, _ in rpc.calls] == ["start_motion_player"]
    assert "restart it from Agibot's app" in caplog.text
    assert not a3.robot.is_open


def test_a_stop_that_failed_is_still_undone_on_release(a3):
    # A failed stop may still have taken effect on the robot.
    a3.bridge.rpc = FailingRpc()
    move_j(a3.modules["left_arm"], LEFT_POSE)
    a3.run(0.2)
    a3.bridge.rpc.fail = False
    a3.disconnect("left_arm", "right_arm", "head")
    a3.run(PLAYER_RETRY_S + 0.2)
    assert a3.calls == ["stop_motion_player", "start_motion_player"]
    assert a3.robot.arm_commands == []


# ---- walking ---------------------------------------------------------------------
def test_set_velocity_walks_within_the_limits_and_stops_when_the_stream_stops(a3):
    base = a3.modules["base"]
    a3.run(1.0, during=lambda: set_velocity(base, vx=5.0, vy=-5.0, wz=5.0))
    assert a3.calls == [], "walking leaves motion_player"
    sent = np.array(a3.robot.velocities)
    assert np.all(np.abs(sent) <= MAX_NORMALIZED + 1e-9)
    # The seeded base's limits, ramped up to by its accelerations.
    limits = np.array([base.cfg.max_forward_speed, -base.cfg.max_lateral_speed, base.cfg.max_angular_speed])
    assert sent[-1] == pytest.approx(tuple(limits / VELOCITY_FULL_SCALE), abs=1e-6)
    # A module tick's dt is capped at two periods.
    assert np.all(np.abs(np.diff(sent[:, 0])) * VELOCITY_FULL_SCALE[0] <= base.cfg.max_linear_accel * 2 * TICK_S + 1e-6)

    walking = len(a3.robot.velocities)
    a3.run(base.cfg.command_timeout_s + 0.6)
    assert a3.robot.velocities[-1] == (0.0, 0.0, 0.0), "the module's watchdog ramps it to a stop"
    a3.run(STOP_STREAM_S + 0.2)
    stopped = len(a3.robot.velocities)
    a3.run(0.3)
    assert len(a3.robot.velocities) == stopped > walking, "zeros stream for a while, then nothing"


def test_the_bridge_clamps_a_base_configured_past_it():
    modules = build()
    base = modules["base"]
    base.cfg.max_forward_speed = 2.0
    base.cfg.max_linear_accel = 100.0
    a3 = connect(modules)
    try:
        a3.run(0.5, during=lambda: set_velocity(base, vx=2.0))
        assert a3.robot.velocities[-1][0] == pytest.approx(MAX_NORMALIZED)
        assert a3.bridge.odometry[0] > 0.0
        x = base.read_sensors(PosData, ["x"])["x"]["value"]
        assert x == pytest.approx(a3.bridge.odometry[0])
    finally:
        a3.disconnect()


def test_a_module_that_stops_ticking_is_stopped_by_the_bridge(a3):
    base = a3.modules["base"]
    a3.run(0.6, during=lambda: set_velocity(base, vx=0.2))
    assert a3.robot.velocities[-1][0] > 0.0

    # The base module hangs: only the arms tick, and nobody writes a twist.
    start = len(a3.robot.velocities)
    a3.run(TWIST_TIMEOUT_S + 0.1, modules=["left_arm"])
    after = a3.robot.velocities[start:]
    assert after[-1] == (0.0, 0.0, 0.0)
    a3.run(STOP_STREAM_S + 0.2, modules=["left_arm"])
    stopped = len(a3.robot.velocities)
    a3.run(0.2, modules=["left_arm"])
    assert len(a3.robot.velocities) == stopped


# ---- a gap in the joint states ---------------------------------------------------
def test_a_state_gap_neither_crashes_nor_commands_and_recovery_starts_from_the_measured_pose(a3, caplog):
    left = a3.modules["left_arm"]
    move_j(left, LEFT_POSE)
    a3.run(0.3)
    assert a3.robot.arm_commands
    sent = len(a3.robot.arm_commands)

    a3.robot.state_at = time.monotonic() - STATE_MAX_AGE_S - 0.1
    with caplog.at_level(logging.WARNING):
        a3.run(1.0)
        read = left.read_sensors(PosData, ["elbow"])
    assert len(a3.robot.arm_commands) == sent, "nothing is commanded on a stale state"
    assert read["elbow"]["value"] == pytest.approx(left._rad_to_norm("elbow", a3.robot.arms.positions[3]), abs=1e-6)
    assert "serving the last one" in caplog.text

    # Where the arm went meanwhile; the states come back.
    a3.robot.arms.positions[3] = 0.6
    a3.robot.state_at = None
    a3.run(2.0)
    elbow = np.array([arms[3] for arms in a3.robot.arm_commands[sent:]])
    assert elbow[0] == pytest.approx(0.6, abs=MAX_JOINT_SPEED * 2 * A3Bridge.period_s + 1e-9)
    assert np.max(np.abs(np.diff(elbow))) <= MAX_JOINT_SPEED * 2 * A3Bridge.period_s + 1e-9
    assert elbow[-1] == pytest.approx(radians(left, {"elbow": LEFT_POSE["elbow"]})[3], abs=0.01)


# ---- takeover and resume ---------------------------------------------------------
def test_back_in_motion_the_robot_is_commanded_again_from_where_it_stands(a3):
    left = a3.modules["left_arm"]
    move_j(left, LEFT_POSE)
    a3.run(2.5)
    a3.robot.action = "PD_STAND"
    a3.run(0.2, during=lambda: set_velocity(a3.modules["base"], vx=0.2))
    # Where the robot's own controller put the arm meanwhile.
    a3.robot.arms.positions[:7] = 0.1
    sent = len(a3.robot.arm_commands)

    a3.robot.action = "MOTION"
    a3.run(1.0)
    assert a3.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "action"}), (AgibotEvent.CONTROL_RESUMED, {})]
    # The arm module still writes its old MOVE_J target: it is not driven back
    # there, and motion_player keeps running, until a skill moves the arm again.
    assert a3.calls == ["stop_motion_player", "start_motion_player"]
    assert len(a3.robot.arm_commands) == sent

    # A new move, from where the arm stands.
    move_j(left, dict.fromkeys(ARM_JOINTS, 0.0))
    a3.run(2.5)
    assert a3.calls == ["stop_motion_player", "start_motion_player", "stop_motion_player"]
    first = a3.robot.arm_commands[sent]
    assert np.allclose(first[:7], 0.1, atol=MAX_JOINT_SPEED * 2 * A3Bridge.period_s + 1e-9)
    elbow = np.array([arms[3] for arms in a3.robot.arm_commands[sent:]])
    assert np.max(np.abs(np.diff(elbow))) <= MAX_JOINT_SPEED * 2 * A3Bridge.period_s + 1e-9
    assert a3.robot.arm_commands[-1][:7] == pytest.approx(list(radians(left, dict.fromkeys(ARM_JOINTS, 0.0)).values()), abs=0.01)


def test_a_robot_process_started_in_motion_waits_for_resume_control():
    a3 = connect(build(), hand_over=False)
    try:
        base, left = a3.modules["base"], a3.modules["left_arm"]
        a3.run(0.1)
        assert a3.bridge.operator == "action"
        move_j(left, LEFT_POSE)
        a3.run(0.5, during=lambda: set_velocity(base, vx=0.2))
        assert a3.robot.arm_commands == [] and a3.robot.velocities == [] and a3.calls == []
        assert a3.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "action"})]

        assert base._dispatch_action(ModuleAction(action_type=AgibotAction.RESUME_CONTROL), time.monotonic())
        a3.run(0.1)
        assert a3.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "action"}), (AgibotEvent.CONTROL_RESUMED, {})]
        move_j(left, dict.fromkeys(ARM_JOINTS, 0.0))
        a3.run(2.5, during=lambda: set_velocity(base, vx=0.2))
        assert a3.calls == ["stop_motion_player"]
        assert a3.robot.arm_commands[-1][:7] == pytest.approx(
            list(radians(left, dict.fromkeys(ARM_JOINTS, 0.0)).values()), abs=0.01
        )
        assert a3.robot.velocities[-1][0] > 0.0
    finally:
        a3.disconnect()
    assert REGISTRY._bridges == {}


def test_resume_control_hands_back_only_once_the_robot_is_in_motion(a3):
    base = a3.modules["base"]
    a3.run(0.1)
    a3.robot.action = "DAMPING"
    a3.run(0.1)
    assert a3.bridge.operator == "action"

    assert base._dispatch_action(ModuleAction(action_type=AgibotAction.RESUME_CONTROL), time.monotonic())
    a3.run(0.5, during=lambda: set_velocity(base, vx=0.2))
    assert a3.bridge.operator is None
    assert a3.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "action"}), (AgibotEvent.CONTROL_RESUMED, {})]
    assert all(v == (0.0, 0.0, 0.0) for v in a3.robot.velocities), "in DAMPING nothing walks"

    a3.robot.action = "MOTION"
    a3.run(0.3, during=lambda: set_velocity(base, vx=0.2))
    assert a3.robot.velocities[-1][0] > 0.0
