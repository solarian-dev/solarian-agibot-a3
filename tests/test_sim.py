"""The A3 modules drive the composed robot in MuJoCo the way their commands say."""

import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from solarian.core import Robot
from solarian.core.action import ActionType, ActuatorField, ModuleAction
from solarian.core.data import PosData
from solarian.sim import ModuleAttachment, SceneConfig
from solarian.sim.mujoco_world import MujocoWorldServer
from solarian.sim.runtime import _joint_spec
from solarian.utils.configs import load_yaml, resolve_with_deployment

from solarian_agibot.action import AgibotAction
from solarian_agibot_a3 import A3_BODY_MJCF, A3_HEAD_MJCF, A3_LEFT_ARM_MJCF, A3_RIGHT_ARM_MJCF
from solarian_agibot_a3 import ARM_JOINTS, HEAD_JOINTS
from solarian_agibot_a3.module import A3BaseModule, A3HeadModule, A3LeftArmModule, A3RightArmModule

TEMPLATES = Path(__file__).resolve().parents[1] / "solarian_agibot_a3" / "templates" / "modules"
#: Each module's class, model and attach prefix.
MODULES = {
    "base": (A3BaseModule, A3_BODY_MJCF, "body/"),
    "left_arm": (A3LeftArmModule, A3_LEFT_ARM_MJCF, "left/"),
    "right_arm": (A3RightArmModule, A3_RIGHT_ARM_MJCF, "right/"),
    "head": (A3HeadModule, A3_HEAD_MJCF, "head/"),
}


class A3(Robot):
    right_arm = A3RightArmModule()
    head = A3HeadModule()


class ArmAction(ModuleAction):
    """Both arms' joints have the same names."""

    shoulder_pitch = ActuatorField(A3.right_arm.shoulder_pitch.pos)
    shoulder_roll = ActuatorField(A3.right_arm.shoulder_roll.pos)
    shoulder_yaw = ActuatorField(A3.right_arm.shoulder_yaw.pos)
    elbow = ActuatorField(A3.right_arm.elbow.pos)
    wrist_roll = ActuatorField(A3.right_arm.wrist_roll.pos)
    wrist_pitch = ActuatorField(A3.right_arm.wrist_pitch.pos)
    wrist_yaw = ActuatorField(A3.right_arm.wrist_yaw.pos)

    x = ActuatorField(A3.right_arm.x.pos)
    y = ActuatorField(A3.right_arm.y.pos)
    z = ActuatorField(A3.right_arm.z.pos)
    rx = ActuatorField(A3.right_arm.rx.pos)
    ry = ActuatorField(A3.right_arm.ry.pos)
    rz = ActuatorField(A3.right_arm.rz.pos)


class HeadAction(ModuleAction):
    yaw = ActuatorField(A3.head.yaw.pos)
    pitch = ActuatorField(A3.head.pitch.pos)


class WorldBus:
    """One port's bus, answered by the world in this process, as sim_connect's BusClient is."""

    is_connected = True

    def __init__(self, world, module):
        self.world = world
        self.module = module
        self.capture_timestamps = {}
        self.sample_times = {}

    def connect(self):
        pass

    def disconnect(self):
        pass

    def is_calibrated(self):
        return True

    def read_calibration(self):
        return {}

    def write(self, values, normalize=True):
        self.world.write(self.module, values, normalize)

    def read(self, data_type, names, normalize=True):
        return self.world.read(self.module, data_type, names, normalize)

    def read_sampled(self, data_type, names, normalize=True):
        return self.read(data_type, names, normalize), {}

    def configure(self, params, names):
        pass

    def enable_torque(self, names):
        pass

    def disable_torque(self, names):
        pass


@pytest.fixture(scope="module")
def robot():
    modules = {}
    for name, (cls, _, _) in MODULES.items():
        data = resolve_with_deployment(load_yaml(TEMPLATES / f"{name}.yaml"))
        data.pop("actuator_port", None)
        modules[name] = cls(cls.config_class(**data), name)

    specs = {
        f"{name}/{component}": _joint_spec(actuator)
        for name, module in modules.items()
        for component, actuator in module.actuators.items()
        if getattr(actuator.cfg, "sim_joint", None)
    }
    attachments = [ModuleAttachment(module="base", mjcf=A3_BODY_MJCF, prefix="body/")] + [
        ModuleAttachment(module=name, mjcf=mjcf, parent_site="body/torso", child_site="mount", prefix=prefix)
        for name, (_, mjcf, prefix) in MODULES.items()
        if name != "base"
    ]
    world = MujocoWorldServer(SceneConfig(attachments=attachments, timestep=0.002), specs, {}, {})
    world._build()
    # Attached models' options are dropped; whatever world hosts the A3 sets this.
    world.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world._lock = threading.Lock()
    for name, module in modules.items():
        for port in module.module_bus.components_by_port:
            module.module_bus.override_port_bus(port, WorldBus(world, name))
        module.load_calibration()
        module.connect()
        module.initialize()

    frequency = 50.0
    steps_per_tick = round(1.0 / (frequency * world.model.opt.timestep))

    def run(seconds, during=None):
        for _ in range(round(seconds * frequency)):
            t0 = time.monotonic()
            if during is not None:
                during()
            for module in modules.values():
                module.control_step()
            for _ in range(steps_per_tick):
                mujoco.mj_step(world.model, world.data)
            assert not world.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number, "simulation diverged"
            time.sleep(max(0.0, 1.0 / frequency - (time.monotonic() - t0)))

    run(0.5)
    return modules, world, run


def joints(module, names):
    read = module.read_sensors(PosData, list(names))
    return np.array([read[n]["value"] for n in names])


def move_j(module, targets, speed=2.0):
    schema = HeadAction if module.name == "head" else ArmAction
    action = schema(
        action_type=ActionType.MOVE_J,
        data={joint: {"value": value} for joint, value in targets.items()},
        params={"speed": speed},
    )
    module._dispatch_action(action, time.monotonic())


def qpos(world, joint):
    return float(world.data.qpos[world.model.jnt_qposadr[world.model.joint(joint).id]])


def test_the_robot_holds_its_zero_pose_when_uncommanded(robot):
    _, world, run = robot
    held = [f"left/{j}" for j in ARM_JOINTS] + [f"right/{j}" for j in ARM_JOINTS]
    held += [f"head/{j}" for j in HEAD_JOINTS]
    held += ["body/waist_yaw_joint", "body/waist_roll_joint", "body/waist_pitch_joint"]
    run(0.5)
    # Gravity sags the held joints a little against their position actuators.
    sag = {joint: qpos(world, joint) for joint in held}
    assert max(abs(v) for v in sag.values()) < math.radians(3), sag


@pytest.mark.parametrize("arm", ["left_arm", "right_arm"])
def test_a_joint_move_reaches_its_targets(robot, arm):
    modules, world, run = robot
    prefix = MODULES[arm][2]
    targets = dict(zip(ARM_JOINTS, (-30.0, 0.0, 0.0, 20.0, 10.0, 0.0, 0.0)))
    # Roll away from the body is positive on the left arm and negative on the right.
    targets["shoulder_roll"] = 40.0 if arm == "left_arm" else -40.0
    move_j(modules[arm], targets)
    # The template's max_joint_speed is gentle: the largest move takes ~2.5 s.
    run(4.0)
    assert joints(modules[arm], list(targets)) == pytest.approx(list(targets.values()), abs=3.0)
    rad = modules[arm].read_sensors(PosData, ["shoulder_roll"], normalize=False)["shoulder_roll"]["value"]
    assert qpos(world, f"{prefix}shoulder_roll") == pytest.approx(rad, abs=1e-6)
    move_j(modules[arm], dict.fromkeys(ARM_JOINTS, 0.0) | {"shoulder_roll": targets["shoulder_roll"]})
    run(4.0)


def test_a_cartesian_move_reaches_its_pose_through_ik(robot):
    modules, _, run = robot
    arm = modules["right_arm"]
    # Hand forward and down, elbow bent (-0.4, -0.3, 0, 1.2, 0, 0, 0 rad).
    move_j(arm, dict(zip(ARM_JOINTS, (-13.9, 71.4, 0.0, 59.7, 0.0, 0.0, 0.0))))
    run(4.0)
    start = arm.read_pose()
    # Holding the hand's orientation, a few cm forward and up is well inside
    # reach from here; much more and differential IK converges short, by design.
    target = start + np.array([0.03, 0.0, 0.04, 0.0, 0.0, 0.0])
    action = ArmAction(
        action_type=ActionType.MOVE_L,
        data={axis: {"value": float(v)} for axis, v in zip(("x", "y", "z", "rx", "ry", "rz"), target)},
    )
    arm._dispatch_action(action, time.monotonic())
    run(3.0)
    reached = arm.read_pose()
    assert reached[:3] == pytest.approx(target[:3], abs=0.015)
    assert reached[3:] == pytest.approx(target[3:], abs=0.05)


def test_the_head_turns_and_nods(robot):
    modules, world, run = robot
    head = modules["head"]
    move_j(head, {"yaw": 50.0, "pitch": 60.0})
    run(3.0)
    assert joints(head, ["yaw", "pitch"]) == pytest.approx([50.0, 60.0], abs=6.0)
    # Positive normalized yaw turns left and positive pitch looks down.
    assert qpos(world, "head/yaw") > 0.4 and qpos(world, "head/pitch") > 0.1
    move_j(head, {"yaw": 0.0, "pitch": 0.0})
    run(3.0)


def test_the_feet_stay_off_the_floor(robot):
    _, world, run = robot
    run(0.2)
    floor = world.model.geom("floor").id
    assert not any(floor in (c.geom1, c.geom2) for c in world.data.contact[: world.data.ncon])


def test_the_base_walks_its_body_twist(robot):
    modules, _, run = robot
    base = modules["base"]

    def pose():
        return joints(base, ["x", "y", "yaw"])

    def stream(**twist):
        return lambda: base._dispatch_action(
            ModuleAction(action_type=AgibotAction.SET_VELOCITY, params=twist), time.monotonic()
        )

    # Ramping up loses what ramping down adds, and the base keeps going for
    # its command timeout after the stream ends.
    coast = base.cfg.command_timeout_s
    start = pose()
    run(1.0, stream(wz=0.3))
    run(1.0)
    turned = pose()
    assert turned[2] - start[2] == pytest.approx(0.3 * (1.0 + coast), abs=0.08)

    run(1.5, stream(vx=0.2))
    run(1.0)
    moved = pose() - turned
    assert float(np.hypot(*moved[:2])) == pytest.approx(0.2 * (1.5 + coast), abs=0.04)
    # Forward is along the heading it turned to, not the world's x.
    assert math.atan2(moved[1], moved[0]) == pytest.approx(turned[2], abs=0.1)
