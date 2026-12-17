import json
import logging
import math
import sys
import types

import numpy as np
import pytest

from solarian_agibot_a3.common import ros
from solarian_agibot_a3 import ARM_JOINTS, ARM_SDK_NAMES, NECK_SDK_NAMES, proto
from solarian_agibot_a3.transport import (
    ARM_COMMAND_TOPIC,
    NECK_COMMAND_TOPIC,
    FakeTransport,
    RclpyTransport,
    make_transport,
)


def test_the_sdk_names_follow_the_a3_joint_order():
    assert ARM_JOINTS[4:] == ("wrist_roll", "wrist_pitch", "wrist_yaw")
    # As the robot's arm_joint_state and neck_joint_state name them.
    joints = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    assert ARM_SDK_NAMES == tuple(f"left_{j}_joint" for j in joints) + tuple(f"right_{j}_joint" for j in joints)
    assert ARM_SDK_NAMES[0] == "left_shoulder_pitch_joint" and ARM_SDK_NAMES[13] == "right_wrist_yaw_joint"
    assert NECK_SDK_NAMES == ("head_yaw_joint", "head_pitch_joint")


# ---- FakeTransport -----------------------------------------------------------
def test_the_fake_reports_its_action_freshly():
    robot = FakeTransport()
    info, at = robot.action_info()
    assert (info.current_action, info.status) == ("MOTION", "RUNNING")
    robot.action = "PD_STAND"
    assert robot.action_info()[0].current_action == "PD_STAND"
    robot.action_at = at - 10.0
    assert robot.action_info()[1] == at - 10.0
    robot.action = None
    assert robot.action_info() is None


def test_the_fake_joints_follow_commands_only_in_motion():
    robot = FakeTransport(action="PD_STAND")
    robot.send_arms(np.full(14, 0.2))
    robot.send_neck([0.1, -0.1])
    assert np.allclose(robot.arm_state().positions, 0.0)
    assert np.allclose(robot.neck_state().positions, 0.0)
    assert len(robot.arm_commands) == 1 and len(robot.neck_commands) == 1

    robot.action = "MOTION"
    robot.send_arms(np.full(14, 0.2))
    robot.send_neck([0.1, -0.1])
    assert np.allclose(robot.arm_state().positions, 0.2)
    assert np.allclose(robot.neck_state().positions, [0.1, -0.1])
    robot.send_velocity(0.1, 0.0, -0.1)
    assert robot.velocities == [(0.1, 0.0, -0.1)]
    assert robot.odometry() is None


def test_a_read_only_fake_refuses_every_command():
    robot = FakeTransport(read_only=True)
    for send, args in ((robot.send_arms, (np.zeros(14),)), (robot.send_neck, ([0, 0],)), (robot.send_velocity, (0, 0, 0))):
        with pytest.raises(RuntimeError, match="read-only"):
            send(*args)
    assert robot.arm_commands == robot.neck_commands == robot.velocities == []


def test_make_transport():
    assert isinstance(make_transport("fake"), FakeTransport)
    ros2, observer = make_transport("ros2"), make_transport("ros2_read_only")
    assert isinstance(ros2, RclpyTransport) and not ros2.read_only
    assert isinstance(observer, RclpyTransport) and observer.read_only
    with pytest.raises(ValueError, match="'ros2'.*'ros2_read_only'.*'fake'"):
        make_transport("serial")


# ---- RclpyTransport, on stand-ins for ROS --------------------------------------
class Msg(types.SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(header=types.SimpleNamespace(stamp=None), **kwargs)


class Node:
    def __init__(self):
        self.subscriptions: dict[str, object] = {}
        self.publishers: dict[str, "Publisher"] = {}

    def create_subscription(self, message, topic, callback, qos):
        self.subscriptions[topic] = callback

    def create_publisher(self, message, topic, qos):
        self.publishers[topic] = Publisher()
        return self.publishers[topic]


class Publisher:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)


@pytest.fixture
def node(monkeypatch):
    for package, names in (
        ("sensor_msgs", ("JointState",)),
        ("nav_msgs", ("Odometry",)),
        ("ros2_plugin_proto", ("RosMsgWrapper",)),
    ):
        msg = types.ModuleType(f"{package}.msg")
        for name in names:
            setattr(msg, name, Msg)
        top = types.ModuleType(package)
        top.msg = msg
        monkeypatch.setitem(sys.modules, package, top)
        monkeypatch.setitem(sys.modules, f"{package}.msg", msg)
    node = Node()
    monkeypatch.setattr(ros, "shared_node", lambda: node)
    monkeypatch.setattr(ros, "qos", lambda **kwargs: kwargs)
    monkeypatch.setattr(ros, "now_msg", lambda: "now")
    return node


def joint_msg(names, positions, velocities=()):
    return types.SimpleNamespace(name=list(names), position=list(positions), velocity=list(velocities))


def test_read_only_subscribes_and_creates_no_publisher(node):
    transport = RclpyTransport(read_only=True)
    transport.open()

    assert set(node.subscriptions) == {
        "/motion/control/arm_joint_state",
        "/motion/control/neck_joint_state",
        proto.ACTION_INFO_TOPIC,
        "/legged_odometry_node/legged_odometry",
    }
    assert node.publishers == {}
    with pytest.raises(RuntimeError, match="read-only"):
        transport.send_arms(np.zeros(14))
    with pytest.raises(RuntimeError, match="read-only"):
        transport.send_velocity(0.0, 0.0, 0.0)


# ros2_stamp0 leaves the joint commands' stamp at the message's default: 0 on
# the real JointState, None on the test double.
@pytest.mark.parametrize(("name", "stamp"), [("ros2", "now"), ("ros2_stamp0", None)])
def test_commands_publish_names_positions_and_the_wrapped_twist(node, name, stamp):
    transport = make_transport(name)
    transport.open()
    transport.open()
    assert set(node.publishers) == {ARM_COMMAND_TOPIC, NECK_COMMAND_TOPIC, proto.LOCOMOTION_TOPIC}

    transport.send_arms(np.arange(14) * 0.1)
    transport.send_neck([0.2, -0.1])
    transport.send_velocity(0.1, 0.0, -0.2)

    [arms] = node.publishers[ARM_COMMAND_TOPIC].sent
    assert arms.name == list(ARM_SDK_NAMES) and arms.position == pytest.approx(np.arange(14) * 0.1)
    [neck] = node.publishers[NECK_COMMAND_TOPIC].sent
    assert arms.header.stamp == neck.header.stamp == stamp
    assert neck.name == list(NECK_SDK_NAMES) and neck.position == [0.2, -0.1]
    [twist] = node.publishers[proto.LOCOMOTION_TOPIC].sent
    assert twist.serialization_type == "json"
    body = json.loads(proto.wrapper_bytes(twist.data))
    assert body["data"] == {"mode": 0, "forward_velocity": 0.1, "lateral_velocity": 0.0, "angular_velocity": -0.2}


def test_joint_states_are_reordered_by_name(node):
    transport = RclpyTransport(read_only=True)
    transport.open()
    names = list(reversed(ARM_SDK_NAMES))
    node.subscriptions["/motion/control/arm_joint_state"](joint_msg(names, range(14), [1.0] * 14))
    node.subscriptions["/motion/control/neck_joint_state"](joint_msg(["head_pitch_joint", "head_yaw_joint"], [0.3, 0.4]))

    arms = transport.arm_state()
    assert arms.positions.tolist() == list(range(13, -1, -1))
    assert arms.velocities.tolist() == [1.0] * 14
    neck = transport.neck_state()
    assert neck.positions.tolist() == [0.4, 0.3]
    assert neck.velocities.tolist() == [0.0, 0.0], "no velocities: zeros"


def test_a_joint_state_missing_a_joint_is_ignored_with_one_warning(node, caplog):
    transport = RclpyTransport(read_only=True)
    transport.open()
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            node.subscriptions["/motion/control/neck_joint_state"](joint_msg(["head_yaw_joint"], [0.3]))
    assert transport.neck_state() is None
    assert caplog.text.count("without head_pitch_joint") == 1


def test_action_info_is_decoded_and_a_bad_one_keeps_the_last(node, caplog):
    transport = RclpyTransport(read_only=True)
    transport.open()
    on_action = node.subscriptions[proto.ACTION_INFO_TOPIC]
    good = json.dumps({"data": {"current_action": 210, "status": 200}}).encode()

    on_action(types.SimpleNamespace(serialization_type="json", data=proto.to_octets(good)))
    info, _ = transport.action_info()
    assert info.current_action == "MOTION"

    with caplog.at_level(logging.WARNING):
        on_action(types.SimpleNamespace(serialization_type="json", data=proto.to_octets(b"{not json")))
    assert transport.action_info()[0].current_action == "MOTION"
    assert "could not decode the action info" in caplog.text


def test_odometry_takes_yaw_from_the_quaternion(node):
    transport = RclpyTransport(read_only=True)
    transport.open()
    yaw = 0.7
    pose = types.SimpleNamespace(
        position=types.SimpleNamespace(x=1.0, y=-2.0, z=0.9),
        orientation=types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2)),
    )
    node.subscriptions["/legged_odometry_node/legged_odometry"](odometry_msg(pose, sec=12, nanosec=0))
    (x, y, got_yaw), _ = transport.odometry()
    assert (x, y, got_yaw) == pytest.approx((1.0, -2.0, yaw))


def odometry_msg(pose, sec, nanosec):
    stamp = types.SimpleNamespace(sec=sec, nanosec=nanosec)
    return types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp), pose=types.SimpleNamespace(pose=pose))


def test_an_odometry_with_stamp_0_is_uninitialised_and_ignored(node, caplog):
    transport = RclpyTransport(read_only=True)
    transport.open()
    on_odometry = node.subscriptions["/legged_odometry_node/legged_odometry"]
    zero = types.SimpleNamespace(
        position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
        orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    on_odometry(odometry_msg(zero, sec=0, nanosec=0))
    assert transport.odometry() is None
    assert "stamp 0" in caplog.text
    moved = types.SimpleNamespace(position=types.SimpleNamespace(x=0.5, y=0.0, z=0.0), orientation=zero.orientation)
    on_odometry(odometry_msg(moved, sec=0, nanosec=1))
    on_odometry(odometry_msg(zero, sec=0, nanosec=0))
    assert transport.odometry()[0] == pytest.approx([0.5, 0.0, 0.0])


def test_nothing_that_commands_the_robot_can_change_its_action():
    """A person changes the action; the transport and bridge only read it."""
    import inspect

    from solarian_agibot_a3 import bridge, transport

    for module in (transport, bridge):
        source = inspect.getsource(module)
        for name in ("SetAction", "set_action", "MotionControlActionService", ".call("):
            assert name not in source, f"{module.__name__} mentions {name}"
