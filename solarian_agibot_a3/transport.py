"""What the bridge needs from the A3's SDK, over ROS 2 or in memory.

:class:`RclpyTransport` is the robot, from its HDU. :class:`FakeTransport`
stands in for it in the tests and with ``a3_transport: fake``: it accepts the
same commands, and its joints follow them while it is in ``MOTION``.

A read-only transport observes the robot and creates no command publisher;
its ``send_*`` raise. ``ros2_stamp0`` is ``ros2`` with the arm and neck
commands' header stamp left at 0: an untested fallback, to try if the
robot ignores stamped arm and neck commands. The X2's motion controller
needed it, and whether the A3's reads the stamp is unknown.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from solarian_agibot_a3 import ARM_SDK_NAMES, NECK_SDK_NAMES
from solarian_agibot_a3.proto import ActionInfo

logger = logging.getLogger(__name__)

ARM_STATE_TOPIC = "/motion/control/arm_joint_state"
ARM_COMMAND_TOPIC = "/motion/control/arm_joint_command"
NECK_STATE_TOPIC = "/motion/control/neck_joint_state"
NECK_COMMAND_TOPIC = "/motion/control/neck_joint_command"
#: motion_player's neck input, which Agibot's assistant moves the head on.
#: The motion controller ignored NECK_COMMAND_TOPIC in MOTION (2026-12-18).
PLAYER_NECK_COMMAND_TOPIC = "/motion/player/neck_joint_command"
#: The planner's arm input (joint_msgs/JointCommand), which Agibot's teleop
#: drives the arms on in MOTION ("in place upper body"). The motion
#: controller ignored ARM_COMMAND_TOPIC in MOTION (2026-12-18).
PNC_ARM_COMMAND_TOPIC = "/motion/control/pnc/arm_joint_command"
#: Nm/rad and Nm s/rad by arm joint, in ARM_SDK_NAMES order: Agibot's teleop
#: preset (config/teleop_avatar/em_aimrt_teleop_avatar.yaml,
#: in_place_arm_joint_kp and _kd, on the HDU).
PNC_ARM_STIFFNESS = (112.57, 147.88, 117.0, 143.0, 40.31, 10.0, 8.75) * 2
PNC_ARM_DAMPING = (3.05, 3.52, 6.1, 5.0, 2.71, 0.95, 0.93) * 2
#: ASSUMPTION: the legged odometry, not ``torso_odometry``, is the base's
#: pose in the frame the walking twist moves it in.
#: Observed on the robot in PASSIVE: neither publishes live; each has only a
#: latched (reliable, transient local) sample, the legged one all zeros with
#: stamp 0. Whether they publish while walking is unconfirmed.
ODOMETRY_TOPIC = "/legged_odometry_node/legged_odometry"


@dataclass
class JointState:
    """One joint group's latest state: radians, rad/s, and when it arrived."""

    positions: np.ndarray
    velocities: np.ndarray
    at: float = field(default_factory=time.monotonic)


class A3Transport(ABC):
    #: True: observe only, never command the robot.
    read_only: bool

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def action_info(self) -> tuple[ActionInfo, float] | None:
        """The motion controller's latest action report and its ``time.monotonic()`` arrival, or None before one."""

    @abstractmethod
    def arm_state(self) -> JointState | None:
        """The 14 arm joints in :data:`ARM_SDK_NAMES` order, or None before the first message."""

    @abstractmethod
    def neck_state(self) -> JointState | None:
        """Neck yaw and pitch, or None before the first message."""

    @abstractmethod
    def odometry(self) -> tuple[np.ndarray, float] | None:
        """The base's ``(x, y, yaw)`` in m and rad and its arrival time, or None."""

    @abstractmethod
    def send_arms(self, positions: Sequence[float]) -> None:
        """The 14 arm targets in radians, in :data:`ARM_SDK_NAMES` order."""

    @abstractmethod
    def send_neck(self, positions: Sequence[float]) -> None:
        """Neck yaw and pitch targets in radians."""

    @abstractmethod
    def send_velocity(self, forward: float, lateral: float, angular: float) -> None:
        """The walking twist, each component normalized to [-1, 1] of the robot's full scale."""

    def _check_writable(self) -> None:
        if self.read_only:
            raise RuntimeError("the A3 transport is read-only; it sends no command")


class FakeTransport(A3Transport):
    """An A3 in memory: commands are recorded, and joints follow them at once in ``MOTION``."""

    def __init__(self, action: str | None = "MOTION", read_only: bool = False):
        self.read_only = read_only
        #: Stamps its reports; a test sets its own clock.
        self.clock = time.monotonic
        #: The current action it reports; None reports nothing.
        self.action = action
        #: When the report arrived; None is always now.
        self.action_at: float | None = None
        #: ``(pose, arrival)`` to report as the robot's odometry; None has none.
        self.pose: tuple[np.ndarray, float] | None = None
        #: When the joint states arrived; None is always now.
        self.state_at: float | None = None
        self.arms = JointState(np.zeros(14), np.zeros(14))
        self.neck = JointState(np.zeros(2), np.zeros(2))
        self.arm_commands: list[np.ndarray] = []
        self.neck_commands: list[np.ndarray] = []
        self.velocities: list[tuple[float, float, float]] = []
        self.is_open = False

    def open(self) -> None:
        self.is_open = True

    def close(self) -> None:
        self.is_open = False

    def action_info(self) -> tuple[ActionInfo, float] | None:
        if self.action is None:
            return None
        at = self.clock() if self.action_at is None else self.action_at
        return ActionInfo(self.action, "", "RUNNING"), at

    def arm_state(self) -> JointState | None:
        at = self.clock() if self.state_at is None else self.state_at
        return JointState(self.arms.positions.copy(), self.arms.velocities.copy(), at)

    def neck_state(self) -> JointState | None:
        at = self.clock() if self.state_at is None else self.state_at
        return JointState(self.neck.positions.copy(), self.neck.velocities.copy(), at)

    def odometry(self) -> tuple[np.ndarray, float] | None:
        return self.pose

    def send_arms(self, positions) -> None:
        self._check_writable()
        positions = np.array(positions, dtype=float)
        self.arm_commands.append(positions)
        if self.action == "MOTION":
            self.arms = JointState(positions, np.zeros(14), self.clock())

    def send_neck(self, positions) -> None:
        self._check_writable()
        positions = np.array(positions, dtype=float)
        self.neck_commands.append(positions)
        if self.action == "MOTION":
            self.neck = JointState(positions, np.zeros(2), self.clock())

    def send_velocity(self, forward, lateral, angular) -> None:
        self._check_writable()
        self.velocities.append((forward, lateral, angular))


class RclpyTransport(A3Transport):
    """The A3's motion controller, through its ROS 2 topics on the HDU."""

    def __init__(
        self, read_only: bool, zero_stamp: bool = False, neck_topic: str = NECK_COMMAND_TOPIC, pnc_arms: bool = False,
    ):
        self.read_only = read_only
        #: Send the arms to the planner (PNC_ARM_COMMAND_TOPIC) with Agibot's
        #: stiffness and damping, not to the motion controller's JointState topic.
        self.pnc_arms = pnc_arms
        #: Where the neck commands go: the motion controller's topic, or motion_player's.
        self.neck_topic = neck_topic
        #: Leave the arm and neck commands' stamp at 0. ASSUMPTION, an
        #: untested fallback, to try if the robot ignores stamped arm and
        #: neck commands: the X2's motion controller dropped a command
        #: stamped over 200 ms from its own clock (another computer's), and
        #: took stamp 0 as "now". Whether the A3's checks the stamp at all is
        #: unknown; the HDU-MDU clock offset says whether it could matter.
        self.zero_stamp = zero_stamp
        self._lock = threading.Lock()
        self._arms: JointState | None = None
        self._neck: JointState | None = None
        self._action: tuple[ActionInfo, float] | None = None
        self._odometry: tuple[np.ndarray, float] | None = None
        self._warned_at: dict[str, float] = {}
        self._node = None

    def open(self) -> None:
        from nav_msgs.msg import Odometry
        from ros2_plugin_proto.msg import RosMsgWrapper
        from sensor_msgs.msg import JointState as JointStateMsg

        from solarian_agibot_a3.common import ros
        from solarian_agibot_a3.proto import ACTION_INFO_TOPIC, LOCOMOTION_TOPIC

        # Kept once made, across reopens: see ros.shared_node.
        if self._node is not None:
            return
        node = ros.shared_node()
        # Observed on the robot: the arm, neck and action_info publishers are
        # best effort + transient local, the odometry reliable + transient
        # local. A best-effort volatile subscription matches all of them (a
        # reliable one would hear nothing from best effort); being volatile it
        # skips the latched samples and waits for live ones.
        state = ros.qos(reliable=False)
        for message, topic, on_message in (
            (JointStateMsg, ARM_STATE_TOPIC, self._on_arm_state),
            (JointStateMsg, NECK_STATE_TOPIC, self._on_neck_state),
            (RosMsgWrapper, ACTION_INFO_TOPIC, self._on_action_info),
            (Odometry, ODOMETRY_TOPIC, self._on_odometry),
        ):
            node.create_subscription(message, topic, on_message, state)
        if not self.read_only:
            # Observed on the robot: the motion controller subscribes to the
            # arm, neck and locomotion commands best effort + volatile, which a
            # best-effort volatile publisher matches.
            command = ros.qos(reliable=False)
            if self.pnc_arms:
                from joint_msgs.msg import JointCommand

                self._arm_publisher = node.create_publisher(JointCommand, PNC_ARM_COMMAND_TOPIC, command)
            else:
                self._arm_publisher = node.create_publisher(JointStateMsg, ARM_COMMAND_TOPIC, command)
            self._neck_publisher = node.create_publisher(JointStateMsg, self.neck_topic, command)
            # Observed on the robot: locomotion_velocity already has two other
            # publishers (Agibot's skill and planning nodes); walking commands
            # share the topic with them.
            self._velocity_publisher = node.create_publisher(RosMsgWrapper, LOCOMOTION_TOPIC, command)
        self._node = node

    def close(self) -> None:
        """Nothing to release: the topics stay open with the process's node."""

    def action_info(self) -> tuple[ActionInfo, float] | None:
        with self._lock:
            return self._action

    def arm_state(self) -> JointState | None:
        with self._lock:
            return self._arms

    def neck_state(self) -> JointState | None:
        with self._lock:
            return self._neck

    def odometry(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            return self._odometry

    def send_arms(self, positions) -> None:
        self._check_writable()
        if self.pnc_arms:
            self._arm_publisher.publish(_pnc_arm_command(positions, self.zero_stamp))
        else:
            self._arm_publisher.publish(_joint_command(ARM_SDK_NAMES, positions, self.zero_stamp))

    def send_neck(self, positions) -> None:
        self._check_writable()
        self._neck_publisher.publish(_joint_command(NECK_SDK_NAMES, positions, self.zero_stamp))

    def send_velocity(self, forward, lateral, angular) -> None:
        self._check_writable()
        from ros2_plugin_proto.msg import RosMsgWrapper

        from solarian_agibot_a3 import proto

        serialization_type, data = proto.encode_locomotion(forward, lateral, angular)
        msg = RosMsgWrapper()
        msg.serialization_type = serialization_type
        msg.data = proto.to_octets(data)
        self._velocity_publisher.publish(msg)

    # ---- callbacks, on the ROS thread -----------------------------------------
    def _on_arm_state(self, msg) -> None:
        state = self._reorder(msg, ARM_SDK_NAMES, "arm")
        if state is not None:
            with self._lock:
                self._arms = state

    def _on_neck_state(self, msg) -> None:
        state = self._reorder(msg, NECK_SDK_NAMES, "neck")
        if state is not None:
            with self._lock:
                self._neck = state

    def _on_action_info(self, msg) -> None:
        from solarian_agibot_a3 import proto

        try:
            info = proto.decode_action_info(msg.serialization_type, proto.wrapper_bytes(msg.data))
        except Exception as exc:  # noqa: BLE001 - a payload off the wire; keep the last good report
            self._warn("action_info", f"A3: could not decode the action info ({exc}); keeping the last one")
            return
        with self._lock:
            self._action = (info, time.monotonic())

    def _on_odometry(self, msg) -> None:
        stamp = msg.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            # ASSUMPTION: a stamp-0 message is uninitialised. Observed on the
            # robot: the latched legged_odometry sample has stamp 0 and a zero
            # pose; whether live messages carry real stamps is unverified.
            self._warn("odometry", "A3: an odometry message with stamp 0; ignored")
            return
        position, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._odometry = (np.array([position.x, position.y, yaw]), time.monotonic())

    def _reorder(self, msg, names: tuple[str, ...], what: str) -> JointState | None:
        """``msg``'s joints in ``names`` order, or None (with a warning) if any is missing."""
        index = {name: i for i, name in enumerate(msg.name)}
        missing = [name for name in names if name not in index]
        if missing:
            self._warn(what, f"A3: a {what} joint state without {', '.join(missing)}; ignored")
            return None
        order = [index[name] for name in names]
        velocity = np.asarray(msg.velocity, dtype=float)
        return JointState(
            np.asarray(msg.position, dtype=float)[order],
            velocity[order] if len(velocity) == len(index) else np.zeros(len(names)),
        )

    def _warn(self, key: str, message: str) -> None:
        """Log ``message`` at most once every 10 s for each ``key``."""
        now = time.monotonic()
        if now - self._warned_at.get(key, -math.inf) > 10.0:
            self._warned_at[key] = now
            logger.warning(message)


def _joint_command(names: tuple[str, ...], positions: Sequence[float], zero_stamp: bool):
    from sensor_msgs.msg import JointState as JointStateMsg

    from solarian_agibot_a3.common import ros

    msg = JointStateMsg()
    if not zero_stamp:
        msg.header.stamp = ros.now_msg()
    msg.name = list(names)
    msg.position = [float(v) for v in positions]
    return msg


def _pnc_arm_command(positions: Sequence[float], zero_stamp: bool):
    """The 14 arm joints as the planner takes them: position, zero velocity and effort, Agibot's gains."""
    from joint_msgs.msg import Command, JointCommand

    from solarian_agibot_a3.common import ros

    msg = JointCommand()
    if not zero_stamp:
        msg.header.stamp = ros.now_msg()
    msg.joints = [
        Command(name=name, position=float(position), velocity=0.0, effort=0.0, stiffness=kp, damping=kd)
        for name, position, kp, kd in zip(ARM_SDK_NAMES, positions, PNC_ARM_STIFFNESS, PNC_ARM_DAMPING, strict=True)
    ]
    return msg


#: The ROS 2 transports by name, with the ``RclpyTransport`` options each sets.
ROS2_TRANSPORTS = {
    "ros2": {"read_only": False},
    "ros2_stamp0": {"read_only": False, "zero_stamp": True},
    "ros2_read_only": {"read_only": True},
    # ASSUMPTION, a test: the neck through motion_player, as Agibot's assistant moves it.
    "ros2_player_neck": {"read_only": False, "neck_topic": PLAYER_NECK_COMMAND_TOPIC},
    # ASSUMPTION, a test: the arms through the planner, as Agibot's teleop moves them, and the neck as above.
    "ros2_pnc": {"read_only": False, "neck_topic": PLAYER_NECK_COMMAND_TOPIC, "pnc_arms": True},
}
TRANSPORTS = (*ROS2_TRANSPORTS, "fake")


def make_transport(name: str) -> A3Transport:
    if name in ROS2_TRANSPORTS:
        return RclpyTransport(**ROS2_TRANSPORTS[name])
    if name == "fake":
        return FakeTransport()
    raise ValueError(f"A3: no transport '{name}'; use one of {', '.join(repr(t) for t in TRANSPORTS)}")
