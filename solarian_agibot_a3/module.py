"""A3 modules: two 7-joint arms with Cartesian IK, the head, and the walking base.

They run as threads of the robot process: every A3 bus shares one bridge to
the robot (:mod:`solarian_agibot_a3.bridge`), and a bridge lives in one process.
"""

from __future__ import annotations

import logging
import time

import numpy as np
from solarian.core.action import ActionType, ModuleAction, action_handler
from solarian.core.arm_module import ArmModule
from solarian.core.execution import ExecutionMode
from solarian.core.ik import CartesianIKActuator, MinkIK
from solarian.core.ik.bus import IKActuatorBus
from solarian_agibot.action import AgibotAction
from solarian_agibot.base import AgibotBaseConfig, AgibotBaseModule
from solarian_agibot.operator import OperatorEvents
from solarian_agibot_a3 import (
    A3_HEAD_MJCF,
    A3_LEFT_ARM_MJCF,
    A3_RIGHT_ARM_MJCF,
    ARM_JOINTS,
    HEAD_JOINTS,
)
from solarian_agibot_a3.actuator import A3BaseAxis, A3Joint
from solarian_agibot_a3.bus import A3Bus

logger = logging.getLogger("module")


def _arm_ik(mjcf: str) -> MinkIK:
    return MinkIK(
        mjcf=mjcf,
        joints=dict(zip(ARM_JOINTS, ARM_JOINTS)),
        frame="flange",
        position_cost=1.0,
        orientation_cost=0.5,
    )


def _bridge(module: ArmModule):
    """The A3 bridge under ``module``'s joints, or None in sim, where they are on the simulator's bus."""
    for bus in module.module_bus.component_bus_by_port.values():
        if isinstance(bus, IKActuatorBus):
            bus = bus.inner_bus
        if isinstance(bus, A3Bus) and bus.is_connected:
            return bus.bridge
    return None


class _HandedOverJointMoves:
    """Mixin for an A3 arm or head: a joint move is driven only while a person has handed the robot over.

    One asked or under way while it is not is dropped, so it is not driven
    once they do: the bridge would take each later sample of its trajectory
    for a new request.
    """

    def _write_joints_rad(self, q: np.ndarray) -> None:
        bridge = _bridge(self)
        if bridge is not None and not bridge.handed_over:
            interp, self._joint_interp = self._joint_interp, None
            if interp is not None and time.monotonic() < float(interp.times[-1]):
                bridge.warn_not_handed_over()
            return
        super()._write_joints_rad(q)


class A3ArmModule(_HandedOverJointMoves, ArmModule):
    """One A3 arm: seven joints, and IK in the torso frame (x forward, y left, z up).

    The concrete sides differ only in the model their IK solves on; of their
    joint limits only shoulder_roll's mirror.

    On the robot it writes a joint move only while a person has handed the
    robot over, and a Cartesian pose only to follow a Cartesian command,
    while the robot is handed over, and only when the IK would change its
    answer. A hold solved from the measured joints is not a
    hold: mink's posture task pulls them toward the model's zeros, up to
    about 0.28 rad from mid-range, which the bridge would take as a move
    (stopping motion_player). The bridge holds a group where it stands until
    it is given a target.
    """

    execution_mode = ExecutionMode.THREAD

    shoulder_pitch = A3Joint()
    shoulder_roll = A3Joint()
    shoulder_yaw = A3Joint()
    elbow = A3Joint()
    wrist_roll = A3Joint()
    wrist_pitch = A3Joint()
    wrist_yaw = A3Joint()

    x = CartesianIKActuator()
    y = CartesianIKActuator()
    z = CartesianIKActuator()
    rx = CartesianIKActuator()
    ry = CartesianIKActuator()
    rz = CartesianIKActuator()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: The pose last written, None when the next one must be written.
        self._written_pose: np.ndarray | None = None
        #: Whether the pose trajectory, since it was seeded from the measured
        #: pose, has carried a Cartesian command.
        self._pose_commanded = False
        #: Whether a tick wrote no pose since the last write.
        self._pose_skipped = False

    def _ensure_pose_interpolator(self, t_now: float | None = None) -> None:
        if self.interp is None:
            self._pose_commanded = False
        super()._ensure_pose_interpolator(t_now)

    def servoJ(self, q, duration: float = 0.1, t_now: float | None = None) -> None:
        # The base class follows a streamed target at any speed; these arms
        # move near people, so a target is never reached faster than
        # max_joint_speed (a streamed gesture then lags rather than speeds).
        t = float(t_now if t_now is not None else time.monotonic())
        if self.cfg.max_joint_speed is not None:
            current = self._read_joints_rad() if self._joint_interp is None else self._joint_interp(t)
            far = float(np.max(np.abs(np.asarray(q, dtype=np.float64).reshape(-1) - current)))
            duration = max(float(duration), far / float(self.cfg.max_joint_speed))
        super().servoJ(q, duration=duration, t_now=t)

    def _write_pose(self, pose: np.ndarray) -> None:
        pose = np.asarray(pose, dtype=np.float64).reshape(-1)
        self._pose_commanded = self._pose_commanded or len(self.interp.times) > 1
        bus = self._ik_bus()
        # In sim the joints are on the simulator's bus, and there is no bridge.
        if isinstance(bus.inner_bus, A3Bus):
            if not bus.inner_bus.bridge.handed_over:
                # What is asked before a person hands the robot over is not
                # driven once they do, as the bridge drops its targets.
                self._written_pose = None
                self._pose_skipped = True
                if self._pose_commanded:
                    self._clear_pose_interpolator()
                return
            if not self._pose_commanded:
                self._pose_skipped = True
                return
        if (
            self._written_pose is not None
            and np.array_equal(pose, self._written_pose)
            and not bus.joint_speed_bound
            # Fewer passes than allowed: the last solve converged, or none ran.
            and bus.solve_iterations < bus.ik_iterations
        ):
            self._pose_skipped = True
            return
        if self._pose_skipped:
            # The IK bus times its step by the gap since its last write; a
            # skipped tick is not one, and the gap would let the first ticks
            # step the joints faster than max_joint_speed.
            bus._last_write_time = None
            self._pose_skipped = False
        super()._write_pose(pose)
        self._written_pose = pose

    @action_handler(ActionType.HOLD_SAFE)
    def _handle_hold_safe(self, action: ModuleAction, t_now: float) -> bool:
        self._written_pose = None
        return super()._handle_hold_safe(action, t_now)

    def disable_torque(self, component_names: list[str] | None = None):
        # Covers RELAX and a HOLD_SAFE that relaxes: the bridge releases the
        # group, so a later hold must be written again.
        self._written_pose = None
        return super().disable_torque(component_names)


class A3LeftArmModule(A3ArmModule):
    ik_backend = _arm_ik(A3_LEFT_ARM_MJCF)


class A3RightArmModule(A3ArmModule):
    ik_backend = _arm_ik(A3_RIGHT_ARM_MJCF)


class A3HeadModule(_HandedOverJointMoves, ArmModule):
    """The head's yaw and pitch, moved with joint moves (``MOVE_J``).

    On the robot a joint move is driven only while a person has handed the
    robot over. It declares no Cartesian axes; the IK backend is there for the joint
    limits, which normalized values map onto.
    """

    kind: str = "head"
    execution_mode = ExecutionMode.THREAD

    yaw = A3Joint()
    pitch = A3Joint()

    ik_backend = MinkIK(
        mjcf=A3_HEAD_MJCF,
        joints=dict(zip(HEAD_JOINTS, HEAD_JOINTS)),
        frame="camera",
    )


class A3BaseConfig(AgibotBaseConfig):
    #: Address of the robot's motion computer (MDU), which a stop asks to end
    #: the robot's own motions. Without it a stop cannot end them.
    mdu_host: str | None = None


class A3BaseModule(OperatorEvents, AgibotBaseModule):
    """The A3's walking base: its planar pose in the odometry frame, commanded by twist.

    It also speaks for the whole robot about who has it: it emits
    :attr:`AgibotEvent.OPERATOR_TOOK_OVER` when the bridge stops moving the
    arms, head and base, which is not proof that a person has the remote:
    the A3 left ``MOTION`` (a person with its remote or app, or an e-stop),
    its action reports stopped for :data:`~solarian_agibot_a3.bridge.ACTION_LOST_S`,
    or it was found in ``MOTION`` without being seen entering it (at start,
    or when the reports came back). It emits
    :attr:`AgibotEvent.CONTROL_RESUMED` once a person puts it in ``MOTION``
    from a freshly reported other action (from a found-in-``MOTION`` yield,
    by taking it out of ``MOTION`` and back), or after
    :attr:`AgibotAction.RESUME_CONTROL`. :attr:`AgibotAction.HAND_OVER`
    enters app mode (``by``: ``hand_over``): the robot is left in ``MOTION``
    to its remote and app until it comes back the same ways.
    :attr:`AgibotAction.STOP_MOTION` stops it, whoever moves it. Solarian never
    changes the robot's action itself. A twist asked while the robot is not
    handed over is dropped, as is one under way when it stops being. In sim
    nobody takes over.
    """

    execution_mode = ExecutionMode.THREAD
    bridge_bus_class = A3Bus
    config_class = A3BaseConfig

    def connect(self, calibration: dict | None = None):
        super().connect(calibration)
        if (bridge := self.bridge()) is not None:
            bridge.rpc.mdu_host = self.cfg.mdu_host
            if self.cfg.mdu_host is None and not bridge.transport.read_only:
                logger.warning("A3: mdu_host is not set; a stop cannot end the robot's own arm motions or dances")

    @action_handler(AgibotAction.HAND_OVER)
    def _handle_hand_over(self, action: ModuleAction, t_now: float) -> bool:
        if (bridge := self.bridge()) is not None:
            bridge.hand_over()
        return True

    def control_step(self):
        # A twist asked before a person hands the robot over, or carried
        # over a takeover, is not walked on once they do: the base stands
        # until a SET_VELOCITY comes while it is handed over.
        bridge = self.bridge()
        if bridge is not None and not bridge.handed_over:
            if np.any(self.target_twist):
                bridge.warn_not_handed_over()
            self._halt()
            self.twist = np.zeros(3)
        super().control_step()

    x = A3BaseAxis()
    y = A3BaseAxis()
    yaw = A3BaseAxis()
