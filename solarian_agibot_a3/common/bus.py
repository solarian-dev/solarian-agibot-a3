"""
One Agibot humanoid module's joints or base axes, through the robot process's bridge.

The port is ``<transport>:<module>``: ``ros2:left_arm`` on the robot,
``fake:left_arm`` without one. Every bus on a transport shares one bridge,
which is what actually talks to the robot. Normalized joint values map onto
the joint limits of the same models the sim and the IK use, so a pose means
the same on both.

A robot plugin's bus subclasses :class:`AgibotBus` with its id layout, its
bridge registry and its joint limits.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, Iterable

import numpy as np

from solarian.core.actuator_bus import ActuatorBus
from solarian.core.calibration import MotorCalibration
from solarian.core.component import Component
from solarian.core.data import Data, PosData, SpeedData

logger = logging.getLogger(__name__)


def world_to_body(rates: np.ndarray, yaw: float) -> np.ndarray:
    """World-frame ``(x', y', yaw')`` rates as a body twist ``(vx, vy, wz)``; inverse of ``solarian_agibot.base.body_to_world``."""
    c, s = math.cos(yaw), math.sin(yaw)
    x_rate, y_rate, yaw_rate = rates
    return np.array([c * x_rate + s * y_rate, -s * x_rate + c * y_rate, yaw_rate])


def mjcf_joint_limits(
    specs: Iterable[tuple[str, Iterable[int], Iterable[str]]],
) -> dict[int, tuple[float, float]]:
    """Each joint's (low, high) in radians, by actuator id.

    ``specs`` are ``(mjcf path, actuator ids, joint names)``, the ids and names
    in the same order.
    """
    import mujoco

    limits = {}
    for mjcf, ids, names in specs:
        model = mujoco.MjModel.from_xml_path(mjcf)
        for actuator_id, name in zip(ids, names):
            low, high = model.jnt_range[model.joint(name).id]
            limits[actuator_id] = (float(low), float(high))
    return limits


class AgibotBus(ActuatorBus):
    """Actuator bus for an Agibot humanoid's joint groups and walking base.

    A subclass sets :attr:`robot`, :attr:`group_ids` and :attr:`base_ids` and
    provides :meth:`attach`, :meth:`detach` and :meth:`joint_limits`.

    The bridge :meth:`attach` returns has:

    - ``positions(group)`` / ``velocities(group)``: ``np.ndarray`` of the
      group's joints in rad and rad/s, by index within the group;
    - ``measured_at(group)``: when the group's latest state arrived, as
      ``time.monotonic()``;
    - ``odometry``: ``np.ndarray`` ``(x, y, yaw)`` in m and rad;
    - ``set_targets(group, {index: rad})``;
    - ``set_twist(forward, lateral, angular)``: a body twist in m/s and rad/s;
    - ``hold(group)`` / ``release(group)``: take the group under command from
      where it stands, or leave it to the robot's own controller.
    """

    #: The robot's name, for messages.
    robot: str
    #: Actuator ids of each joint group; a joint's index in its group is its id
    #: minus the range's start.
    group_ids: dict[str, range]
    #: Actuator ids of the base's ``x``, ``y`` and ``yaw`` axes, in that order.
    base_ids: range

    def __init__(
        self,
        port: str,
        components: Dict[str, Component],
        calibration: Dict[str, MotorCalibration] | None = None,
    ):
        super().__init__(port, components, calibration)
        self.transport_name = port.split(":", 1)[0]
        self._ids = {name: int(component.cfg.id) for name, component in components.items()}
        self._groups = {name: self._group_of(actuator_id) for name, actuator_id in self._ids.items()}
        self._bridge = None

    # ---- what a robot plugin provides ---------------------------------------
    def attach(self, transport_name: str):
        """The transport's shared bridge, started on first use."""
        raise NotImplementedError

    def detach(self, transport_name: str):
        """Let go of the transport's bridge; the last bus to go stops it."""
        raise NotImplementedError

    def joint_limits(self) -> dict[int, tuple[float, float]]:
        """Each joint's (low, high) in radians, by actuator id."""
        raise NotImplementedError

    def _group_of(self, actuator_id: int) -> str:
        if actuator_id in self.base_ids:
            return "base"
        for group, ids in self.group_ids.items():
            if actuator_id in ids:
                return group
        layout = ", ".join(
            f"{group} {ids.start}-{ids.stop - 1}" for group, ids in {**self.group_ids, "base": self.base_ids}.items()
        )
        raise ValueError(f"{self.robot}: no joint has id {actuator_id}; the ids are {layout}")

    @property
    def is_connected(self) -> bool:
        return self._bridge is not None

    def connect(self):
        self._bridge = self.attach(self.transport_name)
        self.enable_torque(list(self.components))

    def disconnect(self):
        if self._bridge is None:
            return
        self.disable_torque(list(self.components))
        self._bridge = None
        self.detach(self.transport_name)

    @property
    def bridge(self):
        if self._bridge is None:
            raise ConnectionError(f"{self.robot} bus on {self.port} is not connected")
        return self._bridge

    def _index(self, name: str) -> int:
        actuator_id = self._ids[name]
        group = self._groups[name]
        return actuator_id - (self.base_ids if group == "base" else self.group_ids[group]).start

    # ---- reads and writes ---------------------------------------------------
    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        bridge = self.bridge
        values: Dict[str, float] = {}
        by_group: dict[str, Any] = {}
        now = time.monotonic()
        sample_times: Dict[str, float] = {}
        measured_at: dict[str, float] = {}
        for name in component_names:
            group = self._groups[name]
            if group == "base":
                if data_type is not PosData:
                    raise ValueError(f"{self.robot} base axes report PosData only, not {data_type.__name__}")
                values[name] = float(bridge.odometry[self._index(name)])
                sample_times[name] = now
                continue
            if group not in by_group:
                # Asked before the values, so the stamp is never later than
                # the state read: a state held through a gap shows its age.
                measured_at[group] = bridge.measured_at(group)
                if data_type is PosData:
                    by_group[group] = bridge.positions(group)
                elif data_type is SpeedData:
                    by_group[group] = bridge.velocities(group)
                else:
                    raise ValueError(f"{self.robot} joints report PosData and SpeedData, not {data_type.__name__}")
            values[name] = float(by_group[group][self._index(name)])
            sample_times[name] = measured_at[group]
        self.sample_times = sample_times
        if normalize and data_type is PosData:
            return {name: self._to_norm(name, value) for name, value in values.items()}
        return values

    def write(self, values: Dict[str, Data], normalize: bool = True):
        bridge = self.bridge
        targets: dict[str, dict[int, float]] = {}
        speeds: dict[int, float] = {}
        for name, data in values.items():
            group = self._groups[name]
            if group == "base":
                if not isinstance(data, SpeedData):
                    raise ValueError(f"{self.robot} base axes take SpeedData, not {type(data).__name__}")
                speeds[self._index(name)] = float(data.value)
                continue
            if not isinstance(data, PosData):
                raise ValueError(f"{self.robot} joints take PosData, not {type(data).__name__}")
            value = self._from_norm(name, float(data.value)) if normalize else float(data.value)
            low, high = self.joint_limits()[self._ids[name]]
            targets.setdefault(group, {})[self._index(name)] = min(high, max(low, value))
        for group, group_targets in targets.items():
            bridge.set_targets(group, group_targets)
        if speeds:
            # The base writes world-frame rates of its pose; the walking controller takes a body twist.
            rates = np.array([speeds.get(i, 0.0) for i in range(3)])
            forward, lateral, angular = world_to_body(rates, float(bridge.odometry[2]))
            bridge.set_twist(float(forward), float(lateral), float(angular))

    def _mode(self, name: str) -> str:
        return self.components[name].cfg.mode

    def _to_norm(self, name: str, rad: float) -> float:
        mode = self._mode(name)
        if mode == "raw" or self._groups[name] == "base":
            return rad
        low, high = self.joint_limits()[self._ids[name]]
        fraction = (min(high, max(low, rad)) - low) / (high - low)
        return fraction * 200.0 - 100.0 if mode == "range_m100_100" else fraction * 100.0

    def _from_norm(self, name: str, value: float) -> float:
        mode = self._mode(name)
        if mode == "raw" or self._groups[name] == "base":
            return value
        low, high = self.joint_limits()[self._ids[name]]
        fraction = (value + 100.0) / 200.0 if mode == "range_m100_100" else value / 100.0
        return low + min(1.0, max(0.0, fraction)) * (high - low)

    # ---- torque: whether the bridge commands the group ----------------------
    def enable_torque(self, component_names: list[str]):
        """Take the joints' groups under command, from where they stand."""
        for group in {self._groups[name] for name in component_names} - {"base"}:
            self.bridge.hold(group)

    def disable_torque(self, component_names: list[str]):
        """Leave the joints to the robot's own controller, which keeps them standing.

        A humanoid's arm never goes limp from here: the robot holds it.
        """
        groups = {self._groups[name] for name in component_names}
        for group in groups - {"base"}:
            self.bridge.release(group)
        if "base" in groups:
            self.bridge.set_twist(0.0, 0.0, 0.0)

    # ---- nothing to calibrate -----------------------------------------------
    def is_calibrated(self) -> bool:
        return True

    def read_calibration(self) -> dict[str, MotorCalibration]:
        return {}

    def reset_calibration(self, component_names: list[str]):
        raise NotImplementedError(f"The {self.robot} reports joint angles in radians; there is nothing to calibrate.")

    def set_half_turn_homings(self, component_names: list[str]) -> Dict[str, int]:
        raise NotImplementedError(f"The {self.robot} reports joint angles in radians; there is nothing to calibrate.")

    def drive_to_encoder_center(self, component_names: list[str]) -> Dict[str, int]:
        raise NotImplementedError(f"The {self.robot} reports joint angles in radians; there is nothing to calibrate.")
