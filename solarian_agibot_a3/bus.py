"""
One A3 module's joints or base axes, through the robot process's bridge.

The port is ``<transport>:<module>``: ``ros2:left_arm`` on the robot,
``ros2_read_only:left_arm`` to observe it, ``fake:left_arm`` without one.
Every bus on a transport shares one :class:`~solarian_agibot_a3.bridge.A3Bridge`.
Normalized joint values map onto the joint limits of the same models the sim
and the IK use, so a pose means the same on both.
"""

from __future__ import annotations

import functools

from solarian_agibot_a3 import A3_HEAD_MJCF, A3_LEFT_ARM_MJCF, A3_RIGHT_ARM_MJCF, ARM_JOINTS, HEAD_JOINTS
from solarian_agibot_a3.bridge import BASE_IDS, GROUP_IDS, REGISTRY
from solarian_agibot_a3.common.bus import AgibotBus, mjcf_joint_limits


@functools.cache
def joint_limits() -> dict[int, tuple[float, float]]:
    """Each joint's (low, high) in radians, by actuator id, from the A3 models."""
    return mjcf_joint_limits([
        (A3_LEFT_ARM_MJCF, GROUP_IDS["left_arm"], ARM_JOINTS),
        (A3_RIGHT_ARM_MJCF, GROUP_IDS["right_arm"], ARM_JOINTS),
        (A3_HEAD_MJCF, GROUP_IDS["head"], HEAD_JOINTS),
    ])


class A3Bus(AgibotBus):
    """Actuator bus for the A3's arms, head and walking base."""

    robot = "A3"
    group_ids = GROUP_IDS
    base_ids = BASE_IDS

    def attach(self, transport_name: str):
        return REGISTRY.attach(transport_name)

    def detach(self, transport_name: str):
        REGISTRY.detach(transport_name)

    def joint_limits(self) -> dict[int, tuple[float, float]]:
        return joint_limits()
