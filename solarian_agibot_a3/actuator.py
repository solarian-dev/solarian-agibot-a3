"""The A3's joints and base axes, as Solarian actuators on the A3 bus."""

from solarian_agibot_a3.common.actuator import AgibotBaseAxis, AgibotJoint
from solarian_agibot_a3.bus import A3Bus


class A3Joint(AgibotJoint):
    """An arm or neck joint; its ``id`` is in :data:`solarian_agibot_a3.bridge.GROUP_IDS`."""

    bus_class = A3Bus


class A3BaseAxis(AgibotBaseAxis):
    """One axis of the base's planar pose (m, or rad for yaw), commanded by speed."""

    bus_class = A3Bus
