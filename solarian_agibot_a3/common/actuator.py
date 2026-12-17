"""An Agibot humanoid's joints and base axes, as Solarian actuators.

A robot plugin subclasses these with ``bus_class`` set to its
:class:`~solarian_agibot_a3.common.bus.AgibotBus` subclass.
"""

from solarian.core.data import PosData, SpeedData
from solarian.core.servo import Servo


class AgibotJoint(Servo):
    """A joint the robot's motion controller positions: an arm or head joint.

    Its ``id`` is where it sits in the robot's command arrays (see the bus's
    ``group_ids``). The robot reports radians against its own zero, so there is
    no travel to calibrate: normalized values map onto the model's joint limits.
    """

    default_mode = "range_m100_100"
    uses_motor_calibration = False

    pos = PosData()
    speed = SpeedData()


class AgibotBaseAxis(AgibotJoint):
    """One axis of the base's planar pose (m, or rad for yaw), commanded by speed."""

    default_mode = "raw"
