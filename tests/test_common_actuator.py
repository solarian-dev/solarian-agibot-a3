from solarian.core.data import PosData, SpeedData
from solarian.core.servo import Servo

from solarian_agibot_a3.common.actuator import AgibotBaseAxis, AgibotJoint
from solarian_agibot_a3.common.bus import AgibotBus


class ToyBus(AgibotBus):
    robot = "Toy"
    group_ids = {"arm": range(0, 2)}
    base_ids = range(2, 5)


class ToyJoint(AgibotJoint):
    bus_class = ToyBus


class ToyBaseAxis(AgibotBaseAxis):
    bus_class = ToyBus


def test_joints_are_normalized_servos_with_no_motor_calibration():
    assert issubclass(AgibotJoint, Servo)
    assert AgibotJoint.default_mode == "range_m100_100"
    assert AgibotJoint.uses_motor_calibration is False
    assert AgibotJoint.data_types() == {"pos": PosData, "speed": SpeedData}


def test_base_axes_stay_in_metres_and_radians():
    assert AgibotBaseAxis.default_mode == "raw"
    assert AgibotBaseAxis.uses_motor_calibration is False


def test_the_robot_plugin_supplies_the_bus():
    assert not hasattr(AgibotJoint, "bus_class")
    assert ToyJoint.bus_class is ToyBus
    assert ToyBaseAxis.bus_class is ToyBus


def test_a_declared_joint_takes_its_id_and_the_class_mode():
    joint = ToyJoint(id=1)
    assert joint.structural_defaults("elbow") == {"model": None, "mode": "range_m100_100", "id": 1}
    assert ToyBaseAxis(id=2).structural_defaults("x")["mode"] == "raw"
