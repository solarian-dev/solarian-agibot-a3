import logging
import time

import pytest

from solarian.core.action import ModuleAction
from solarian.core.data import PosData, SpeedData
from solarian.core.servo import Servo
from solarian_agibot.action import AgibotAction
from solarian_agibot.base import AgibotBaseConfig, AgibotBaseModule
from solarian_agibot.event import AgibotEvent
from solarian_agibot_a3.common.operator import OperatorEvents, OperatorWatch


# ---- OperatorWatch ------------------------------------------------------------
def test_yielding_and_taking_back_change_state_once(caplog):
    watch = OperatorWatch("A3", "MOTION")

    with caplog.at_level(logging.INFO):
        assert watch.yield_to("rc", "rc took walking")
        assert not watch.yield_to("app_proxy", "app_proxy took walking")
    assert watch.operator == "rc", "the first operator is kept"
    [warning] = caplog.records
    assert warning.levelno == logging.WARNING
    assert warning.getMessage() == (
        "A3: rc took walking; Solarian stops moving the robot until a person puts it in MOTION, "
        "or AgibotAction.RESUME_CONTROL is sent to the base module."
    )

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert watch.take_back("resumed")
        assert not watch.take_back("resumed")
    assert watch.operator is None
    assert [r.getMessage() for r in caplog.records] == ["A3: resumed; Solarian has the robot again"]



def test_the_yield_warning_says_what_hands_the_robot_back(caplog):
    watch = OperatorWatch("A3", "MOTION")
    with caplog.at_level(logging.INFO):
        assert watch.yield_to("action", "found in MOTION", back="a person takes it out of MOTION and back")
    assert caplog.records[0].getMessage() == (
        "A3: found in MOTION; Solarian stops moving the robot until a person takes it out of MOTION and back, "
        "or AgibotAction.RESUME_CONTROL is sent to the base module."
    )

def test_taking_back_a_robot_nobody_took_does_nothing(caplog):
    watch = OperatorWatch("A3", "MOTION")
    with caplog.at_level(logging.INFO):
        assert not watch.take_back("put in MOTION")
    assert caplog.records == []


# ---- OperatorEvents -----------------------------------------------------------
class AxisBus:
    """The base's axes: records nothing, reports yaw 0."""

    def __init__(self):
        self.component_bus_by_port: dict = {}

    def write(self, values, normalize=True):
        pass

    def read(self, data_type, names, normalize=True):
        return dict.fromkeys(names, 0.0)

    def configure(self, params, names):
        pass

    def disconnect(self):
        pass


class RobotBus:
    def __init__(self, bridge, is_connected=True):
        self.bridge = bridge
        self.is_connected = is_connected


class OtherBus:
    """A bus of another kind, as in sim."""

    def __init__(self, bridge):
        self.bridge = bridge
        self.is_connected = True


class Bridge:
    def __init__(self):
        self.operator: str | None = None
        self.resumed = 0

    def resume(self):
        self.resumed += 1
        self.operator = None


class Axis(Servo):
    bus_class = AxisBus
    default_mode = "raw"
    uses_motor_calibration = False

    pos = PosData()
    speed = SpeedData()


class Base(OperatorEvents, AgibotBaseModule):
    bridge_bus_class = RobotBus

    x = Axis()
    y = Axis()
    yaw = Axis()


@pytest.fixture
def base():
    cfg = AgibotBaseConfig(
        frequency=100.0,
        actuators={axis: {"id": i, "port": "/dev/null"} for i, axis in enumerate(("x", "y", "yaw"), 16)},
    )
    base = Base(cfg, "base")
    base.module_bus = AxisBus()
    base.is_connected = True
    base.events = []
    base.emit = lambda event_type, **data: base.events.append((event_type, data))
    return base


def connect(base, bus) -> None:
    base.module_bus.component_bus_by_port["robot"] = bus


def resume(base):
    return base._dispatch_action(ModuleAction(action_type=AgibotAction.RESUME_CONTROL), time.monotonic())


def test_a_takeover_and_the_resume_are_each_reported_once(base):
    bridge = Bridge()
    connect(base, RobotBus(bridge))
    assert base.reported_operator is None

    base.control_step()
    bridge.operator = "rc"
    base.control_step()
    base.control_step()
    assert base.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "rc"})]

    assert resume(base) is True
    base.control_step()
    base.control_step()

    assert bridge.resumed == 1
    assert base.events[1:] == [(AgibotEvent.CONTROL_RESUMED, {})]


def test_the_base_still_drives_its_axes(base, monkeypatch):
    steps = []
    monkeypatch.setattr(AgibotBaseModule, "control_step", lambda self: steps.append(self))
    connect(base, RobotBus(Bridge()))
    base.control_step()
    assert steps == [base]


def test_the_mixins_handler_is_registered(base):
    assert base.action_handlers[int(AgibotAction.RESUME_CONTROL)] == "_handle_resume_control"
    assert int(AgibotAction.SET_VELOCITY) in base.action_handlers


@pytest.mark.parametrize("bus", [None, OtherBus(Bridge()), RobotBus(Bridge(), is_connected=False)])
def test_without_the_robots_bridge_nothing_is_reported(base, bus):
    """In sim the axes are on another bus, and nobody takes over."""
    if bus is not None:
        bus.bridge.operator = "rc"
        connect(base, bus)

    base.control_step()
    assert resume(base) is True

    assert base.bridge() is None
    assert base.events == []
