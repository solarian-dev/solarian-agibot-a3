import time

import pytest
from solarian.core.action import ModuleAction
from solarian.core.execution import ExecutionMode
from solarian_agibot.action import AgibotAction
from solarian_agibot.event import AgibotEvent

from solarian_agibot_a3.bridge import A3Bridge, REGISTRY
from solarian_agibot_a3.bus import A3Bus
from solarian_agibot_a3.module import A3BaseModule


def wait_for(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


def connected(hand_over: bool) -> A3BaseModule:
    """A base on the fake A3; with ``hand_over``, a person puts it from PD_STAND in MOTION."""
    cfg = A3BaseModule.config_class(
        frequency=50.0,
        actuators={axis: {"id": i, "port": "fake:base"} for i, axis in enumerate(("x", "y", "yaw"), 16)},
    )
    base = A3BaseModule(cfg, "base")
    base.connect()
    if hand_over:
        bridge = base.bridge()
        for action in ("PD_STAND", "MOTION"):
            bridge.transport.action = action
            wait_for(lambda: (bridge.action, bridge.can_command) == (action, action == "MOTION"))
    base.events = []
    base.emit = lambda event_type, **data: base.events.append((event_type, data))
    return base


@pytest.fixture
def base():
    base = connected(hand_over=True)
    yield base
    base.disconnect()
    assert REGISTRY._bridges == {}


def test_the_base_is_a_thread_on_the_a3_bus(base):
    assert A3BaseModule.execution_mode == ExecutionMode.THREAD
    bridge = base.bridge()
    assert isinstance(bridge, A3Bridge)
    assert isinstance(base.module_bus.component_bus_by_port["fake:base"], A3Bus)


def test_taking_the_robot_out_of_motion_and_back_is_reported_once_each(base):
    bridge = base.bridge()
    robot = bridge.transport
    base.control_step()
    assert base.events == []

    robot.action = "PD_STAND"
    wait_for(lambda: bridge.operator is not None)
    base.control_step()
    base.control_step()
    assert base.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "action"})]

    robot.action = "MOTION"
    wait_for(lambda: bridge.operator is None)
    base.control_step()
    base.control_step()
    assert base.events[1:] == [(AgibotEvent.CONTROL_RESUMED, {})]


def test_resume_control_reaches_the_bridge(base):
    bridge = base.bridge()
    bridge.transport.action = "DAMPING"
    wait_for(lambda: bridge.operator is not None)
    base.control_step()

    handled = base._dispatch_action(ModuleAction(action_type=AgibotAction.RESUME_CONTROL), time.monotonic())
    base.control_step()

    assert handled is True
    assert bridge.operator is None
    assert base.events[-1] == (AgibotEvent.CONTROL_RESUMED, {})
    assert bridge.transport.velocities == [] or all(v == (0.0, 0.0, 0.0) for v in bridge.transport.velocities)


def test_hand_over_enters_app_mode_and_is_reported(base):
    bridge = base.bridge()

    handled = base._dispatch_action(ModuleAction(action_type=AgibotAction.HAND_OVER), time.monotonic())
    base.control_step()

    assert handled is True
    assert bridge.operator == "hand_over" and bridge.transport.action == "MOTION"
    assert base.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "hand_over"})]


def test_a_base_started_with_the_robot_in_motion_reports_a_takeover_until_resumed():
    base = connected(hand_over=False)
    try:
        bridge = base.bridge()
        wait_for(lambda: bridge.operator is not None)
        base.control_step()
        assert base.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "action"})]

        base._dispatch_action(ModuleAction(action_type=AgibotAction.RESUME_CONTROL), time.monotonic())
        wait_for(lambda: bridge.can_command)
        base.control_step()
        assert base.events[1:] == [(AgibotEvent.CONTROL_RESUMED, {})]
    finally:
        base.disconnect()
    assert REGISTRY._bridges == {}


def test_the_motion_computers_address_reaches_the_calls_a_stop_makes():
    cfg = A3BaseModule.config_class(
        frequency=50.0,
        mdu_host="192.0.2.12",
        actuators={axis: {"id": i, "port": "fake:base"} for i, axis in enumerate(("x", "y", "yaw"), 16)},
    )
    base = A3BaseModule(cfg, "base")
    base.connect()
    try:
        assert base.bridge().rpc.mdu_host == "192.0.2.12"
    finally:
        base.disconnect()
