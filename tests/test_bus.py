import math
import time
import types

import numpy as np
import pytest
from solarian.core.data import PosData, SpeedData

from solarian_agibot_a3.actuator import A3BaseAxis, A3Joint
from solarian_agibot_a3.bridge import REGISTRY, A3Bridge
from solarian_agibot_a3.bridge import GROUP_IDS
from solarian_agibot_a3.bus import A3Bus, joint_limits

#: Each arm joint's (low, high) in radians, in ARM_JOINTS order, as Agibot's
#: A3 developer guide v3.3 (motion control page) rounds them.
DOCUMENTED_LEFT_ARM = (
    (-2.88, 2.88),
    (-0.087, 2.618),
    (-2.79, 2.79),
    (-0.96, 1.745),
    (-2.79, 2.79),
    (-1.62, 1.62),
    (-1.62, 1.62),
)
DOCUMENTED_RIGHT_ARM = (DOCUMENTED_LEFT_ARM[0], (-2.618, 0.087), *DOCUMENTED_LEFT_ARM[2:])
#: Yaw, pitch; same source.
DOCUMENTED_HEAD = ((-1.047, 1.047), (-0.436, 0.262))
DOCUMENTED = {
    **dict(zip(GROUP_IDS["left_arm"], DOCUMENTED_LEFT_ARM)),
    **dict(zip(GROUP_IDS["right_arm"], DOCUMENTED_RIGHT_ARM)),
    **dict(zip(GROUP_IDS["head"], DOCUMENTED_HEAD)),
}


def component(actuator_id, mode="range_m100_100"):
    return types.SimpleNamespace(cfg=types.SimpleNamespace(id=actuator_id, mode=mode))


@pytest.fixture
def buses():
    right = A3Bus("fake:right_arm", {"shoulder_roll": component(8), "elbow": component(10)})
    head = A3Bus("fake:head", {"yaw": component(14), "pitch": component(15)})
    base = A3Bus("fake:base", {name: component(16 + i, "raw") for i, name in enumerate(("x", "y", "yaw"))})
    for bus in (right, head, base):
        bus.connect()
    # A person puts the fake A3 from PD_STAND in MOTION, which hands it to Solarian.
    bridge = base.bridge
    for action in ("PD_STAND", "MOTION"):
        bridge.transport.action = action
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (bridge.action, bridge.can_command) != (action, action == "MOTION"):
            time.sleep(0.005)
    assert bridge.operator is None
    yield right, head, base
    for bus in (right, head, base):
        bus.disconnect()
    assert REGISTRY._bridges == {}


def test_the_actuators_use_the_a3_bus():
    assert A3Joint.bus_class is A3Bus and A3BaseAxis.bus_class is A3Bus
    assert A3BaseAxis.default_mode == "raw"


def test_the_limits_come_from_the_models_and_agree_with_the_documented_ranges():
    limits = joint_limits()
    assert sorted(limits) == list(range(16))
    assert all(low < high for low, high in limits.values())
    # The guide rounds to two or three decimals: 2.79253 is its 2.79.
    for ident, documented in DOCUMENTED.items():
        assert limits[ident] == pytest.approx(documented, abs=5e-3), ident
    assert A3Bus("fake:head", {"yaw": component(14)}).joint_limits() is limits


def test_of_the_right_arm_only_shoulder_roll_mirrors_the_left():
    limits = joint_limits()
    assert limits[8] == pytest.approx((-limits[1][1], -limits[1][0]))
    for i in (0, 2, 3, 4, 5, 6):
        assert limits[i] == limits[7 + i]


def test_an_unknown_id_names_the_layout():
    with pytest.raises(ValueError, match="left_arm 0-6.*head 14-15.*base 16-18"):
        A3Bus("fake:x", {"j": component(30)})


def test_buses_on_one_transport_share_one_bridge(buses):
    right, head, base = buses
    assert isinstance(right.bridge, A3Bridge)
    assert right.bridge is head.bridge is base.bridge
    assert {"right_arm", "head"} <= right.bridge._held


def test_normalized_values_map_onto_the_limits(buses):
    right, _, _ = buses
    low, high = joint_limits()[10]

    right.write({"elbow": PosData(value=100.0)})
    assert right.bridge._targets["right_arm"][3] == pytest.approx(high)
    right.write({"elbow": PosData(value=-100.0)})
    assert right.bridge._targets["right_arm"][3] == pytest.approx(low)


def test_raw_writes_are_radians_clamped_to_the_limits(buses):
    right, _, _ = buses
    right.write({"shoulder_roll": PosData(value=1.0)}, normalize=False)
    assert right.bridge._targets["right_arm"][1] == pytest.approx(joint_limits()[8][1])


def test_reads_normalize_the_measured_angles_and_round_trip(buses):
    right, head, _ = buses
    low, high = joint_limits()[10]
    right.bridge.transport.arms.positions[10] = (low + high) / 2
    head.bridge.transport.neck.positions[1] = joint_limits()[15][1]

    assert right.read(PosData, ["elbow"])["elbow"] == pytest.approx(0.0, abs=1e-6)
    assert right.read(PosData, ["elbow"], normalize=False)["elbow"] == pytest.approx((low + high) / 2)
    assert head.read(PosData, ["pitch"])["pitch"] == pytest.approx(100.0)
    for value in (-100.0, -30.0, 0.0, 55.0, 100.0):
        assert right._to_norm("elbow", right._from_norm("elbow", value)) == pytest.approx(value)


def test_the_base_turns_world_rates_into_a_body_twist(buses):
    _, _, base = buses
    base.bridge.odometry = np.array([0.0, 0.0, math.pi / 2])

    base.write({"x": SpeedData(value=0.0), "y": SpeedData(value=0.2), "yaw": SpeedData(value=0.1)})

    twist, _ = base.bridge.twist.step(0.0)
    assert tuple(twist) == pytest.approx((0.2, 0.0, 0.1))
    assert base.read(PosData, ["yaw"])["yaw"] == pytest.approx(math.pi / 2, abs=0.05)


@pytest.mark.parametrize(
    ("yaw", "axis", "body"),
    [(0.0, "x", (0.1, 0.0, 0.0)), (math.pi / 2, "y", (0.1, 0.0, 0.0)), (0.0, "y", (0.0, 0.1, 0.0))],
)
def test_a_base_write_walks_the_fake_robot_and_moves_the_reported_pose(buses, yaw, axis, body):
    from solarian_agibot_a3.common.bridge import integrate_odometry

    from solarian_agibot_a3.bridge import VELOCITY_FULL_SCALE

    _, _, base = buses
    bridge = base.bridge
    bridge.stop()
    bridge.odometry = np.array([0.0, 0.0, yaw])
    now = time.monotonic()
    bridge.step(now)

    base.write({"x": SpeedData(value=0.0), "y": SpeedData(value=0.0), "yaw": SpeedData(value=0.0), axis: SpeedData(value=0.1)})
    bridge.step(now + A3Bridge.period_s)

    assert bridge.transport.velocities[-1] == pytest.approx(tuple(np.array(body) / VELOCITY_FULL_SCALE))
    expected = integrate_odometry(np.array([0.0, 0.0, yaw]), np.array(body), A3Bridge.period_s)
    read = base.read(PosData, ["x", "y", "yaw"])
    assert (read["x"], read["y"], read["yaw"]) == pytest.approx(tuple(expected), abs=1e-9)
    assert read[axis] > 0.0
    other = "y" if axis == "x" else "x"
    assert read[other] == pytest.approx(0.0, abs=1e-9)


def test_an_arm_write_reaches_the_fake_robot_through_the_bridge_thread(buses):
    right, _, _ = buses
    right.write({"elbow": PosData(value=50.0)})
    low, high = joint_limits()[10]
    wanted = low + 0.75 * (high - low)

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if right.read(PosData, ["elbow"], normalize=False)["elbow"] == pytest.approx(wanted, abs=0.01):
            break
        time.sleep(0.01)

    sent = right.bridge.transport.arm_commands[-1]
    assert len(sent) == 14 and sent[10] == pytest.approx(wanted, abs=0.01)
    assert right.bridge.rpc.calls == [], "the A3's motion_player is on the MDU: it is never called"


def test_disabling_torque_releases_the_group_and_stops_the_base(buses):
    right, _, base = buses
    right.disable_torque(["elbow"])
    base.disable_torque(["x"])
    assert "right_arm" not in right.bridge._held
    twist, _ = base.bridge.twist.step(time.monotonic())
    assert not np.any(twist)


def test_there_is_nothing_to_calibrate(buses):
    right, _, _ = buses
    assert right.is_calibrated()
    with pytest.raises(NotImplementedError, match="A3 reports joint angles"):
        right.reset_calibration(["elbow"])


def test_a_read_rides_out_a_gap_stamped_with_its_age_and_fails_once_the_link_is_lost(buses):
    right, head, _ = buses
    robot = right.bridge.transport
    robot.state_at = time.monotonic() - 1.0
    right.read(PosData, ["shoulder_roll", "elbow"])
    head.read(SpeedData, ["yaw"])
    assert right.sample_times == {"shoulder_roll": robot.state_at, "elbow": robot.state_at}
    robot.state_at = time.monotonic() - 10.0
    with pytest.raises(ConnectionError, match="lost"):
        right.read(PosData, ["elbow"])
    robot.state_at = None
