import math
import time
import types

import numpy as np
import pytest
from solarian.core.data import PosData, SpeedData

from solarian_agibot.base import body_to_world
from solarian_agibot_a3.common.bus import AgibotBus, mjcf_joint_limits, world_to_body

LIMITS = {0: (-1.0, 2.0), 1: (0.0, 2.5), 2: (-0.5, 0.5)}

MJCF = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="upper">
      <joint name="shoulder" type="hinge" range="-1 2"/>
      <geom type="sphere" size="0.05"/>
      <body name="lower">
        <joint name="elbow" type="hinge" range="0 2.5"/>
        <geom type="sphere" size="0.05"/>
      </body>
    </body>
    <body name="head">
      <joint name="yaw" type="hinge" range="-0.5 0.5"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
</mujoco>
"""


class FakeBridge:
    """Keeps targets, the twist and held groups; reports positions and odometry the test sets."""

    def __init__(self):
        self.joint_positions = {"arm": np.zeros(2), "head": np.zeros(1)}
        self.joint_velocities = {"arm": np.zeros(2), "head": np.zeros(1)}
        self.odometry = np.zeros(3)
        self.arrived_at = time.monotonic()
        self.targets: dict[str, dict[int, float]] = {}
        self.twist = (0.0, 0.0, 0.0)
        self.held: set[str] = set()

    def positions(self, group):
        return self.joint_positions[group]

    def velocities(self, group):
        return self.joint_velocities[group]

    def measured_at(self, group):
        return self.arrived_at

    def set_targets(self, group, targets):
        self.targets.setdefault(group, {}).update(targets)

    def set_twist(self, forward, lateral, angular):
        self.twist = (forward, lateral, angular)

    def hold(self, group):
        self.held.add(group)

    def release(self, group):
        self.held.discard(group)


class ToyBus(AgibotBus):
    robot = "Toy"
    group_ids = {"arm": range(0, 2), "head": range(2, 3)}
    base_ids = range(3, 6)
    bridges: dict[str, FakeBridge] = {}

    def attach(self, transport_name):
        return self.bridges.setdefault(transport_name, FakeBridge())

    def detach(self, transport_name):
        self.bridges.pop(transport_name, None)

    def joint_limits(self):
        return LIMITS


def component(actuator_id, mode="range_m100_100"):
    return types.SimpleNamespace(cfg=types.SimpleNamespace(id=actuator_id, mode=mode))


@pytest.fixture
def buses():
    arm = ToyBus("fake:arm", {"shoulder": component(0), "elbow": component(1)})
    head = ToyBus("fake:head", {"yaw": component(2, "range_0_100")})
    base = ToyBus("fake:base", {name: component(3 + i, "raw") for i, name in enumerate(("x", "y", "yaw"))})
    for bus in (arm, head, base):
        bus.connect()
    yield arm, head, base
    for bus in (arm, head, base):
        bus.disconnect()
    assert ToyBus.bridges == {}


def test_world_to_body_inverts_body_to_world():
    rng = np.random.default_rng(0)
    for yaw in rng.uniform(-math.pi, math.pi, 20):
        twist = rng.uniform(-1.0, 1.0, 3)
        assert world_to_body(body_to_world(twist, yaw), yaw) == pytest.approx(twist)


def test_buses_on_one_transport_share_one_bridge(buses):
    arm, head, base = buses
    assert arm.bridge is head.bridge is base.bridge


def test_connecting_holds_the_joint_groups(buses):
    arm, _, _ = buses
    assert arm.bridge.held == {"arm", "head"}


def test_normalized_values_map_onto_the_joint_limits(buses):
    arm, head, _ = buses

    arm.write({"elbow": PosData(value=100.0)})
    assert arm.bridge.targets["arm"][1] == pytest.approx(2.5)
    arm.write({"elbow": PosData(value=-100.0)})
    assert arm.bridge.targets["arm"][1] == pytest.approx(0.0)
    head.write({"yaw": PosData(value=75.0)})
    assert head.bridge.targets["head"][0] == pytest.approx(0.25)


def test_normalized_writes_past_the_range_stop_at_the_limit(buses):
    arm, _, _ = buses
    arm.write({"shoulder": PosData(value=150.0)})
    assert arm.bridge.targets["arm"][0] == pytest.approx(2.0)


def test_raw_writes_are_radians_clamped_to_the_limits(buses):
    arm, _, _ = buses
    arm.write({"shoulder": PosData(value=3.0)}, normalize=False)
    assert arm.bridge.targets["arm"][0] == pytest.approx(2.0)
    arm.write({"shoulder": PosData(value=0.5)}, normalize=False)
    assert arm.bridge.targets["arm"][0] == pytest.approx(0.5)


def test_normalization_round_trips(buses):
    arm, head, _ = buses
    for value in (-100.0, -37.5, 0.0, 12.0, 100.0):
        assert arm._to_norm("shoulder", arm._from_norm("shoulder", value)) == pytest.approx(value)
    for value in (0.0, 40.0, 100.0):
        assert head._to_norm("yaw", head._from_norm("yaw", value)) == pytest.approx(value)


def test_reads_normalize_the_measured_angles(buses):
    arm, head, _ = buses
    arm.bridge.joint_positions["arm"][:] = [0.5, 1.25]
    arm.bridge.joint_velocities["arm"][:] = [0.1, -0.2]

    assert arm.read(PosData, ["shoulder", "elbow"]) == pytest.approx({"shoulder": 0.0, "elbow": 0.0})
    assert arm.read(PosData, ["elbow"], normalize=False) == pytest.approx({"elbow": 1.25})
    assert arm.read(SpeedData, ["shoulder", "elbow"]) == pytest.approx({"shoulder": 0.1, "elbow": -0.2})
    assert head.read(PosData, ["yaw"]) == pytest.approx({"yaw": 50.0})
    assert set(arm.sample_times) == {"shoulder", "elbow"}


def test_joints_are_stamped_with_when_their_state_arrived(buses):
    arm, _, base = buses
    arm.bridge.arrived_at = time.monotonic() - 1.5
    arm.read(PosData, ["shoulder", "elbow"])
    assert arm.sample_times == {"shoulder": arm.bridge.arrived_at, "elbow": arm.bridge.arrived_at}
    before = time.monotonic()
    base.read(PosData, ["x"])
    assert base.sample_times["x"] >= before


def test_the_base_reads_its_pose_from_odometry(buses):
    _, _, base = buses
    base.bridge.odometry = np.array([1.0, -2.0, 0.3])
    assert base.read(PosData, ["x", "y", "yaw"]) == pytest.approx({"x": 1.0, "y": -2.0, "yaw": 0.3})
    with pytest.raises(ValueError, match="Toy base axes report PosData only"):
        base.read(SpeedData, ["x"])


def test_the_base_turns_world_rates_into_a_body_twist(buses):
    _, _, base = buses
    base.bridge.odometry = np.array([0.0, 0.0, math.pi / 2])

    base.write({"x": SpeedData(value=0.0), "y": SpeedData(value=0.2), "yaw": SpeedData(value=0.1)})

    assert base.bridge.twist == pytest.approx((0.2, 0.0, 0.1))


def test_writes_check_the_data_type(buses):
    arm, _, base = buses
    with pytest.raises(ValueError, match="Toy joints take PosData, not SpeedData"):
        arm.write({"elbow": SpeedData(value=0.1)})
    with pytest.raises(ValueError, match="Toy base axes take SpeedData, not PosData"):
        base.write({"x": PosData(value=0.1)})


def test_disabling_torque_releases_the_group_and_stops_the_base(buses):
    arm, _, base = buses
    base.write({"x": SpeedData(value=0.2), "y": SpeedData(value=0.0), "yaw": SpeedData(value=0.0)})

    arm.disable_torque(["elbow"])
    base.disable_torque(["x"])

    assert "arm" not in arm.bridge.held
    assert base.bridge.twist == (0.0, 0.0, 0.0)
    arm.enable_torque(["shoulder"])
    assert "arm" in arm.bridge.held


def test_an_unknown_id_names_the_robots_layout():
    with pytest.raises(ValueError, match=r"Toy: no joint has id 9; the ids are arm 0-1, head 2-2, base 3-5"):
        ToyBus("fake:arm", {"wrist": component(9)})


def test_an_unconnected_bus_refuses_io():
    bus = ToyBus("fake:arm", {"elbow": component(1)})
    assert not bus.is_connected
    with pytest.raises(ConnectionError, match="Toy bus on fake:arm is not connected"):
        bus.read(PosData, ["elbow"])
    bus.disconnect()


def test_the_hooks_are_the_subclass_s_to_provide():
    class Bare(AgibotBus):
        robot = "Bare"
        group_ids = {"arm": range(0, 2)}
        base_ids = range(2, 5)

    bus = Bare("fake:arm", {"elbow": component(1)})
    with pytest.raises(NotImplementedError):
        bus.connect()
    with pytest.raises(NotImplementedError):
        bus.joint_limits()


def test_there_is_nothing_to_calibrate(buses):
    arm, _, _ = buses
    assert arm.is_calibrated()
    assert arm.read_calibration() == {}
    for method in (arm.reset_calibration, arm.set_half_turn_homings, arm.drive_to_encoder_center):
        with pytest.raises(NotImplementedError, match="The Toy reports joint angles in radians; there is nothing to calibrate"):
            method(["elbow"])


def test_mjcf_joint_limits_reads_the_ranges_by_actuator_id(tmp_path):
    pytest.importorskip("mujoco")
    mjcf = tmp_path / "toy.xml"
    mjcf.write_text(MJCF)

    limits = mjcf_joint_limits([(str(mjcf), range(0, 2), ("shoulder", "elbow")), (str(mjcf), [2], ["yaw"])])

    assert limits.keys() == LIMITS.keys()
    for actuator_id, (low, high) in LIMITS.items():
        assert limits[actuator_id] == pytest.approx((low, high))

