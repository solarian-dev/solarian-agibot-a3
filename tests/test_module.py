"""The A3's arm and head modules: their joints in the SDK's order, and IK on the A3 models."""

import numpy as np
import pytest

pytest.importorskip("mink")

from solarian.core.execution import ExecutionMode
from solarian.core.ik.diagnostics import fk, orientation_error_rad

from solarian_agibot_a3 import ARM_JOINTS, HEAD_JOINTS
from solarian_agibot_a3.actuator import A3Joint
from solarian_agibot_a3.bus import joint_limits
from solarian_agibot_a3.module import A3ArmModule, A3BaseModule, A3HeadModule, A3LeftArmModule, A3RightArmModule

ARMS = [(A3LeftArmModule, range(0, 7)), (A3RightArmModule, range(7, 14))]


def joint_components(cls):
    return [name for name, component in vars(cls).items() if isinstance(component, A3Joint)]


def test_the_arm_joints_are_in_the_sdk_order():
    assert joint_components(A3ArmModule) == list(ARM_JOINTS)
    for cls, _ in ARMS:
        assert cls.ik_backend.joints == dict(zip(ARM_JOINTS, ARM_JOINTS))
        assert cls.ik_backend.frame == "flange"
        assert (cls.ik_backend.position_cost, cls.ik_backend.orientation_cost) == (1.0, 0.5)
    assert joint_components(A3HeadModule) == list(HEAD_JOINTS)
    assert A3HeadModule.kind == "head" and A3HeadModule.ik_backend.frame == "camera"


def test_every_module_runs_as_a_thread_of_the_robot_process():
    for cls in (A3LeftArmModule, A3RightArmModule, A3HeadModule, A3BaseModule):
        assert cls.execution_mode is ExecutionMode.THREAD


@pytest.mark.parametrize(("cls", "ids"), ARMS)
def test_the_ik_limits_are_the_bus_limits(cls, ids):
    limits = cls.ik_backend.build().joint_limits
    for name, ident in zip(ARM_JOINTS, ids):
        assert limits[name] == pytest.approx(joint_limits()[ident]), name


@pytest.mark.parametrize(("cls", "ids"), ARMS)
def test_ik_reaches_poses_in_the_arms_workspace(cls, ids):
    backend = cls.ik_backend.build()
    rng = np.random.default_rng(0)
    low, high = (np.array([joint_limits()[i][k] for i in ids]) for k in (0, 1))
    for _ in range(5):
        # Targets the arm reaches: the hand where some posture puts it,
        # solved from a posture up to 0.3 rad away in every joint.
        goal = rng.uniform(low + 0.3 * (high - low), high - 0.3 * (high - low))
        target = fk(backend, goal)
        q = np.clip(goal + rng.uniform(-0.3, 0.3, len(goal)), low, high)
        backend.set_q(q)
        for _ in range(300):
            q = backend.integrate(backend.solve(target, 0.02), 0.02)
            backend.set_q(q)
        reached = backend.get_pose()
        assert np.all(q >= low - 1e-6) and np.all(q <= high + 1e-6)
        assert reached[:3] == pytest.approx(target[:3], abs=5e-3)
        assert orientation_error_rad(reached, target) < 0.05


def test_the_two_hands_mirror_across_the_torso():
    left = fk(A3LeftArmModule.ik_backend.build(), np.zeros(7))
    right = fk(A3RightArmModule.ik_backend.build(), np.zeros(7))
    assert left[1] > 0.1 and right[1] < -0.1
    # The vendor's elbows differ by 0.5 mm in height.
    assert (left[0], -left[1], left[2]) == pytest.approx((right[0], right[1], right[2]), abs=2e-3)
