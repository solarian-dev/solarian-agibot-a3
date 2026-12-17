"""
solarian-agibot-a3

Agibot A3 humanoid for Solarian: arms, head, camera and walking base modules,
their MuJoCo models, and the bridge that drives the real robot through its
ROS 2 SDK, from its HDU.
"""

from pathlib import Path

__version__ = "0.1.0"

ASSETS = Path(__file__).resolve().parent / "assets"
#: Pelvis, legs, waist and torso on planar base joints; ``torso`` site.
A3_BODY_MJCF = str(ASSETS / "a3_body.xml")
#: One arm in the torso frame; ``mount`` and ``flange`` sites.
A3_LEFT_ARM_MJCF = str(ASSETS / "a3_left_arm.xml")
A3_RIGHT_ARM_MJCF = str(ASSETS / "a3_right_arm.xml")
#: The head in the torso frame; ``mount`` and ``camera`` sites.
A3_HEAD_MJCF = str(ASSETS / "a3_head.xml")

#: Arm joints from the shoulder out, in the SDK's array order. The wrist order
#: differs from the X2's.
ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
HEAD_JOINTS = ("yaw", "pitch")

#: The joint names in ``/motion/control/arm_joint_{state,command}``, left arm
#: first. Observed on the robot: ``arm_joint_state`` names exactly these, in
#: this order.
ARM_SDK_NAMES = tuple(f"{side}_{joint}_joint" for side in ("left", "right") for joint in ARM_JOINTS)
#: The joint names in ``/motion/control/neck_joint_{state,command}``, as
#: observed in ``neck_joint_state`` on the robot.
NECK_SDK_NAMES = ("head_yaw_joint", "head_pitch_joint")
