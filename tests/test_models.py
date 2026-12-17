"""The split models put back together are the vendor's A3."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from solarian.sim import ModuleAttachment, SceneConfig
from solarian.sim.scene import compose_scene

from solarian_agibot_a3 import ASSETS, A3_BODY_MJCF, A3_HEAD_MJCF, A3_LEFT_ARM_MJCF, A3_RIGHT_ARM_MJCF
from solarian_agibot_a3 import ARM_JOINTS, HEAD_JOINTS

VENDOR_MJCF = str(ASSETS / "a3_p1d0_vendor.xml")
PARTS = {"left/": A3_LEFT_ARM_MJCF, "right/": A3_RIGHT_ARM_MJCF, "head/": A3_HEAD_MJCF}
#: The package ships on PyPI: its meshes stay well under this, bytes.
MAX_ASSETS_BYTES = 20_000_000
#: std_head_stereo_camera_joint's origin in Agibot's A3 URDF: m, on head_pitch_Link; rad about +y.
STEREO_XYZ = (0.0838768001280838, 0.0, -0.0208692532421323)
STEREO_PITCH = 0.174229626331565
#: The head camera's vertical field of view in the A3 scenes, deg, 4:3.
HEAD_CAM_FOVY = 70.0
#: How far in front of the camera site the face cover reaches, m, measured
#: along the optical axis anywhere in that view.
FACE_COVER_DEPTH = 0.027


def kinematics(model, qpos=None):
    data = mujoco.MjData(model)
    if qpos is not None:
        data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return data


@pytest.fixture(scope="module")
def composed():
    scene = SceneConfig(
        backdrop=False,
        attachments=[ModuleAttachment(module="base", mjcf=A3_BODY_MJCF, prefix="body/")]
        + [
            ModuleAttachment(module=prefix.strip("/"), mjcf=mjcf, parent_site="body/torso", child_site="mount", prefix=prefix)
            for prefix, mjcf in PARTS.items()
        ],
    )
    return compose_scene(scene)


@pytest.fixture(scope="module")
def vendor():
    if not Path(VENDOR_MJCF).is_file():
        pytest.skip("the vendor's MJCF is in the plugin's repository, not in its package")
    return mujoco.MjModel.from_xml_path(VENDOR_MJCF)


def _vendor_joint(composed_joint: str) -> str:
    prefix, name = composed_joint.split("/", 1)
    if prefix == "body":
        return name
    return f"{'head' if prefix == 'head' else prefix}_{name}_joint"


def _matched_poses(composed, vendor, rng):
    """The same random joint angles, within range, in both models; the planar base at zero."""
    ours, theirs = composed.qpos0.copy(), vendor.qpos0.copy()
    for j in range(composed.njnt):
        name = mujoco.mj_id2name(composed, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name.startswith("body/base_"):
            continue
        low, high = composed.jnt_range[j]
        angle = rng.uniform(low, high)
        ours[composed.jnt_qposadr[j]] = angle
        theirs[vendor.jnt_qposadr[vendor.joint(_vendor_joint(name)).id]] = angle
    return ours, theirs


def _relative_to_pelvis(model, data, pelvis):
    pelvis = model.body(pelvis).id
    origin, frame = data.xpos[pelvis], data.xmat[pelvis].reshape(3, 3)
    return {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body): (
            frame.T @ (data.xpos[body] - origin),
            frame.T @ data.xmat[body].reshape(3, 3),
        )
        for body in range(1, model.nbody)
    }


def test_every_vendor_joint_is_in_the_split_models_once(composed, vendor):
    ours = sorted(
        _vendor_joint(mujoco.mj_id2name(composed, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in range(composed.njnt)
        if not mujoco.mj_id2name(composed, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("body/base_")
    )
    theirs = sorted(
        mujoco.mj_id2name(vendor, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(vendor.njnt)
        if vendor.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    )
    assert ours == theirs


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_every_vendor_link_is_where_the_vendor_puts_it(composed, vendor, seed):
    ours, theirs = _matched_poses(composed, vendor, np.random.default_rng(seed))
    want = _relative_to_pelvis(vendor, kinematics(vendor, theirs), "pelvis_link")
    got = {
        name.split("/", 1)[1]: pose
        for name, pose in _relative_to_pelvis(composed, kinematics(composed, ours), "body/pelvis_link").items()
        if name and "/" in name
    }
    assert set(want) <= set(got)
    for body, (pos, rot) in want.items():
        g_pos, g_rot = got[body]
        assert np.allclose(g_pos, pos, atol=1e-5), body
        assert np.allclose(g_rot, rot, atol=1e-5), body


def test_the_robot_weighs_what_the_vendor_model_does(composed, vendor):
    assert composed.body_subtreemass[0] == pytest.approx(vendor.body_subtreemass[0], rel=1e-6)


@pytest.mark.parametrize(("prefix", "vendor_prefix", "joints"), [
    ("left/", "left_", ARM_JOINTS),
    ("right/", "right_", ARM_JOINTS),
    ("head/", "head_", HEAD_JOINTS),
])
def test_joint_limits_are_the_vendors(composed, vendor, prefix, vendor_prefix, joints):
    for joint in joints:
        ours = composed.jnt_range[composed.joint(prefix + joint).id]
        theirs = vendor.jnt_range[vendor.joint(f"{vendor_prefix}{joint}_joint").id]
        assert np.allclose(ours, theirs), joint


def test_of_the_right_arm_only_shoulder_roll_mirrors_the_left(composed):
    for joint in ARM_JOINTS:
        left = composed.jnt_range[composed.joint(f"left/{joint}").id]
        right = composed.jnt_range[composed.joint(f"right/{joint}").id]
        assert np.allclose(right, -left[::-1] if joint == "shoulder_roll" else left), joint


def test_the_arms_and_head_hold_their_pose_against_gravity(composed):
    # Gravity compensation survives composition: every arm and head body, and
    # every arm and head joint through its actuator, but not the body's.
    for b in range(composed.nbody):
        name = composed.body(b).name
        if name.startswith(tuple(PARTS)):
            assert composed.body_gravcomp[b] == 1.0, name
        elif name.startswith("body/"):
            assert composed.body_gravcomp[b] == 0.0, name
    for j in range(composed.njnt):
        name = composed.joint(j).name
        assert composed.jnt_actgravcomp[j] == name.startswith(tuple(PARTS)), name


@pytest.mark.parametrize(("mjcf", "joints", "sites"), [
    (A3_LEFT_ARM_MJCF, ARM_JOINTS, {"mount", "flange"}),
    (A3_RIGHT_ARM_MJCF, ARM_JOINTS, {"mount", "flange"}),
    (A3_HEAD_MJCF, HEAD_JOINTS, {"mount", "camera"}),
])
def test_each_part_loads_on_its_own_for_ik(mjcf, joints, sites):
    model = mujoco.MjModel.from_xml_path(mjcf)
    assert sites <= {model.site(s).name for s in range(model.nsite)}
    assert tuple(model.joint(j).name for j in range(model.njnt)) == joints
    # One position actuator per joint, named after it.
    assert tuple(model.actuator(a).name for a in range(model.nu)) == joints
    for a in range(model.nu):
        assert model.actuator_trnid[a, 0] == model.joint(model.actuator(a).name).id
        assert model.actuator_gainprm[a, 0] > 0 and model.actuator_biasprm[a, 1] < 0


def test_the_flange_is_on_the_last_wrist_link():
    for mjcf, side in ((A3_LEFT_ARM_MJCF, "left"), (A3_RIGHT_ARM_MJCF, "right")):
        model = mujoco.MjModel.from_xml_path(mjcf)
        assert model.body(model.site("flange").bodyid[0]).name == f"{side}_wrist_yaw_Link"


def test_the_body_glides_on_planar_joints_and_holds_the_rest():
    model = mujoco.MjModel.from_xml_path(A3_BODY_MJCF)
    assert model.site("torso").bodyid == model.body("torso_Link").id
    assert not any(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(model.njnt))
    assert [model.joint(j).name for j in range(3)] == ["base_x", "base_y", "base_yaw"]
    actuated = {model.actuator(a).name for a in range(model.nu)}
    assert actuated == {model.joint(j).name for j in range(model.njnt)}
    for name in ("base_x", "base_y", "base_yaw"):
        assert model.actuator(name).biastype == mujoco.mjtBias.mjBIAS_AFFINE
        assert model.actuator(name).gainprm[0] == pytest.approx(-model.actuator(name).biasprm[2])


def test_the_feet_stand_just_above_the_floor():
    model = mujoco.MjModel.from_xml_path(A3_BODY_MJCF)
    data = kinematics(model)
    mujoco.mj_forward(model, data)
    feet = [g for g in range(model.ngeom) if "foot" in (model.geom(g).name or "")]
    assert feet
    lowest = min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in feet)
    assert 0.0 < lowest < 0.02


def test_the_robot_collides_with_the_world_but_not_itself(composed):
    robot = [g for g in range(composed.ngeom) if composed.geom_contype[g] and composed.geom_bodyid[g]]
    assert robot
    floor = composed.geom("floor").id
    for g in robot:
        assert not composed.geom_contype[g] & composed.geom_conaffinity[g], composed.geom(g).name
        assert (composed.geom_contype[g] & composed.geom_conaffinity[floor]) or (
            composed.geom_contype[floor] & composed.geom_conaffinity[g]
        )


def test_the_head_camera_is_at_the_urdf_stereo_camera_frame(composed):
    head = mujoco.MjModel.from_xml_path(A3_HEAD_MJCF)
    site = head.site("camera")
    assert head.body(site.bodyid[0]).name == "head_pitch_Link"
    np.testing.assert_allclose(site.pos, STEREO_XYZ, atol=1e-6)
    axes = np.zeros(9)
    mujoco.mju_quat2Mat(axes, site.quat)
    axes = axes.reshape(3, 3)
    # MuJoCo cameras look down -z with +y up and +x right; the URDF link's
    # +x pitched down by STEREO_PITCH about +y.
    forward = np.array([np.cos(STEREO_PITCH), 0.0, -np.sin(STEREO_PITCH)])
    np.testing.assert_allclose(-axes[:, 2], forward, atol=1e-5)
    np.testing.assert_allclose(axes[:, 0], [0.0, -1.0, 0.0], atol=1e-5)
    assert axes[2, 1] > 0.98
    # Assembled, at the zero pose: forward out of the face, 10 deg down.
    data = kinematics(composed)
    torso = data.xmat[composed.body("body/torso_Link").id].reshape(3, 3)
    look = -(torso.T @ data.site_xmat[composed.site("head/camera").id].reshape(3, 3))[:, 2]
    assert look[1] == pytest.approx(0.0, abs=1e-6)
    assert np.degrees(np.arctan2(-look[2], look[0])) == pytest.approx(9.98, abs=0.05)


def test_within_the_head_camera_view_the_head_is_only_its_face_cover_up_close(composed):
    """A scene renders through the cover when its near clip plane is past FACE_COVER_DEPTH."""
    data = kinematics(composed)
    site = composed.site("head/camera").id
    origin, axes = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    tan_y = np.tan(np.radians(HEAD_CAM_FOVY / 2))
    tan_x = tan_y * 4 / 3
    seen = 0
    for g in range(composed.ngeom):
        if composed.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not composed.body(composed.geom_bodyid[g]).name.startswith("head/"):
            continue
        mesh = composed.geom_dataid[g]
        start = composed.mesh_vertadr[mesh]
        verts = composed.mesh_vert[start:start + composed.mesh_vertnum[mesh]]
        world = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        local = (world - origin) @ axes
        depth = -local[:, 2]
        inside = (depth > 0) & (np.abs(local[:, 0]) <= tan_x * depth) & (np.abs(local[:, 1]) <= tan_y * depth)
        seen += inside.sum()
        assert np.all(depth[inside] < FACE_COVER_DEPTH), composed.geom(g).name
    assert seen


def test_the_vendor_assets_are_present_and_small():
    for name in ("a3_body.xml", "a3_left_arm.xml", "a3_right_arm.xml", "a3_head.xml", "LICENSE-a3-model"):
        assert (ASSETS / name).is_file(), name
    assert "Mulan" in (ASSETS / "LICENSE-a3-model").read_text(encoding="utf-8")
    # Only the meshes some model uses ship.
    used = {
        mesh.get("file")
        for mjcf in (A3_BODY_MJCF, A3_LEFT_ARM_MJCF, A3_RIGHT_ARM_MJCF, A3_HEAD_MJCF)
        for mesh in ET.parse(mjcf).getroot().iter("mesh")
    }
    assert {p.name for p in (ASSETS / "meshes").iterdir()} == used
    assert sum(p.stat().st_size for p in ASSETS.rglob("*") if p.is_file()) < MAX_ASSETS_BYTES
