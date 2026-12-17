"""Split Agibot's A3 MJCF into the per-module models the scene attaches.

    python tools/build_models.py /path/to/A3-A3U-robot-model/a3_p1d0

Reads ``mjcf/a3_p1d0.xml`` from Agibot's model repository
(https://github.com/AgibotTech/A3-A3U-robot-model, Mulan PSL v2) and writes,
into ``solarian_agibot_a3/assets/``:

``a3_body.xml``
    Pelvis, legs, waist and torso. The free joint becomes planar joints on the
    pelvis (``base_x``, ``base_y``, ``base_yaw``) driven by velocity actuators,
    so the sim walks by gliding: balance and footsteps are the real robot's
    controller's job, not the model's. Legs and waist hold their zero pose with
    position actuators (the vendor drives every joint with torque motors), and
    the feet clear the floor. A ``torso`` site marks the torso link's origin,
    which the arms and head mate to.
``a3_left_arm.xml`` / ``a3_right_arm.xml``
    One arm's subtree in the torso frame, so IK poses are torso-frame (x
    forward, y left, z up). A ``mount`` site at the origin mates with
    ``torso``; a ``flange`` site sits on the wrist yaw link, the A3's last.
``a3_head.xml``
    The head, the same way, with a ``camera`` site at the head's stereo camera
    frame (``std_head_stereo_camera_Link`` in Agibot's URDF), turned to
    MuJoCo's camera convention (-z forward, +y up).

In the arm and head models, joints lose their side prefix and ``_joint``
suffix (``left_shoulder_pitch_joint`` is ``shoulder_pitch`` in the left arm's
model), so both arms share component names; the scene's attach prefix tells
them apart. Each of their joints has a position actuator of the same name,
which is what ``sim_joint`` addresses. The body keeps the vendor's joint
names, and its ``base_x``, ``base_y`` and ``base_yaw`` have velocity
actuators. The arms and head are gravity compensated through their
actuators, so they hold the pose they are commanded, as the robot's
controller does.

Robot geoms collide with the world but not with each other: the vendor
collision meshes overlap at the zero pose.

Copies the meshes the models use into ``assets/meshes/``, the vendor file to
``assets/a3_p1d0_vendor.xml`` for the equivalence test (without its terrain
include, and declaring only the meshes it uses), and the model's license to
``assets/LICENSE-a3-model``.
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "solarian_agibot_a3" / "assets"
VENDOR_FILE = Path("mjcf") / "a3_p1d0.xml"
VENDOR_COMMIT = "4a7d69bd"

#: Clearance between the lowest foot geom and the floor, m.
FOOT_CLEARANCE = 0.01
#: Position actuator stiffness per N m of the joint's effort limit, and the
#: damping per unit stiffness (s).
KP_PER_NM = 5.0
KV_PER_KP = 0.05
#: Planar base velocity actuator gains: N per m/s, N m per rad/s.
BASE_KV_LINEAR = 4000.0
BASE_KV_ANGULAR = 400.0

PELVIS = "pelvis_link"
TORSO = "torso_Link"
ARM_ROOTS = {"left": "left_shoulder_pitch_Link", "right": "right_shoulder_pitch_Link"}
HEAD_ROOT = "head_yaw_Link"
#: The stereo camera's mesh, placed at the URDF's std_head_stereo_camera_Link:
#: on head_pitch_Link at xyz (0.0839, 0, -0.0209) m, pitched 0.1742 rad down.
#: The MJCF's head_pitch_Link body has the URDF link's frame (same origin
#: offset, no rotation), so the geom's pos/quat are that joint's origin.
#: ASSUMPTION: the link's +x is the optical axis. The URDF has no lens or
#: per-eye frame; the head camera Solarian reads is the left eye, which sits
#: about half the stereo baseline to +y of this frame.
STEREO_MESH = "std_head_stereo_camera_Link"

LICENSE_HEADER = f"""\
This license covers the A3 robot model (the MJCF files and the meshes under
meshes/) in this folder. They are Agibot's, from
https://github.com/AgibotTech/A3-A3U-robot-model at commit {VENDOR_COMMIT}; the
per-module models are split from its a3_p1d0 model by tools/build_models.py.

"""


def fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def short_joint_name(name: str, strip: str) -> str:
    name = name.removesuffix("_joint")
    return name.removeprefix(strip)


def mesh_names(element: ET.Element) -> set[str]:
    return {geom.get("mesh") for geom in element.iter("geom") if geom.get("mesh")}


def model_skeleton(source: ET.Element, model: str, meshes: set[str]) -> ET.Element:
    """A new ``<mujoco>`` with the vendor's compiler and defaults and only ``meshes``."""
    root = ET.Element("mujoco", model=model)
    compiler = copy.deepcopy(source.find("compiler"))
    compiler.set("meshdir", "meshes/")
    root.append(compiler)
    root.append(copy.deepcopy(source.find("option")))
    default = copy.deepcopy(source.find("default"))
    collision = default.find("default[@class='collision']/geom")
    collision.set("contype", "2")
    collision.set("conaffinity", "1")
    root.append(default)
    asset = ET.SubElement(root, "asset")
    for mesh in source.find("asset").findall("mesh"):
        if mesh.get("name") in meshes:
            asset.append(copy.deepcopy(mesh))
    return root


def effort_limits(source: ET.Element) -> dict[str, float]:
    return {
        joint.get("name"): float(joint.get("actuatorfrcrange").split()[1])
        for joint in source.iter("joint")
        if joint.get("actuatorfrcrange")
    }


def add_position_actuators(root: ET.Element, joints: list[tuple[str, float]]) -> None:
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    for name, effort in joints:
        kp = KP_PER_NM * effort
        ET.SubElement(
            actuator,
            "position",
            name=name,
            joint=name,
            kp=f"{kp:g}",
            kv=f"{KV_PER_KP * kp:g}",
            forcerange=f"{-effort:g} {effort:g}",
            inheritrange="1",
        )


def rename_joints(subtree: ET.Element, strip: str, efforts: dict[str, float]) -> list[tuple[str, float]]:
    """Shorten every joint name under ``subtree``; ``(new name, effort)`` in tree order."""
    renamed = []
    for joint in subtree.iter("joint"):
        old = joint.get("name")
        new = short_joint_name(old, strip)
        joint.set("name", new)
        renamed.append((new, efforts[old]))
    return renamed


def camera_site(head_pitch: ET.Element) -> ET.Element:
    """The ``camera`` site: the stereo camera's frame, turned to MuJoCo's camera convention.

    The face cover is 20-26 mm in front of this frame within a 70 deg view, so
    a scene renders through it only if its near clip plane (MuJoCo's
    ``visual/map znear`` times ``statistic extent``) is farther than that.
    """
    stereo = next(g for g in head_pitch.findall("geom") if g.get("mesh") == STEREO_MESH)
    mount = np.array([float(v) for v in stereo.get("quat").split()])
    mount /= np.linalg.norm(mount)
    # Columns: camera x (right) = link -y, camera y (up) = link +z, camera z
    # (backward, since a MuJoCo camera looks down -z) = link -x.
    look = np.zeros(4)
    mujoco.mju_mat2Quat(look, np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float).flatten())
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, mount, look)
    return ET.Element("site", name="camera", pos=stereo.get("pos"), quat=fmt(quat), group="5")


def write(root: ET.Element, name: str) -> Path:
    ET.indent(root, space="  ")
    path = ASSETS / name
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return path


def build_part(source, efforts, subtree_name: str, model: str, strip: str, sites) -> tuple[ET.Element, set[str]]:
    """``subtree_name``'s body moved to a model of its own, in the torso frame."""
    torso = source.find(f".//body[@name='{TORSO}']")
    subtree = copy.deepcopy(torso.find(f"body[@name='{subtree_name}']"))
    meshes = mesh_names(subtree)
    root = model_skeleton(source, model, meshes)
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "site", name="mount", pos="0 0 0", group="5")
    worldbody.append(subtree)
    joints = rename_joints(subtree, strip, efforts)
    # The real robot's controller holds arm and head poses against gravity;
    # position actuators alone sag tens of mrad at the shoulder.
    for body in subtree.iter("body"):
        body.set("gravcomp", "1")
    for joint in subtree.iter("joint"):
        joint.set("actuatorgravcomp", "true")
    for body_name, site in sites:
        subtree.find(f".//body[@name='{body_name}']").append(site)
    add_position_actuators(root, joints)
    return root, meshes


def foot_lift(path: Path) -> float:
    """How far the body model has to rise for its feet to clear the floor by ``FOOT_CLEARANCE``."""
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lowest = math.inf
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0:
            continue
        center, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
        rot = data.geom_xmat[g].reshape(3, 3)
        for corner in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            z = (data.geom_xpos[g] + rot @ (center + corner * half))[2]
            lowest = min(lowest, z)
    return FOOT_CLEARANCE - lowest


def build_body(source, efforts) -> tuple[ET.Element, set[str]]:
    body_tree = copy.deepcopy(source.find("worldbody"))
    pelvis = body_tree.find(f"body[@name='{PELVIS}']")
    torso = pelvis.find(f".//body[@name='{TORSO}']")
    for name in (*ARM_ROOTS.values(), HEAD_ROOT):
        torso.remove(torso.find(f"body[@name='{name}']"))
    ET.SubElement(torso, "site", name="torso", pos="0 0 0", group="5")
    # The vendor's viewer cameras track the free-floating robot; the scene
    # places its own.
    for camera in pelvis.findall("camera"):
        pelvis.remove(camera)

    free = pelvis.find("joint[@type='free']")
    index = list(pelvis).index(free)
    pelvis.remove(free)
    planar = [
        ET.Element("joint", name="base_x", type="slide", axis="1 0 0", damping="0", frictionloss="0"),
        ET.Element("joint", name="base_y", type="slide", axis="0 1 0", damping="0", frictionloss="0"),
        ET.Element("joint", name="base_yaw", type="hinge", axis="0 0 1", damping="0", frictionloss="0"),
    ]
    for offset, joint in enumerate(planar):
        pelvis.insert(index + offset, joint)

    meshes = mesh_names(body_tree)
    root = model_skeleton(source, "a3_body", meshes)
    root.append(body_tree)
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(actuator, "velocity", name="base_x", joint="base_x", kv=f"{BASE_KV_LINEAR:g}")
    ET.SubElement(actuator, "velocity", name="base_y", joint="base_y", kv=f"{BASE_KV_LINEAR:g}")
    ET.SubElement(actuator, "velocity", name="base_yaw", joint="base_yaw", kv=f"{BASE_KV_ANGULAR:g}")
    # ASSUMPTION: the waist stays at zero, as on the X2, where Solarian never
    # moves it; its yaw, roll and pitch are held like the legs.
    held = [
        (joint.get("name"), efforts[joint.get("name")])
        for joint in body_tree.iter("joint")
        if joint.get("name") in efforts
    ]
    add_position_actuators(root, held)
    return root, meshes


def vendor_copy(source: ET.Element) -> ET.Element:
    """The vendor model, loadable from ``assets/``: no terrain include, only the meshes some geom uses."""
    vendor = copy.deepcopy(source)
    vendor.remove(vendor.find("include"))
    vendor.find("compiler").set("meshdir", "meshes/")
    used = mesh_names(vendor.find("worldbody"))
    asset = vendor.find("asset")
    for mesh in asset.findall("mesh"):
        if mesh.get("name") not in used:
            asset.remove(mesh)
    return vendor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="the a3_p1d0 folder of Agibot's A3-A3U-robot-model")
    args = parser.parse_args()

    source = ET.parse(args.source / VENDOR_FILE).getroot()
    efforts = effort_limits(source)
    ASSETS.mkdir(parents=True, exist_ok=True)
    meshes_dir = ASSETS / "meshes"
    if meshes_dir.exists():
        shutil.rmtree(meshes_dir)
    meshes_dir.mkdir()
    for mesh in source.find("asset").findall("mesh"):
        shutil.copy2(args.source / "meshes" / mesh.get("file"), meshes_dir / mesh.get("file"))

    used: set[str] = set()
    body, meshes = build_body(source, efforts)
    used |= meshes
    body_path = write(body, "a3_body.xml")
    # The pelvis height is the vendor's plus whatever lifts the feet clear.
    pelvis = body.find(f".//body[@name='{PELVIS}']")
    pos = [float(v) for v in pelvis.get("pos").split()]
    pos[2] += foot_lift(body_path)
    pelvis.set("pos", fmt(pos))
    write(body, "a3_body.xml")

    for side, root_name in ARM_ROOTS.items():
        flange = ET.Element("site", name="flange", pos="0 0 0", group="5")
        arm, meshes = build_part(
            source, efforts, root_name, f"a3_{side}_arm", f"{side}_",
            [(f"{side}_wrist_yaw_Link", flange)],
        )
        used |= meshes
        write(arm, f"a3_{side}_arm.xml")

    camera = camera_site(source.find(".//body[@name='head_pitch_Link']"))
    head, meshes = build_part(source, efforts, HEAD_ROOT, "a3_head", "head_", [("head_pitch_Link", camera)])
    used |= meshes
    write(head, "a3_head.xml")

    # Only the meshes some model uses ship with the plugin.
    files = {m.get("file") for m in source.find("asset").findall("mesh") if m.get("name") in used}
    for path in meshes_dir.iterdir():
        if path.name not in files:
            path.unlink()
    write(vendor_copy(source), "a3_p1d0_vendor.xml")
    license_text = (args.source.parent / "LICENSE.txt").read_text(encoding="utf-8")
    (ASSETS / "LICENSE-a3-model").write_text(LICENSE_HEADER + license_text, encoding="utf-8")
    print(f"Wrote a3_body, a3_left_arm, a3_right_arm and a3_head into {ASSETS}")


if __name__ == "__main__":
    main()
