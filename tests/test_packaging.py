"""The package metadata points at classes that exist, and ships its configs."""

import importlib
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
TEMPLATES = ROOT / "solarian_agibot_a3" / "templates"

ENTRY_POINTS = [
    (group, name, target)
    for group, entries in PYPROJECT["project"]["entry-points"].items()
    for name, target in entries.items()
]


def test_entry_points_are_the_shared_spec():
    assert sorted(ENTRY_POINTS) == sorted([
        ("solarian.actuators", "agibot-a3", "solarian_agibot_a3.actuator:A3Joint"),
        ("solarian.actuator_buses", "agibot-a3", "solarian_agibot_a3.bus:A3Bus"),
        ("solarian.modules", "agibot-a3-left-arm", "solarian_agibot_a3.module:A3LeftArmModule"),
        ("solarian.modules", "agibot-a3-right-arm", "solarian_agibot_a3.module:A3RightArmModule"),
        ("solarian.modules", "agibot-a3-head", "solarian_agibot_a3.module:A3HeadModule"),
        ("solarian.modules", "agibot-a3-base", "solarian_agibot_a3.module:A3BaseModule"),
        ("solarian.modules", "agibot-a3-camera", "solarian_agibot_a3.camera:A3CameraModule"),
        ("solarian.voice_backends", "agibot-a3", "solarian_agibot_a3.voice:A3AudioBackend"),
    ])


@pytest.mark.parametrize("group,name,target", ENTRY_POINTS)
def test_entry_point_resolves_to_the_named_class(group, name, target):
    module_name, class_name = target.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    assert isinstance(cls, type)
    assert cls.__name__ == class_name


def test_dependencies_carry_no_protobuf():
    deps = PYPROJECT["project"]["dependencies"]
    assert not any("protobuf" in dep for dep in deps)
    assert any(dep.startswith("solarian-agibot>=") for dep in deps)
    assert any(dep.startswith("solarian-move>=") for dep in deps), "the seeded gesture.yaml is for its GestureSkill"


def test_templates_and_agent_files_are_package_data():
    patterns = PYPROJECT["tool"]["setuptools"]["package-data"]["solarian_agibot_a3"]
    package = ROOT / "solarian_agibot_a3"
    for path in [*TEMPLATES.rglob("*.yaml"), package / "agent" / "AGENTS.md"]:
        rel = path.relative_to(package)
        assert any(rel.match(pattern) for pattern in patterns), rel


def test_only_the_runtime_models_ship():
    patterns = PYPROJECT["tool"]["setuptools"]["package-data"]["solarian_agibot_a3"]
    package = ROOT / "solarian_agibot_a3"
    shipped = {
        path.relative_to(package).as_posix()
        for path in (package / "assets").rglob("*")
        if path.is_file() and any(path.relative_to(package).match(pattern) for pattern in patterns)
    }
    meshes = {f"assets/meshes/{path.name}" for path in (package / "assets" / "meshes").iterdir()}
    assert meshes and all(name.endswith(".STL") for name in meshes)
    assert shipped == meshes | {
        "assets/a3_body.xml", "assets/a3_left_arm.xml", "assets/a3_right_arm.xml", "assets/a3_head.xml",
        "assets/LICENSE-a3-model",
    }


def test_the_module_and_skill_templates_ship():
    assert sorted(p.relative_to(TEMPLATES).as_posix() for p in TEMPLATES.rglob("*.yaml")) == [
        *(f"modules/{name}.yaml" for name in (
            "base", "head", "head_camera", "left_arm", "left_fisheye_camera", "right_arm", "right_fisheye_camera",
        )),
        *(f"skills/{name}.yaml" for name in ("gesture", "move")),
    ]


def load_template(name, deployment):
    # As Solarian loads a module config: the deployment merged in at its root.
    cfg = OmegaConf.load(TEMPLATES / "modules" / f"{name}.yaml")
    return OmegaConf.to_container(OmegaConf.merge({"deployment": deployment}, cfg), resolve=True)


@pytest.mark.parametrize(("name", "ids", "prefix"), [
    ("left_arm", range(0, 7), "left/"),
    ("right_arm", range(7, 14), "right/"),
    ("head", range(14, 16), "head/"),
])
def test_joint_templates_name_the_sdk_ids_and_the_sim_joints_and_read_only_by_default(name, ids, prefix):
    from solarian_agibot_a3 import ARM_JOINTS, HEAD_JOINTS

    cfg = load_template(name, {})
    joints = HEAD_JOINTS if name == "head" else ARM_JOINTS
    assert list(cfg["actuators"]) == list(joints)
    assert [joint["id"] for joint in cfg["actuators"].values()] == list(ids)
    assert [joint["sim_joint"] for joint in cfg["actuators"].values()] == [prefix + j for j in joints]
    assert {joint["port"] for joint in cfg["actuators"].values()} == {f"ros2_read_only:{name}"}
    assert load_template(name, {"a3_transport": "fake"})["actuator_port"] == f"fake:{name}"
    assert cfg["max_joint_speed"] <= 1.0 and cfg["frequency"] <= 50


@pytest.mark.parametrize(("name", "camera", "source", "size", "enabled"), [
    # Only the cheapest is on: one camera for the agent, at its topic's size.
    ("head_camera", "head_front_left_fisheye_camera", "nv12", (608, 416), True),
    ("left_fisheye_camera", "head_front_left_fisheye_camera", "image", (640, 480), False),
    ("right_fisheye_camera", "head_front_right_fisheye_camera", "image", (640, 480), False),
])
def test_the_camera_templates_read_read_only_render_head_cam_in_sim_and_only_one_is_on(
    name, camera, source, size, enabled
):
    from solarian_agibot_a3.camera import A3CameraConfig

    cfg = load_template(name, {})
    sensor = cfg["sensors"]["camera"]
    assert sensor["port"] == f"ros2_read_only:{camera}"
    assert (sensor["source"], sensor.get("eye"), cfg["enabled"]) == (source, None, enabled)
    assert (sensor["width"], sensor["height"]) == size
    assert sensor["sim"]["camera"] == "head_cam"
    parsed = A3CameraConfig.model_validate(cfg).sensors["camera"]
    assert (parsed.source, parsed.eye, parsed.report_every_s) == (source, None, 0)
    assert load_template(name, {"a3_transport": "fake", f"camera_port_{name}": "x"})["sensors"]["camera"]["port"] == "fake:x"


def test_base_template_defaults_to_the_read_only_transport():
    cfg = load_template("base", {})
    assert cfg["actuator_port"] == "ros2_read_only:base"
    assert {name: axis["port"] for name, axis in cfg["actuators"].items()} == {
        "x": "ros2_read_only:base", "y": "ros2_read_only:base", "yaw": "ros2_read_only:base",
    }
    assert [axis["id"] for axis in cfg["actuators"].values()] == [16, 17, 18]


def test_base_template_follows_the_deployment_transport():
    assert load_template("base", {"a3_transport": "fake"})["actuators"]["x"]["port"] == "fake:base"


def test_base_template_limits_stay_conservative():
    cfg = load_template("base", {})
    speeds = (cfg["max_forward_speed"], cfg["max_lateral_speed"], cfg["max_angular_speed"])
    assert speeds == (0.2, 0.1, 0.3)
