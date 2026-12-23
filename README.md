# solarian-agibot-a3

The [Agibot A3](https://www.agibot.com/) humanoid for the Solarian robotics
framework: its arms, head, head camera and walking base, the MuJoCo models
they attach in simulation, and the bridge that drives them on the robot
through Agibot's ROS 2 SDK.

Agibot and A3 are trademarks of their owner; this project is not affiliated
with or endorsed by Agibot.

## Status

The arm, head, camera and base modules are tested in simulation and on the
fake transport, and on the robot they have run read-only: they read its
joint states and cameras. No motion command has been tested on the robot
yet. The voice backend (`backend: agibot-a3`) has run on the robot: the
microphone capture, the echo cancelling and a live conversation.

## Installation

```bash
pip install solarian-agibot-a3
```

Or from source, next to `solarian-agibot`, `solarian-move` and `solarian-voice`:

```bash
pip install -e ../solarian-move -e ../solarian-voice -e ../solarian-agibot -e .
```

## Modules

| Module | Class | Components |
| --- | --- | --- |
| Left / right arm | `A3LeftArmModule`, `A3RightArmModule` | `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw`; IK axes `x` to `rz` in the torso frame |
| Head | `A3HeadModule` | `yaw`, `pitch` |
| Base | `A3BaseModule` | `x`, `y`, `yaw`: the planar pose in the odometry frame, commanded by a body twist |
| Head camera | `A3CameraModule` (`solarian_agibot_a3.camera`) | `camera` |

```python
from solarian.core import Robot
from solarian.sim import CameraMount, ModuleAttachment, SceneConfig
from solarian_agibot_a3 import A3_BODY_MJCF, A3_HEAD_MJCF, A3_LEFT_ARM_MJCF, A3_RIGHT_ARM_MJCF
from solarian_agibot_a3.camera import A3CameraModule
from solarian_agibot_a3.module import A3BaseModule, A3HeadModule, A3LeftArmModule, A3RightArmModule


class MyA3(Robot):
    base = A3BaseModule()
    left_arm = A3LeftArmModule()
    right_arm = A3RightArmModule()
    head = A3HeadModule()
    head_camera = A3CameraModule()

    scene = SceneConfig(
        world_mjcf="assets/sim_scene.xml",  # must set <option integrator="implicitfast"/>
        attachments=[
            ModuleAttachment(module="base", mjcf=A3_BODY_MJCF, prefix="body/"),
            ModuleAttachment(module="left_arm", mjcf=A3_LEFT_ARM_MJCF,
                             parent_site="body/torso", child_site="mount", prefix="left/"),
            ModuleAttachment(module="right_arm", mjcf=A3_RIGHT_ARM_MJCF,
                             parent_site="body/torso", child_site="mount", prefix="right/"),
            ModuleAttachment(module="head", mjcf=A3_HEAD_MJCF,
                             parent_site="body/torso", child_site="mount", prefix="head/"),
        ],
        cameras=[CameraMount(name="head_cam", site="head/camera", fovy=70.0)],
    )
```

`solarian install agibot-a3` seeds `conf/modules/{left_arm,right_arm,head,base,head_camera,left_fisheye_camera,right_fisheye_camera}.yaml`
from `solarian_agibot_a3/templates/`. Joint values are normalized, -100 to
100 across each joint's limits in the models, which the bus also uses on the
robot. It also seeds `conf/skills/move.yaml` (arm and head poses for
`MoveSkill`, from solarian-move) and `conf/skills/gesture.yaml` (gestures
for `GestureSkill`, also from solarian-move). The arms stream each gesture as
one smooth path, timed within the seeded 0.8 rad/s arm limit, and the
forearm and wrist trail the shoulder; `A3ArmModule` never follows a streamed
target faster than `max_joint_speed`. The head's nods and shakes need the
faster head limits `gesture.yaml` names.

A camera's sensor `source` picks its topic. `dual_h265` decodes
`/hal/head_front_dual_fisheye_camera/h265`, both front fisheyes stacked in
one H.265 picture, with GStreamer's `mppvideodec` (the HDU's hardware
decoder; without it, PyAV decodes keyframes only, or the camera sends black),
and `eye` picks `left`, `right` or `both` side by side. `image` reads a
camera's raw NV12 `/hal/<camera>/image` (2368x1800, 6.4 MB a frame), and
`nv12` its `/hal/<camera>/nv12`, the same view scaled down by the robot
(608x416 at 5 fps, 380 kB a frame, nothing to decode). The seeded
`head_camera` is the left fisheye's `nv12`, enabled: the hardware decoder only
just keeps up with the 2400x3616 dual stream at 25 fps, and when it falls
behind the camera sends black until the next keyframe, 2.4 s apart.
`left_fisheye_camera` and `right_fisheye_camera` read the raw images and are
disabled (`enabled: false`): a disabled module subscribes to and decodes
nothing. Pick cameras with `enabled`, one `A3CameraModule` per yaml, not by
editing ports; each declared module still needs its Observation and Action
entries when disabled. A camera's `report_every_s` logs its rates and frame
ages. The dual stream needs Agibot's `foxglove_msgs` (on the HDU in
`/opt/custom_ros/foxglove_msgs`) on the ROS paths.

The robot publishes these topics only after a person enables them with the
SDK's `EnableCameraImgTopic` (both front fisheyes at once; a reboot resets
it). No module or backend enables them: that is a write on the robot. The
plugin's RPC allow-list (`solarian_agibot_a3.rpc`) permits only stopping and
starting Agibot's `motion_player`, reading the assistant's mode and ending the
robot's own motions; it refuses `EnableCameraImgTopic` and `SetAgentPropertiesRequest`. A person
enables the cameras and sets the assistant's mode with Agibot's tools.

## Simulation

The models are split from Agibot's A3 MJCF by `tools/build_models.py`. Each
module owns its own model, mated at the torso. `tests/test_models.py` checks
that the parts put back together match the vendor's robot. In sim the body
glides on planar joints instead of walking: balance and footsteps are the
robot's own locomotion controller's job, and what Solarian commands is a
velocity.

The MJCF models and meshes under `solarian_agibot_a3/assets/` come from
Agibot's [AgibotTech/A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model)
(`a3_p1d0`, commit 4a7d69bd), under the Mulan Permissive Software License v2
(`solarian_agibot_a3/assets/LICENSE-a3-model`). `tools/build_models.py`
modified them: the free joint became planar base joints with velocity
actuators, every other joint got a position servo, the arms and head are
gravity compensated, and sites mark where the parts mate and where the head
camera sits. The meshes are unchanged.

## Voice

```bash
pip install "solarian-agibot-a3[hardware,voice,aec]"
```

`backend: agibot-a3` in solarian-voice listens to one of the robot's 8 raw
microphones and removes the robot's own voice against the speaker's
reference. It needs the live engine. In `conf/modules/voice.yaml`, with every
`backend_options` key at its default:

```yaml
backend: agibot-a3
engine: live
execution: thread         # the microphones are on the robot process's ROS 2
backend_options:
  input: raw              # the only input
  mic_channel: 2          # 0-7, the robot's 8 raw microphones
  canceller: webrtc       # or localvqe
  localvqe_library: null  # liblocalvqe.so, for canceller: localvqe
  localvqe_model: null    # localvqe-v1.4-aec-200K-f32.gguf
  noise_suppression: true
  auto_gain_control: false
  highpass_hz: 150        # null or 0 turns it off; 20-1000 otherwise
  agent_port: null        # from the deployment, see Hardware
```

Recommended on the A3, not yet tested live: `auto_gain_control: true`, with
`canceller: webrtc`, its noise suppression, `highpass_hz: 150` and mic 2.

- `mic_channel`: with the robot standing and a person in front of it, the
  person reaches microphones 0-3 about 10 dB louder than 4-7. Another pose or
  place for the person may favour another group.
- `canceller`: `webrtc` (the `aec` extra) with its noise suppression left no
  echo above the room's noise; `localvqe` left some. `localvqe` needs
  LocalVQE's library and model, which this plugin does not ship: LocalVQE is
  a separate project that you get yourself, under its own license. With no
  canceller, set `live.duplex: half`.
- `noise_suppression` and `auto_gain_control`: WebRTC's, after the
  canceller. Without the gain, speech reaches the voice model well under
  normal level. Do not copy the X2's chain (`localvqe`, no noise suppression,
  gain on): the A3's speaker is close to the microphones, and with it the
  robot heard itself.
- `highpass_hz`: a 4th-order Butterworth high-pass on the microphone and the
  reference alike, before the canceller, against wind and other noise below
  speech.
- `agent_port`: the robot's `AgentControlService` port on 127.0.0.1. The
  backend only reads the assistant's mode on start. In any mode other than
  `only_voice` the assistant still answers its wake word, and the backend
  warns. A person sets the mode with Agibot's tools, and it takes effect
  after the robot restarts. Unset, the mode is not checked.

When the microphones start streaming, the backend lowers the robot process's
GIL switch interval from CPython's 5 ms to 1 ms, and leaves it there for the
rest of the process, after the voice closes too. That is process-wide: every
thread of the robot process hands the GIL over sooner. With 5 ms, the live
engine received the microphone in bursts on the robot.

## Hardware

On the robot, the modules talk to Agibot's SDK (AimDK A3), which is ROS 2
Jazzy with Agibot's message packages. They come with the robot's software,
not from PyPI. Run the robot process on the A3's HDU computer, in a virtual
environment that can see the system's `rclpy`. Agibot's own ROS 2 nodes
already run on the robot; the robot process joins them as a client.

```bash
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install "solarian-agibot-a3[hardware]"
solarian run-robot --deployment a3
```

The robot process needs the robot's ROS 2 Jazzy setup and Agibot's message
packages sourced, and, for the dual camera stream, `foxglove_msgs` on the
paths.

Each module's port is `<transport>:<module>`. The transport comes from the
deployment's `a3_transport`:

- `ros2_read_only`, the default: the bridge reads the robot's state and
  commands nothing. It creates no command publishers and makes no RPC call.
- `ros2`: the bridge reads the robot and sends commands.
- `ros2_stamp0`: `ros2` with the arm and neck commands' header stamp left
  at 0. A fallback to try if the robot ignores stamped commands: the X2's
  motion controller drops one stamped more than 200 ms from its own clock.
  Whether the A3's checks the stamp is not known yet.
- `fake`: an A3 in memory that takes the same commands. The whole hardware
  path runs on a laptop with no robot and no ROS.

The seeded configs read these deployment keys, each with a default:

| Key | Default | Read by |
| --- | --- | --- |
| `a3_transport` | `ros2_read_only` | every module |
| `camera_port_head_camera` | `head_front_left_fisheye_camera` | `head_camera.yaml` |
| `camera_port_left_fisheye_camera` | `head_front_left_fisheye_camera` | `left_fisheye_camera.yaml` |
| `camera_port_right_fisheye_camera` | `head_front_right_fisheye_camera` | `right_fisheye_camera.yaml` |

The voice's `agent_port` has no default key; name one in the deployment and
read it from `voice.yaml`. For example, `conf/deployment/a3.yaml` (the
values are placeholders):

```yaml
extends: localhost
a3_transport: ros2_read_only   # ros2 to move the robot, fake for no robot
a3_agent_port: <AgentControlService port>
```

and in `conf/modules/voice.yaml`, `backend_options: {agent_port: ${deployment.a3_agent_port}}`.

The modules run as threads of the robot process, which is their default:
every A3 bus in the process shares one bridge (`solarian_agibot_a3.bridge`).
One robot process runs per computer: a second one is refused on any ROS 2
transport, `ros2_read_only` included. Within one process, every module that
commands the robot uses the same transport.

The process's ROS 2 node (`solarian_agibot.ros`) is spun by rclpy's
`SingleThreadedExecutor`, or, with `agibot_ros_executor: events` in the
deployment (`conf/deployment/<name>.yaml`), by its experimental
`EventsExecutor`, whose wait loop is C++. On the HDU the second took the same
arm, camera and audio messages for 18 % of a core instead of 47 %, CPU the
robot process's other threads otherwise wait for under the GIL. The log says
which one runs ("Agibot ROS 2 node ... spun by").

## Safety

- **A person brings the robot up.** With Agibot's remote or app, a person
  puts the robot in `PD_STAND` and then in `MOTION`. Solarian never changes
  the robot's action or mode.
- **Commands only in `MOTION`.** The bridge sends arm, neck and walking
  commands only while the robot reports `MOTION`, freshly, and no person has
  taken over. Otherwise nothing goes out. A gap in the reports shorter than
  3 s stops the commands without counting as a takeover; a longer one is a
  takeover.
- **A takeover.** When the robot leaves `MOTION` (a person with the remote
  or app, the e-stop) or its action reports stop for 3 s, the bridge stops
  moving it and the base module emits `AgibotEvent.OPERATOR_TOOK_OVER`.
- **App mode.** `AgibotAction.HAND_OVER` to the base module yields the same
  way with the robot left in `MOTION`, so the remote's sticks and the app
  walk and move it (`OPERATOR_TOOK_OVER` with `by`: `hand_over`). It ends
  as a takeover does, or once the arms, neck and odometry have held still
  in `MOTION` for a minute (`HANDBACK_IDLE_S`; without live odometry it
  does not end by itself). Leaving `MOTION` alone does not end it.
- **Stopping it.** `AgibotAction.STOP_MOTION` to the base module stops the
  robot, whoever moves it, without changing its action. The bridge drops the
  arm and neck targets, brakes its own walk and streams zero velocity for
  1.5 s, and resets the arm motion the robot plays (`SendMotionCommand` with
  `cmd_reset`), unless `GetMotionStatus` says none does. It then commands
  nothing (`OPERATOR_TOOK_OVER` with `by`: `stopped`) until `RESUME_CONTROL` or
  `HAND_OVER`; going back into `MOTION` does not end it.
  `AgibotEvent.MOTION_STOPPED` says how it ended: `standing` once the arms, neck
  and odometry hold still for 1 s (without live odometry, never), else a
  `reason` (`full_body_motion`, `not_upright`, `refused`, `unconfirmed`). A dance
  is left to end unless `stop_full_body_motion: true`, which sends
  `SkillPackage` `Stop`: Agibot does not say what pose that ends in, nor
  whether it works without the session id the app keeps. Not an emergency
  stop. Not tested on the robot: neither these calls, nor whether zero
  velocity disturbs a dance that runs inside `MOTION`.
- **Only a person hands the robot to Solarian.** Control comes back in one
  of two ways: a person takes the robot from another action into `MOTION`
  with the remote or app, or sends `AgibotAction.RESUME_CONTROL` to the base
  module, for example from a key the project binds to it. Then the base
  module emits `AgibotEvent.CONTROL_RESUMED`, and each group waits for a new
  target.
- **What is asked before the hand-over is not driven after it.** A joint
  move, a Cartesian move or a walking twist asked while the robot is not
  handed over is dropped, and so is one still under way when a person takes
  over: after the hand-over the robot stays where it stands until a skill
  asks again.
- **It waits for a person when it did not see `MOTION` entered.** A robot
  process that starts with the robot already in `MOTION` (after a restart
  too, and on the `fake` transport), or whose action reports come back in
  `MOTION` after a 3 s gap, emits `OPERATOR_TOOK_OVER` and waits as after a
  takeover. Only the normal hand-over, `PD_STAND` then `MOTION` while
  Solarian runs, needs no key.
- **Agibot's `motion_player` steps aside.** Before Solarian moves the arms or
  head it stops Agibot's `motion_player` app, and it starts it again when it
  stops commanding them: when no arm or head is held anymore, when a person
  takes over, and when the process closes or exits. Walking leaves it running.
- **A fixed allow-list of calls.** They go to 127.0.0.1, except the three a
  stop makes to the robot's motion computer (MDU), at the deployment's
  `a3_mdu_host`: read whether an arm motion plays, reset it, and stop a dance.
  They can't start a motion. Unset, a stop can't end the robot's own motions.
  Solarian never runs on the MDU, and uses no MQTT.
- **Keep Agibot's remote, with its emergency stop, at hand** whenever the
  robot is powered.

## Development

```bash
pip install -e ".[dev]"
pytest tests
```

The ROS, bridge, bus, audio, echo and camera plumbing under the modules is
solarian-agibot's (0.3.0 and later). solarian-agibot-x2 still has its own
copy of it, so a fix there may apply to the X2 too.
