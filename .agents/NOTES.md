# Project notes for coding agents

AGENTS.md sends agents here. Solarian regenerates AGENTS.md and the skills, but
never touches this file, so write project-specific guidance here: which robot
this is, the hardware on the bench, conventions, things that went wrong before.

## The robot

The Agibot A3 humanoid, driven through Agibot's ROS 2 SDK (AimDK A3: ROS 2
Jazzy, Agibot's protobuf messages wrapped in ROS messages, and JSON RPC on
127.0.0.1). The SDK facts come from Agibot's A3 developer guide v3.3 and the
robot's own topic list. Every fact the code takes from elsewhere (Agibot's
DevKit examples, a guess) is marked ASSUMPTION in a comment: check those on
the robot before relying on them. The robot process runs on the HDU
computer; the motion computer (MDU) is never addressed.

## Safety invariants (the tests enforce them; keep them)

- Solarian never changes the robot's action or mode: no SetAction, no
  MotionControlActionService call. A person puts the robot in PD_STAND, then
  MOTION.
- Arm, neck and walking commands go out only while the robot reports current
  action MOTION, freshly (no older than ACTION_MAX_AGE_S), no person has
  taken over, and the transport is not read-only.
- A gap in the action reports after MOTION is ridden out up to
  ACTION_LOST_S (= STATE_LOST_S, 3 s), since CPU load on the robot computer
  delays them: nothing is published or yielded (no OPERATOR_TOOK_OVER, no
  motion_player restart, targets kept), and a throttled warning says so.
  Fresh MOTION reports resume each group from where it stands, with no
  CONTROL_RESUMED. Past ACTION_LOST_S it is a takeover; a fresh report of
  another action is one at once.
- `ros2_read_only` creates no command publishers and makes no RPC call.
- Arm and neck commands need Agibot's motion_player app stopped first
  (json/stop_app). Solarian starts it again (json/start_app) when it stops
  commanding: no arm or head group held, a takeover, close, and interpreter
  exit (atexit). Walking does not need it stopped.
- Nothing is commanded from a joint state older than STATE_MAX_AGE_S
  (0.5 s), and a group's first target is never built on one. Reads ride out
  a gap up to STATE_LOST_S (3 s), since such gaps happen under CPU load:
  they serve the last state, stamped with when it arrived (`sample_times`),
  and warn. Past STATE_LOST_S reads raise ConnectionError.
- RPC only to 127.0.0.1 and only to a fixed allow-list: the motion_player
  stop and start, and the assistant's property read. The camera enable and
  the assistant-mode write are denied: a person makes those changes. Never
  the MDU, never MQTT.

## Command path and arms

- `tests/test_fake_robot.py` drives the four modules, built from the seeded
  configs, through bus and bridge onto FakeTransport: run it after any change
  to the command path.
- Of the right arm's joint limits in the models only `shoulder_roll` mirrors
  the left's; the others are the same on both sides.
- Only a person hands the robot over (a design rule): a fresh MOTION report
  counts as "put back in MOTION" only when the last fresh report before it
  (`A3Bridge._reported`, kept across missing ones) was another action.
  MOTION from a robot process's first report (including after a supervisor
  restarts it) or after a lost gap is yielded to "action", with
  OPERATOR_TOOK_OVER, until a MOTION entry is seen or RESUME_CONTROL
  arrives. The fake transport starts in MOTION, so a fake run waits for
  RESUME_CONTROL or a hand-over; `connect()` in tests/test_fake_robot.py
  hands it over as a person would. Read-only runs report the takeover too.
- The bridge cannot tell a trajectory's next sample from a new request, so
  the modules drop what is not handed over. `_HandedOverJointMoves` (arms,
  head) drops the joint interpolator on any tick the bridge is not
  handed_over, so a move asked then or under way at a takeover is not driven
  after the hand-over. A3BaseModule halts its twist on those ticks, so a cut
  walk does not resume on a quick hand-back. Both warn through
  `A3Bridge.warn_not_handed_over`.
- An arm module keeps writing its last MOVE_J target. After a takeover the
  bridge ignores it until the module asks for another, so the arm stays
  where the person left it and motion_player keeps running.
- `A3ArmModule._write_pose` overrides core's Cartesian hold (which writes
  interp(t) every tick). Solving a hold from the measured joints drifts:
  mink's posture task pulls them up to ~0.28 rad, the IK bus's hold cache
  misses when the seed falls back to the measured joints, and on ros2 the
  drift reaches the bridge as a move, which stops motion_player and moves
  the arm with no command. So on the bridge it writes nothing before a
  Cartesian command or while not handed_over (and drops a commanded
  trajectory then), and skips a write equal to the last one while
  joint_speed_bound is off and the last solve used fewer than ik_iterations
  passes. HOLD_SAFE and disable_torque forget the last pose. After a skipped
  tick it clears the IK bus's `_last_write_time`, or core's `_tick_dt`
  would feed the gap into its dt EMA and overspeed the next Cartesian move.
- Open question: after a joint-state gap the bridge drives the group to the
  module's current target at MAX_JOINT_SPEED (2 rad/s), not the module's
  max_joint_speed, which the bridge does not know.

## Shared plumbing

The plumbing under the modules (ROS node, bridge base, bus, actuator,
operator, audio, echo, camera) is solarian-agibot's, from 0.3.0; its tests
are there too. solarian-agibot-x2 still has its own copy until it is moved
onto solarian-agibot and tested on the X2, so a fix in one may apply to the
other.

## Cameras

- `head_camera` reads `source: nv12`, `/hal/head_front_left_fisheye_camera/nv12`
  (608x416 at 5 fps, published without enabling). Not `dual_h265` by default:
  `mppvideodec` decoded the 2400x3616 stream at 18-28 fps, the stream being
  25, so its backlog hit `MAX_BACKLOG_BYTES`, units were dropped, and reads
  were black until the next keyframe (2.4 s apart; 270 of 343 reads black in
  a standalone run, 2026-12-22). No decoder option (DMA output, AFBC,
  crop and scale) was faster.

- `source: image` subscribes raw and deserializes only the frame read: a
  6.4 MB frame per message on the one executor thread delays the joint
  states past 0.5 s.
- `source: dual_h265` must feed every access unit to the decoder, so the
  ROS callback only copies and queues it, and never raises (an exception
  kills the shared spin thread). Decoding restarts at the next keyframe
  after a refused or lost unit (a stamp gap over 1.5 frame periods, or an
  arrival gap longer than the queue spans; the stats line counts `gaps`).
- The frame period is measured from the stamps (`UnitGaps`, a running
  median of deltas that were no lost unit), since observed rates differ
  from Agibot's configured 30 fps. Arrival deltas never enter it: queued
  units arrive in bursts.
- Never keep a decoded frame past the read that used it: a GstSample holds
  one of mppvideodec's pool buffers until released.
- Read a decoded frame in place (`_MappedBuffer`, ctypes on libgstreamer).
  The HDU has no gst-python overrides, so PyGObject's `MapInfo.data` copies
  the 13 MB picture (7.6 ms) holding the GIL: in py-spy (`py-spy top --pid
  <robot pid> --gil`) it was 25 % of the robot process's GIL time, and the
  voice's output and microphone threads broke up waiting for it
  (2026-12-22). `test_a_decoded_picture_is_read_in_place_where_gstreamer_runs`
  checks it on the HDU.
- PyAV decoding every frame costs about 2 cores on the HDU: the software
  fallback decodes keyframes only. Keep it that way.
- The dual eye split (each eye in the top 1800 rows of its half of 3616) is
  an ASSUMPTION until a decoded frame is looked at.

## Voice

- The microphone reaches the engine through two Python threads (capture
  reader, voice loop). With the GIL's 5 ms switch interval and a busy main
  thread the engine saw gaps over 100 ms, so `start_stream` lowers the
  process's switch interval to 1 ms (`GIL_SWITCH_INTERVAL_S`). Bigger
  capture-pipe chunks do not help; they only add latency.
- Recommended: `auto_gain_control: true` with `webrtc`, noise suppression,
  `highpass_hz: 150` and mic 2. Offline, on a recording through
  `solarian_agibot.echo`'s `make_capture_pipeline`, the person went from about
  -41 to -16 dBFS active level and the robot's echo stayed about -65 dBFS,
  2-5 % webrtcvad. ASSUMPTION: untested live. The echo rises before the
  canceller converges (first ~2 s), and the gain raises wind and noise.
- The X2's chain (LocalVQE, no NS, AGC on) let the robot hear itself on the
  same recording: echo at -34 to -30 dBFS, 65-84 % webrtcvad. Do not switch
  the A3 to it. `VoiceOptions`' `auto_gain_control` default stays `false`
  (shared X2 code); the project sets it in `conf/modules/voice.yaml`.

## Repository hygiene

Keep robot identifiers out of every file and commit: no serial numbers (nor
their format), no robot or LAN IPs, no MAC addresses, no passwords or
tokens, no personal emails. `tests/test_hygiene.py` checks the files and,
in a git checkout, every line a commit added and every commit message (not
the author and committer). Set locally, never committed:
`SOLARIAN_HYGIENE_SECRETS` (comma-separated strings to look for, such as
serial numbers and passwords) and `SOLARIAN_HYGIENE_KNOWN` (comma-separated
sha256 of history lines that match on purpose). Run it with both set
before every push.
