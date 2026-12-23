"""The robot process's one link to the A3's motion controller.

Every A3 bus in the robot process attaches to one bridge
(:data:`REGISTRY`), which:

- commands only while the robot reports, freshly, the action ``MOTION``.
  Solarian never changes the action: a person puts the A3 in ``PD_STAND``
  and then ``MOTION`` with its remote or app;
- yields to a person. Since Solarian never changes the action, the robot
  leaving ``MOTION`` (remote, app, e-stop) is a person taking it, and no
  report for :data:`ACTION_LOST_S` is treated as one. Only a person hands
  it over: a fresh ``MOTION`` report right after a fresh report of another
  action (a person put it in ``MOTION``), or :meth:`A3Bridge.resume`. A
  ``MOTION`` the bridge did not see entered, because it was in it from the
  first report or the reports came back in it after a lost gap, is
  yielded until then. Each group starts again from where it stands. A
  module keeps writing the target it held before the takeover, which is
  not a request to go back there: a group is commanded again only once its
  module asks for something else. :meth:`A3Bridge.hand_over` (app mode)
  yields the same way, with the robot left in ``MOTION``; app mode alone
  also ends once the robot has stood still in ``MOTION`` for
  :data:`HANDBACK_IDLE_S`. The A3 modules drop a joint move and a
  twist asked while the robot is not handed over, since the bridge cannot
  tell a trajectory's next sample, or the base's ramping twist, from a new
  request;
- with ``stop_motion_player`` (off on the A3, see :data:`STOP_MOTION_PLAYER`),
  stops Agibot's ``motion_player`` app before the first arm or neck command,
  since it commands them too, and restarts it once Solarian no longer
  commands them: no group held, a takeover, close, or interpreter exit.
  Without it, a group is published only once its module asked to move, and
  then without a pause, so motion_player does not take it back. Walking
  does not need it stopped;
- publishes the arms' and neck's targets at 100 Hz, low-passed and
  rate-limited, starting from where the joints are;
- streams the walking twist while there is one, and zeros for a second after,
  normalized to the robot's full scale and clamped;
- reports the base's pose: the robot's odometry while it is fresh, else the
  integral of the twist sent;
- rides out a short gap in the joint states: reads serve the last state,
  stamped with when it arrived, and nothing is commanded from it; past
  :data:`STATE_LOST_S` reads fail, since the link is lost;
- rides out a short gap in the action reports the same way: while the last
  one, ``MOTION``, is older than :data:`ACTION_MAX_AGE_S` but not
  :data:`ACTION_LOST_S`, nothing is published, but nothing is yielded
  either: the targets and motion_player stay as they are, and fresh
  ``MOTION`` reports resume commanding from where the joints stand;
- stops the robot when told to (:meth:`A3Bridge.stop_motion`), whoever moves
  it: it brakes the walk with a short stream of zero velocity, resets the arm
  motion the robot plays, and then commands nothing until
  :meth:`A3Bridge.resume` or :meth:`A3Bridge.hand_over`. It never changes the
  action for it: any but ``MOTION`` and ``PD_STAND`` could drop the robot.

Over the read-only transport it observes only: no command, no RPC call.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import logging
import math
import threading
import time
from collections.abc import Callable

import numpy as np

from solarian_agibot.bridge import (
    BridgeRegistry,
    PeriodicBridge,
    TwistStream,
    integrate_odometry,
    slow_down,
    smooth_toward,
)
from solarian_agibot.operator import (
    STOP_FULL_BODY,
    STOP_NOT_UPRIGHT,
    STOP_REFUSED,
    STOP_UNCONFIRMED,
    STOPPED,
    OperatorWatch,
    StopOutcome,
)
from solarian_agibot_a3.rpc import A3Rpc, FakeRpc, RpcError, RpcRefused
from solarian_agibot_a3.transport import ROS2_TRANSPORTS, A3Transport, FakeTransport, JointState, make_transport

logger = logging.getLogger(__name__)

#: Actuator ids. 0-13 index the SDK's arm array (left first), 14-15 its neck
#: array, and 16-18 are the base's x, y and yaw.
GROUP_IDS = {
    "left_arm": range(0, 7),
    "right_arm": range(7, 14),
    "head": range(14, 16),
}
BASE_IDS = range(16, 19)

MOTION = "MOTION"
#: A dance; the app's may instead run inside ``MOTION``, unannounced.
DANCE = "DANCE"
PD_STAND = "PD_STAND"
#: The actions the robot is on its feet in. A stop does nothing in any other.
UPRIGHT = {PD_STAND, "LOCOMOTION", MOTION, "AVATAR", DANCE}
#: rad/s a published target may move, whatever the modules ask. The SDK's
#: limit is under 4.
MAX_JOINT_SPEED = 2.0
#: s, the time constant of the low-pass on published targets.
SMOOTHING_S = 0.04
#: rad a target must change by to count as a request to move.
MOVE_RAD = 1e-4
#: s a joint state may age before it is not commanded from.
STATE_MAX_AGE_S = 0.5
#: s a joint state may age before reads fail: the link to the robot is lost.
#: Short of it, a gap (CPU load on the robot computer has caused 0.5 s ones)
#: is ridden out: reads serve the last state, stamped with when it arrived,
#: and nothing is commanded until a fresh one comes.
STATE_LOST_S = 3.0
#: s an action report may age before nothing is commanded on it; the robot
#: publishes it at 20 Hz.
ACTION_MAX_AGE_S = 0.5
#: s the last report, MOTION, may age before it counts as the robot leaving
#: MOTION, a takeover. Short of it the gap is ridden out like one in the
#: joint states (which CPU load on the robot computer delays alike): nothing
#: is published, nothing yielded, and fresh MOTION reports resume.
ACTION_LOST_S = STATE_LOST_S
#: s a twist lasts without a new one.
TWIST_TIMEOUT_S = 0.3
#: s zeros keep streaming after the twist stops.
STOP_STREAM_S = 1.0
#: s the robot's odometry may age before the bridge integrates its own.
ODOMETRY_MAX_AGE_S = 0.5
#: s the robot stands still in MOTION in app mode before Solarian takes it
#: back: the staff's walk is over.
HANDBACK_IDLE_S = 60.0
#: How far a joint (rad), the base's x and y (m) and its yaw (rad) may drift
#: while the robot stands still.
STILL_RAD = 0.02
STILL_M = 0.05
STILL_YAW_RAD = 0.05
#: s of zero velocity a stop streams once Solarian's own walk has braked. Its
#: topic has other senders and no known priority among them, so this is what
#: the app's or remote's walk has to hear it in.
STOP_ZERO_S = 1.5
#: s the robot is seen still before a stop is said to be done, s after which a
#: robot still moving with no arm motion playing is taken for dancing, and s
#: after which the stop is given up on.
STOP_STEADY_S = 1.0
STOP_MOVING_S = 4.0
STOP_CONFIRM_S = 8.0
#: s between attempts to stop or restart motion_player after one failed.
PLAYER_RETRY_S = 2.0
#: Whether the bridge stops motion_player before commanding the arms and
#: neck. Off on the A3: motion_player runs on the MDU (Agibot's
#: deployment.yaml, ``processor: mdu``), and the HDU's app manager answers
#: ``unknown_app_name`` for it. Agibot's own assistant moves the head by
#: publishing without a pause instead, so motion_player does not reset it,
#: which the bridge does at 100 Hz while it commands a group.
STOP_MOTION_PLAYER = False
#: What a normalized 1.0 means: forward and lateral m/s, angular rad/s.
#: ASSUMPTION: a conservative placeholder until measured on the robot.
VELOCITY_FULL_SCALE = np.array([1.0, 0.5, 1.0])
#: Every normalized component is clamped to +-this.
MAX_NORMALIZED = 0.3


class ReadOnlyRpc:
    """The RPC client of a read-only bridge: every call is refused."""

    mdu_host: str | None = None

    def stop_motion_player(self) -> dict:
        raise RpcRefused("the A3 bridge is read-only; it makes no RPC call")

    def start_motion_player(self) -> dict:
        raise RpcRefused("the A3 bridge is read-only; it makes no RPC call")


class A3Bridge(PeriodicBridge):
    period_s = 0.01
    thread_name = "a3-bridge"

    def __init__(self, transport: A3Transport, rpc, stop_motion_player: bool | None = None):
        super().__init__()
        self.transport = transport
        #: Has ``stop_motion_player()`` and ``start_motion_player()``.
        self.rpc = rpc
        #: Whether motion_player is stopped before the arms and neck are
        #: commanded (see :data:`STOP_MOTION_PLAYER`); without it no RPC is made.
        self.stop_motion_player = STOP_MOTION_PLAYER if stop_motion_player is None else stop_motion_player
        self._lock = threading.Lock()
        self.watch = OperatorWatch("A3", MOTION)
        self.twist = TwistStream(TWIST_TIMEOUT_S, STOP_STREAM_S)
        #: The robot's current action, "" while its report is stale or
        #: missing, None before the first cycle. In a gap in the reports
        #: after MOTION (see :attr:`action_gap`) it stays MOTION.
        self.action: str | None = None
        #: The action of the last fresh report, None before one.
        self._reported: str | None = None
        #: Whether the last report, MOTION, is older than ACTION_MAX_AGE_S
        #: but not ACTION_LOST_S: nothing is commanded, nothing yielded.
        self.action_gap = False
        #: Whether the last cycle could command the robot.
        self.can_command = False
        #: rad, by group: where its module wants it, and what was last
        #: published for it (None until it is published).
        self._targets: dict[str, np.ndarray | None] = dict.fromkeys(GROUP_IDS)
        self._sent: dict[str, np.ndarray | None] = dict.fromkeys(GROUP_IDS)
        #: rad, by arm: where an arm not commanded is held while the other is,
        #: fixed when that started (see _upper_body).
        self._still_arm: dict[str, np.ndarray | None] = {"left_arm": None, "right_arm": None}
        #: Groups whose module holds them; a released group is not commanded.
        self._held: set[str] = set()
        #: rad, by group: the target dropped by the last reset, which its
        #: module may keep writing; ignored until the module asks for another.
        self._dropped: dict[str, np.ndarray | None] = dict.fromkeys(GROUP_IDS)
        #: Groups given a new target, and whether a nonzero twist was set, since the last cycle.
        self._moved: set[str] = set()
        self._twist_wanted = False
        #: Whether a held arm or neck group asked to move while the robot
        #: could take it, since the last reset or release of every group:
        #: holding a pose alone leaves motion_player, and Agibot's own
        #: motions, running.
        self._upper_body_wanted = False
        #: The base's x, y (m) and yaw (rad).
        self.odometry = np.zeros(3)
        #: How the last stop ended; None while it is under way.
        self.stop_outcome: StopOutcome | None = None
        self._stop_full_body = False
        #: Cycle time the stop started, None until its first cycle.
        self._stopped_at: float | None = None
        #: m/s and rad/s: the twist last published, and what a stop still has to brake.
        self._published_twist = np.zeros(3)
        self._stop_twist = np.zeros(3)
        self._stop_zero_until = -math.inf
        # Its own thread: a motion_player call under way must not hold up a stop.
        self._stop_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="a3-stop")
        #: The stop's calls under way, if any: whether an arm motion was
        #: playing (None if unknown), and whether a call failed.
        self.pending_stop: concurrent.futures.Future | None = None
        #: In app mode or a stop: the joints and odometry the robot has stood
        #: still at, and since when; None otherwise.
        self._still_at: tuple[np.ndarray, np.ndarray] | None = None
        self._still_since: float | None = None
        self._stepped_at: float | None = None
        #: Whether motion_player is known stopped by this bridge, with no
        #: restart asked since: the only state the arms and neck are commanded in.
        self.player_stopped = False
        #: Whether motion_player may be stopped by this bridge: set before a
        #: stop is asked, since a stop that fails may still have taken effect,
        #: and cleared only by a restart that succeeded.
        self.player_maybe_stopped = False
        self._rpc_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="a3-rpc")
        #: The motion_player stop or start under way, if any.
        self.pending_rpc: concurrent.futures.Future | None = None
        self._rpc_retry_at = -math.inf
        #: What joint states are aged by; a test sets its own.
        self.clock = time.monotonic

    # ---- lifecycle -----------------------------------------------------------
    def open(self) -> None:
        self.transport.open()
        atexit.register(self._restore_motion_player)
        self.start()

    def close(self) -> None:
        self.stop()
        braking = self.watch.operator == STOPPED and self.action == MOTION and np.any(self._stop_twist)
        if (self.twist.streamed and self.can_command) or braking:
            self.transport.send_velocity(0.0, 0.0, 0.0)
        self._restore_motion_player()
        atexit.unregister(self._restore_motion_player)
        self._rpc_pool.shutdown(wait=True)
        self._stop_pool.shutdown(wait=True)
        self.transport.close()

    # ---- what the buses call ------------------------------------------------
    def hold(self, group: str) -> None:
        """Take ``group`` under command, from where it stands."""
        with self._lock:
            self._held.add(group)

    def release(self, group: str) -> None:
        """Stop commanding ``group``; the motion controller keeps it."""
        with self._lock:
            self._held.discard(group)
            self._targets[group] = None
            self._dropped[group] = None
            self._sent[group] = None
            if not self._held:
                self._upper_body_wanted = False

    def set_targets(self, group: str, targets: dict[int, float]) -> None:
        """Joint targets in radians, by index within the group."""
        if not all(math.isfinite(value) for value in targets.values()):
            raise ValueError(f"A3: {group} targets must be finite, got {targets}")
        state = self._state(group)
        with self._lock:
            dropped = self._dropped[group]
            if dropped is not None:
                if all(abs(value - dropped[index]) <= MOVE_RAD for index, value in targets.items()):
                    return
                self._dropped[group] = None
            current = self._targets[group]
            if current is None:
                # The joints a target leaves out are held where they stand,
                # so a first target is only ever built on a fresh state.
                if self.clock() - state.at > STATE_MAX_AGE_S:
                    self.warn(f"stale target {group}", f"A3: no fresh {group} joint state; its targets wait for one")
                    return
                current = state.positions[list(_slice(group))]
            new = current.copy()
            for index, value in targets.items():
                new[index] = value
            if np.max(np.abs(new - current)) > MOVE_RAD:
                self._moved.add(group)
            self._targets[group] = new

    def set_twist(self, forward: float, lateral: float, angular: float) -> None:
        """A body twist in m/s and rad/s."""
        if not all(math.isfinite(value) for value in (forward, lateral, angular)):
            raise ValueError(f"A3: the twist must be finite, got {(forward, lateral, angular)}")
        self.twist.set(forward, lateral, angular)
        if forward or lateral or angular:
            with self._lock:
                self._twist_wanted = True

    def hand_over(self) -> None:
        """Enter app mode: command nothing, so the remote and app have the robot in ``MOTION``.

        It ends once the robot has stood still in ``MOTION`` for
        :data:`HANDBACK_IDLE_S`, or as any takeover does: a person takes it
        out of ``MOTION`` and back, or :meth:`resume`. Leaving ``MOTION``
        alone keeps it.
        """
        with self._lock:
            if self.watch.operator == STOPPED:
                self.watch.operator = None
            if self.watch.yield_to(
                "hand_over", "app mode, the remote and app drive the robot",
                back=f"it stands still in {MOTION} for {HANDBACK_IDLE_S:.0f} s, a person takes it out of {MOTION} and back",
            ):
                self._reset()

    def resume(self) -> None:
        """Command the robot again after a person took it over.

        Each group waits for its module's next target other than the one it
        held before, and starts from where it stands.
        """
        with self._lock:
            if self.watch.take_back("resumed"):
                self._reset()

    def stop_motion(self, full_body: bool = False) -> None:
        """Stop the robot, whoever moves it, and keep it still until :meth:`resume` or :meth:`hand_over`.

        :attr:`stop_outcome` says how it ended. ``full_body`` also stops a
        dance, which Agibot does not say ends standing; without it a dance
        plays to its end. Someone at the remote or app can still move the
        robot afterwards.
        """
        with self._lock:
            self.watch.stop()
            self._reset()
            self._stop_twist = self._published_twist.copy()
            self._still_at, self._still_since = None, None
            self._stop_full_body = full_body
            self._stopped_at = None
            self.stop_outcome = StopOutcome(False, STOP_UNCONFIRMED) if self.transport.read_only else None

    def warn_not_handed_over(self) -> None:
        """Say, at most every 10 s, what a person does before Solarian moves the robot."""
        if self.transport.read_only:
            return
        if self.watch.operator == STOPPED:
            self.warn("action", "The A3 was told to stop; it stays still until it is resumed.")
        elif self.action == MOTION:
            # Yielded in MOTION: it was not seen entered, so a person hands it over.
            self.warn(
                "action",
                f"The A3 is in {MOTION} but was not handed to Solarian; a person takes it out of {MOTION} "
                f"and back, or sends AgibotAction.RESUME_CONTROL to the base module, before Solarian moves it.",
            )
        else:
            self.warn(
                "action",
                f"The A3 is in {self.action or 'no reported action'}; "
                f"a person puts it in {MOTION} before Solarian moves it.",
            )

    @property
    def operator(self) -> str | None:
        return self.watch.operator

    @property
    def handed_over(self) -> bool:
        """Whether a person has handed the robot to Solarian: commandable, no takeover, in ``MOTION``.

        A short gap in the action reports does not end it; :attr:`can_command`
        is whether the last cycle could command.
        """
        return not self.transport.read_only and self.watch.operator is None and self.action == MOTION

    def positions(self, group: str) -> np.ndarray:
        return self._state(group).positions[list(_slice(group))]

    def velocities(self, group: str) -> np.ndarray:
        return self._state(group).velocities[list(_slice(group))]

    def measured_at(self, group: str) -> float:
        """When the group's latest joint state arrived, as ``clock()``."""
        return self._state(group).at

    def _state(self, group: str) -> JointState:
        """The group's latest joint state, up to :data:`STATE_LOST_S` old."""
        state = self.transport.neck_state() if group == "head" else self.transport.arm_state()
        if state is None:
            raise ConnectionError(f"no joint state from the A3's {group} yet")
        age = self.clock() - state.at
        if age > STATE_LOST_S:
            raise ConnectionError(f"the A3's {group} joint state is {age:.1f} s old; the link to the robot is lost")
        if age > STATE_MAX_AGE_S:
            self.warn(
                f"stale state {group}",
                f"A3: the {group} joint state is {age:.1f} s old; serving the last one and "
                f"commanding nothing until a fresh one (lost after {STATE_LOST_S:.0f} s)",
            )
        return state

    # ---- the cycle ----------------------------------------------------------
    def step(self, now: float) -> None:
        """One cycle: follow the action, keep motion_player, publish the upper body and the twist."""
        dt = 0.0 if self._stepped_at is None else min(now - self._stepped_at, 2 * self.period_s)
        self._stepped_at = now
        report = self.transport.action_info()
        age = math.inf if report is None else now - report[1]
        arms, neck = self.transport.arm_state(), self.transport.neck_state()
        robot_odometry = self.transport.odometry()
        read_only = self.transport.read_only
        with self._lock:
            seen = self.action
            gap = ACTION_MAX_AGE_S < age <= ACTION_LOST_S and seen == MOTION
            if age <= ACTION_MAX_AGE_S:
                action = report[0].current_action
            else:
                action = MOTION if gap else ""
            self.action, self.action_gap = action, gap
            if gap:
                self.warn(
                    "action gap",
                    f"A3: the robot's last action report, {MOTION}, is {age:.1f} s old; commanding nothing "
                    f"until a fresh one (a takeover after {ACTION_LOST_S:.0f} s)",
                )
            if seen == MOTION and action != MOTION:
                self.watch.yield_to("action", f"the robot left {MOTION} for {action or 'no report'}")
                self._reset()
            elif action == MOTION and seen != MOTION:
                # Only a report of another action, then MOTION, shows a person
                # putting it in MOTION; from no report, or across lost ones,
                # nobody may be at the remote, so a person hands it over.
                if self.watch.operator == STOPPED:
                    pass
                elif self._reported not in (MOTION, None):
                    self.watch.take_back(f"put back in {MOTION}")
                elif not self.watch.yield_to(
                    "action",
                    f"the robot is in {MOTION} but no person was seen putting it there "
                    f"({'Solarian started' if seen is None else 'its action reports came back'} with it in {MOTION})",
                    back=f"a person takes it out of {MOTION} and back",
                ):
                    self.warn(
                        "unseen motion",
                        f"A3: the robot's action reports came back in {MOTION}; Solarian moves it once a person "
                        f"takes it out of {MOTION} and back, or sends AgibotAction.RESUME_CONTROL to the base module",
                    )
                # Each entry into MOTION starts from where the joints stand,
                # not from a target set while the robot could not take it.
                self._reset()
            if age <= ACTION_MAX_AGE_S:
                self._reported = action
            self._hand_back_when_still(now, action, _fresh(arms, now), _fresh(neck, now), robot_odometry)
            braking = False
            if self.watch.operator == STOPPED and not read_only:
                if self.stop_outcome is None:
                    self._judge_stop(now, action, _fresh(arms, now), _fresh(neck, now), robot_odometry)
                braking = action == MOTION and not gap and now <= self._stop_zero_until
                if braking:
                    self._stop_twist = slow_down(self._stop_twist, dt)
            can_command = not read_only and self.watch.operator is None and action == MOTION and not gap
            self.can_command = can_command
            if gap:
                # Kept for after the gap: a move asked during it still stops motion_player then.
                moved, twist_wanted = set(), False
            else:
                moved, self._moved = self._moved & self._held, set()
                twist_wanted, self._twist_wanted = self._twist_wanted, False
            if not can_command and (moved or twist_wanted):
                self.warn_not_handed_over()
            if can_command and moved:
                self._upper_body_wanted = True
            if not read_only and self.stop_motion_player:
                # In a gap motion_player is neither stopped nor restarted.
                self._keep_motion_player(
                    now,
                    stopped=can_command and self._upper_body_wanted,
                    keep=(can_command or gap) and bool(self._held),
                )
            ready = self.player_stopped if self.stop_motion_player else self._upper_body_wanted
            arms_out, neck_out = None, None
            if can_command and ready:
                arms_out, neck_out = self._upper_body(_fresh(arms, now), _fresh(neck, now), dt)
            else:
                self._sent = dict.fromkeys(GROUP_IDS)
        if can_command:
            twist, publish = self.twist.step(now)
        else:
            self.twist.cancel()
            twist, publish = self._stop_twist if braking else np.zeros(3), braking
        if publish:
            normalized = np.clip(twist / VELOCITY_FULL_SCALE, -MAX_NORMALIZED, MAX_NORMALIZED)
            twist = normalized * VELOCITY_FULL_SCALE
        self._published_twist = twist
        if robot_odometry is not None and now - robot_odometry[1] <= ODOMETRY_MAX_AGE_S:
            # The robot's own frame; switching between it and the integral jumps the pose.
            self.odometry = np.array(robot_odometry[0], dtype=float)
        elif publish:
            self.odometry = integrate_odometry(self.odometry, twist, dt)
        if arms_out is not None:
            self.transport.send_arms(arms_out)
        if neck_out is not None:
            self.transport.send_neck(neck_out)
        if publish:
            self.transport.send_velocity(*(float(v) for v in normalized))

    def _hand_back_when_still(
        self, now: float, action: str, arms: JointState | None, neck: JointState | None, odometry,
    ) -> None:
        """End app mode once the robot has held still in MOTION for HANDBACK_IDLE_S. Call under ``_lock``.

        Only app mode: the other yields wait for a person, who may be at the remote.
        """
        if self.watch.operator == STOPPED:
            return
        if self.watch.operator != "hand_over" or action != MOTION:
            self._still_at, self._still_since = None, None
            return
        still_s = self._still_for(now, arms, neck, odometry)
        if still_s is not None and still_s >= HANDBACK_IDLE_S:
            self._still_at, self._still_since = None, None
            if self.watch.take_back(f"stood still in {MOTION} for {HANDBACK_IDLE_S:.0f} s in app mode"):
                self._reset()

    def _still_for(self, now: float, arms: JointState | None, neck: JointState | None, odometry) -> float | None:
        """s the joints and odometry have held still, None without a fresh reading of each. Call under ``_lock``.

        The joint states cover only the arms and neck, so a walk shows only
        in the odometry.
        """
        fresh_odometry = odometry is not None and now - odometry[1] <= ODOMETRY_MAX_AGE_S
        if arms is None or neck is None or not fresh_odometry:
            self._still_at, self._still_since = None, None
            return None
        joints = np.concatenate([arms.positions, neck.positions])
        pose = np.asarray(odometry[0], dtype=float)
        if self._still_at is None or not (
            np.all(np.abs(joints - self._still_at[0]) <= STILL_RAD)
            and np.all(np.abs(pose[:2] - self._still_at[1][:2]) <= STILL_M)
            and abs(pose[2] - self._still_at[1][2]) <= STILL_YAW_RAD
        ):
            self._still_at, self._still_since = (joints, pose), now
        return now - self._still_since

    def _judge_stop(
        self, now: float, action: str, arms: JointState | None, neck: JointState | None, odometry,
    ) -> None:
        """One cycle of a stop: start its calls, and settle its outcome. Call under ``_lock``."""
        if self._stopped_at is None:
            if action not in UPRIGHT:
                # No report is no proof it stands either.
                self._end_stop(STOP_NOT_UPRIGHT if action else STOP_UNCONFIRMED)
                return
            self._stopped_at = now
            self._stop_zero_until = now + STOP_ZERO_S
            self.pending_stop = None
            if action == DANCE and not self._stop_full_body:
                self._end_stop(STOP_FULL_BODY)
                return
            if action != PD_STAND:
                self.pending_stop = self._stop_pool.submit(self._stop_motions, action == DANCE, self._stop_full_body)
        still_s = self._still_for(now, arms, neck, odometry)
        playing, failed = None, False
        if self.pending_stop is not None:
            if not self.pending_stop.done():
                return
            playing, failed = self.pending_stop.result()
        if action and action not in UPRIGHT:
            self._end_stop(STOP_NOT_UPRIGHT)
        elif still_s is not None and still_s >= STOP_STEADY_S and now > self._stop_zero_until and action in (MOTION, PD_STAND):
            logger.info("A3: stopped, standing still in %s", action)
            self.stop_outcome = StopOutcome(standing=True)
        elif (
            still_s is not None and still_s < STOP_STEADY_S and playing is False
            and not self._stop_full_body and now - self._stopped_at > STOP_MOVING_S
        ):
            self._end_stop(STOP_FULL_BODY)
        elif now - self._stopped_at > STOP_CONFIRM_S:
            self._end_stop(STOP_REFUSED if failed else STOP_UNCONFIRMED)

    def _end_stop(self, reason: str) -> None:
        logger.warning("A3: not seen standing still after the stop: %s", reason)
        self.stop_outcome = StopOutcome(standing=False, reason=reason)

    def _stop_motions(self, dancing: bool, full_body: bool) -> tuple[bool | None, bool]:
        """Stop what the robot plays: whether an arm motion was playing (None if unknown), and whether a call failed.

        Known to play no arm motion, or to dance, its arms are not reset:
        that moves them to their initial pose, against a dance's balance.
        """
        playing, motion_id, failed = None, "", False
        if not dancing:
            try:
                playing, motion_id = self.rpc.arm_motion()
            except RpcError as exc:
                logger.warning("A3: could not read whether an arm motion plays (%s); resetting it anyway", exc)
            if playing is not False:
                failed = not self._try_stop("arm motion", lambda: self.rpc.reset_arm_motion(motion_id))
        if full_body and playing is not True:
            failed = not self._try_stop("dance", self.rpc.stop_dance) or failed
        return playing, failed

    def _try_stop(self, what: str, call: Callable[[], dict]) -> bool:
        for _ in range(2):
            try:
                call()
                logger.info("A3: asked the robot to stop its %s", what)
                return True
            except RpcError as exc:
                logger.warning("A3: could not stop the robot's %s: %s", what, exc)
        return False

    def _reset(self) -> None:
        """Drop every target and the twist, so each group starts again from where it stands. Call under ``_lock``."""
        self._dropped = {
            group: target if target is not None else self._dropped[group] for group, target in self._targets.items()
        }
        self._targets = dict.fromkeys(GROUP_IDS)
        self._sent = dict.fromkeys(GROUP_IDS)
        self._still_arm = dict.fromkeys(self._still_arm)
        self._moved.clear()
        self._twist_wanted = False
        self._upper_body_wanted = False
        self.twist.cancel()

    def _upper_body(
        self, arms: JointState | None, neck: JointState | None, dt: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The 14 arm and 2 neck targets to publish, each None when not commanded."""
        arms_out = None if arms is None else arms.positions.copy()
        arms_commanded, neck_out = False, None
        for group, indices in GROUP_IDS.items():
            state = neck if group == "head" else arms
            target = self._targets[group]
            if group not in self._held or target is None or state is None:
                self._sent[group] = None
                continue
            measured = state.positions[list(_slice(group))]
            sent = measured if self._sent[group] is None else self._sent[group]
            sent = smooth_toward(sent, target, dt, SMOOTHING_S, MAX_JOINT_SPEED)
            self._sent[group] = sent
            if group == "head":
                neck_out = sent
            else:
                arms_out[list(indices)] = sent
                arms_commanded = True
        if not arms_commanded:
            self._still_arm = dict.fromkeys(self._still_arm)
            return None, neck_out
        for group in self._still_arm:
            if self._sent[group] is not None:
                self._still_arm[group] = None
                continue
            # The arm message carries both arms. The one not commanded is held
            # where it stood when the other started, not where it stands now:
            # a target that follows the measured joints lets the arm sag
            # under gravity, each sample a little lower (2026-12-18, 0.27 rad
            # in 4 s on the left elbow).
            indices = list(GROUP_IDS[group])
            if self._still_arm[group] is None:
                self._still_arm[group] = arms_out[indices].copy()
            arms_out[indices] = self._still_arm[group]
        return arms_out, neck_out

    # ---- motion_player ----------------------------------------------------------
    def _keep_motion_player(self, now: float, stopped: bool, keep: bool) -> None:
        """Stop motion_player when ``stopped``; restart it when not ``keep``. Call under ``_lock``.

        The calls are blocking HTTP, so they run on the RPC thread, one at a
        time, and a failure waits :data:`PLAYER_RETRY_S` before the next try.
        """
        job = self.pending_rpc
        if job is not None:
            if not job.done():
                return
            self.pending_rpc = None
            if (error := job.exception()) is not None:
                self.warn("motion_player", f"A3: motion_player did not answer ({error}); retrying")
                self._rpc_retry_at = now + PLAYER_RETRY_S
        if now < self._rpc_retry_at:
            return
        if stopped and not self.player_stopped:
            self.player_maybe_stopped = True
            self.pending_rpc = self._rpc_pool.submit(self._set_motion_player, True)
        elif not keep and self.player_maybe_stopped:
            # No arm or neck command from here until a new stop succeeds.
            self.player_stopped = False
            self.pending_rpc = self._rpc_pool.submit(self._set_motion_player, False)

    def _set_motion_player(self, stopped: bool) -> None:
        if stopped:
            self.rpc.stop_motion_player()
            with self._lock:
                self.player_stopped = True
            logger.info("A3: motion_player stopped; Solarian commands the arms and neck")
        else:
            self.rpc.start_motion_player()
            with self._lock:
                self.player_maybe_stopped = False
            logger.info("A3: motion_player restarted")

    def _restore_motion_player(self) -> None:
        """Stop the cycle, then restart motion_player if this bridge may have stopped it (on close and at exit)."""
        self.stop()
        job = self.pending_rpc
        if job is not None:
            concurrent.futures.wait([job], timeout=5.0)
        with self._lock:
            self.player_stopped = False
            if not self.player_maybe_stopped:
                return
        try:
            self.rpc.start_motion_player()
        except Exception as exc:  # noqa: BLE001 - a shutdown path; say what to do instead
            logger.error("A3: could not restart motion_player (%s); restart it from Agibot's app", exc)
            return
        with self._lock:
            self.player_maybe_stopped = False
        logger.info("A3: motion_player restarted")


def _slice(group: str) -> range:
    """The group's indices in its transport array: the neck's own, or the arms'."""
    return range(0, 2) if group == "head" else GROUP_IDS[group]


def _fresh(state: JointState | None, now: float) -> JointState | None:
    return state if state is not None and now - state.at <= STATE_MAX_AGE_S else None


def make_bridge(transport_name: str) -> A3Bridge:
    transport = make_transport(transport_name)
    if isinstance(transport, FakeTransport):
        rpc = FakeRpc()
    elif transport.read_only:
        rpc = ReadOnlyRpc()
    else:
        rpc = A3Rpc()
    return A3Bridge(transport, rpc)


REGISTRY = BridgeRegistry(
    "A3",
    make_bridge,
    "/tmp/solarian-a3-bridge.lock",
    locked_transports=frozenset(ROS2_TRANSPORTS),
    exclusive_transports=frozenset(name for name, options in ROS2_TRANSPORTS.items() if not options["read_only"]),
    transport_hint="the deployment's a3_transport",
)
attach = REGISTRY.attach
detach = REGISTRY.detach
