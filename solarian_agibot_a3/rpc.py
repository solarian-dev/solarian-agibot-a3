"""The few HTTP JSON services of the A3 that Solarian calls.

Solarian runs on the robot's HDU. On it (``127.0.0.1``) it calls the app
manager, to stop and restore ``motion_player`` (which otherwise fights arm
and neck commands), and Agibot's assistant, whose run mode is only read. On
the motion computer (``mdu_host``) it calls the motion services, only to
stop a motion: :meth:`A3Rpc.call` refuses to start one. Only the pairs in
:data:`ALLOWED` are ever sent; :data:`DENIED` names the dangerous ones with
the reason they are never sent. Nothing here changes the robot's motion
action: a person does that.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable

HOST = "127.0.0.1"
APP_MANAGER_PORT = 50080
#: The ports of the motion computer (MDU), reached from the HDU only.
MDU_PORTS = {"MotionCommandService": 56444, "SkillPilotService": 52893}
#: s for a call that is part of a stop: a person is waiting for it.
STOP_TIMEOUT_S = 1.0

MOTION_PLAYER = "motion_player"

#: ``(service, method)`` pairs :meth:`A3Rpc.call` sends.
ALLOWED: frozenset[tuple[str, str]] = frozenset(
    {
        ("EmApp", "stop_app"),
        # ASSUMPTION: the restore is json/start_app with the same body; only
        # stop_app is documented. EmAppService StartApp is the documented
        # alternative if this one fails on the robot.
        ("EmApp", "start_app"),
        ("AgentControlService", "GetAgentPropertiesRequest"),
        ("MotionCommandService", "GetMotionStatus"),
        ("MotionCommandService", "SendMotionCommand"),
        ("SkillPilotService", "SkillPackage"),
    }
)

#: Methods refused on any service, checked before :data:`ALLOWED`.
DENIED: dict[str, str] = {
    "SetAction": "Solarian never changes the robot's action; a person does",
    "OTAExecuteBashCommand": "runs a shell command as root on the robot",
    "FactoryReset": "erases the robot's settings",
    "ShutDownDevice": "powers the robot off, possibly while it stands",
    "RebootRobot": "restarts the robot, possibly while it stands",
    "DeleteResource": "deletes the robot's motions and media",
    "SetBmsMosfeCommand": "switches the battery's power output",
    "SetFallCheck": "changes the robot's fall protection",
    "EnableCameraImgTopic": "Solarian never turns a camera's images on; a person does",
    "SetAgentPropertiesRequest": "Solarian never changes the assistant's settings; a person does",
}

#: ``AgentControlService`` property key of the assistant's run mode (Agibot's
#: A3 developer guide, microphone page). The modes it documents: ``only_voice``
#: cuts the assistant off after its noise reduction (no wake word, no answers),
#: ``normal`` is the robot's own. The X2's ``no_voice`` is not documented for
#: the A3. A change takes effect after the robot restarts, so a person makes
#: it, not Solarian.
RUN_MODE_KEY = "2"

Post = Callable[[str, dict, float], dict]


class RpcError(Exception):
    """A local service could not be reached or answered with an error."""


class RpcRefused(RpcError):
    """A call Solarian never makes; nothing was sent."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuses redirects, so a call never leaves the address it was sent to."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# No proxy whatever the environment says (http_proxy would otherwise send
# 127.0.0.1 calls to another host), and redirects become HTTPError.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _urllib_post(url: str, body: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with _OPENER.open(request, timeout=timeout_s) as response:
        text = response.read().decode("utf-8", errors="replace")
    if not text.strip():
        return {}
    # ASSUMPTION: the services answer JSON objects; the app manager's answer
    # has not been seen, so anything else is kept as the raw body.
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        return {"body": text}
    return answer if isinstance(answer, dict) else {"body": answer}


def _header_code(answer: dict) -> tuple[object, str]:
    # ASSUMPTION: AimRT JSON answers carry the result in ``header`` or in
    # ``response.header`` ({"code": int, "msg": str}); both are checked.
    for holder in (answer, answer.get("response")):
        header = holder.get("header") if isinstance(holder, dict) else None
        if isinstance(header, dict) and header.get("code") not in (None, 0, "0"):
            return header["code"], str(header.get("msg", ""))
    return 0, ""


def _arm_motion(answer: dict) -> tuple[bool | None, str]:
    """Whether an arm motion plays (None if the answer does not say), and its id.

    ASSUMPTION: the A3's answer is the A2's, the only one documented:
    ``{"status": "IDLE" | "START" | "OPERATING" | "PAUSE" | "STOP", "motion_id": ...}``,
    the name possibly prefixed by its enum's, as ``CommonState_SUCCESS`` is.
    """
    status, motion_id = answer.get("status"), answer.get("motion_id")
    name = status.rsplit("_", 1)[-1] if isinstance(status, str) else None
    playing = True if name in ("START", "OPERATING", "PAUSE") else False if name in ("IDLE", "STOP") else None
    return playing, motion_id if isinstance(motion_id, str) else ""


class A3Rpc:
    """HTTP JSON calls to the robot's own services.

    ``agent_port`` is the port of Agibot's ``AgentControlService``. It has no
    default: it comes from the deployment (ASSUMPTION: the port is not
    documented), and the assistant calls fail until it is set. ``mdu_host``,
    the motion computer's address, comes from the deployment too, and the
    calls that stop a motion fail until it is set. ``post``
    replaces the HTTP request in the tests.
    """

    def __init__(self, timeout_s: float = 2.0, agent_port: int | None = None, post: Post | None = None,
                 mdu_host: str | None = None):
        self.timeout_s = timeout_s
        self.agent_port = agent_port
        self.mdu_host = mdu_host
        self.post = post or _urllib_post

    def _url(self, service: str, method: str) -> str:
        if service == "EmApp":
            return f"http://{HOST}:{APP_MANAGER_PORT}/json/{method}"
        if service in MDU_PORTS:
            if self.mdu_host is None:
                raise RpcError("The address of the A3's motion computer is not set: set the deployment's a3_mdu_host.")
            return f"http://{self.mdu_host}:{MDU_PORTS[service]}/rpc/aimdk.protocol.{service}/{method}"
        if self.agent_port is None:
            raise RpcError(
                "The port of the A3's AgentControlService is not set: pass agent_port "
                "(the robot's 127.0.0.1 port of that service)."
            )
        return f"http://{HOST}:{self.agent_port}/rpc/aimdk.protocol.{service}/{method}"

    def call(self, service: str, method: str, payload: dict) -> dict:
        """Send one allowed call and return its answer; refused calls send nothing."""
        if method in DENIED:
            raise RpcRefused(f"{service}/{method} is never called: {DENIED[method]}.")
        if (service, method) not in ALLOWED:
            raise RpcRefused(f"{service}/{method} is not one of the calls Solarian makes.")
        if service == "EmApp" and payload != {"app_name": MOTION_PLAYER}:
            raise RpcRefused(f"The app manager is only asked about {MOTION_PLAYER}, not {payload!r}.")
        if method == "SendMotionCommand" and payload.get("cmd_reset") is not True:
            raise RpcRefused("Solarian only resets the robot's own arm motions; it never plays one.")
        if method == "SkillPackage" and payload.get("command") != "Stop":
            raise RpcRefused("Solarian only stops the robot's dances; it never starts one.")
        url = self._url(service, method)
        try:
            answer = self.post(url, payload, STOP_TIMEOUT_S if service in MDU_PORTS else self.timeout_s)
        except urllib.error.HTTPError as exc:
            raise RpcError(f"{url} answered HTTP {exc.code}: {exc.reason}") from exc
        except (OSError, ValueError) as exc:
            # URLError, timeouts and refused connections are all OSError.
            raise RpcError(f"{url} could not be called: {exc}") from exc
        code, msg = _header_code(answer)
        if code:
            raise RpcError(f"{url} answered code {code}: {msg}")
        if answer.get("state") == "CommonState_FAILURE":
            raise RpcError(f"{url} answered that it failed")
        return answer

    def stop_motion_player(self) -> dict:
        """Stop Agibot's ``motion_player``, which otherwise overrides arm and neck commands."""
        return self.call("EmApp", "stop_app", {"app_name": MOTION_PLAYER})

    def start_motion_player(self) -> dict:
        """Start ``motion_player`` again, as the robot runs normally.

        ASSUMPTION: ``json/start_app`` with the ``stop_app`` body. Every
        restore depends on it.
        """
        return self.call("EmApp", "start_app", {"app_name": MOTION_PLAYER})

    def arm_motion(self) -> tuple[bool | None, str]:
        """Whether one of the robot's own arm motions plays (None if unknown), and its id."""
        return _arm_motion(self.call("MotionCommandService", "GetMotionStatus", {}))

    def reset_arm_motion(self, motion_id: str) -> dict:
        """Stop the arm motion that plays at once and return the arms to their initial pose.

        ASSUMPTION: with an empty ``motion_id`` it resets whatever plays; the
        docs define ``cmd_reset`` as resetting the current motion.
        """
        return self.call("MotionCommandService", "SendMotionCommand", {
            "motion_id": motion_id, "duration_ms": 0,
            "cmd_end": False, "cmd_pause": False, "cmd_reset": True, "cmd_repeat": False,
        })

    def stop_dance(self) -> dict:
        """Stop a dance, a full-body motion. Agibot does not say what pose it ends in.

        ASSUMPTION: an empty ``session_id`` means the dance that plays. Only
        its start answers with the id, which the app keeps.
        """
        return self.call("SkillPilotService", "SkillPackage", {
            "source": "custom", "command": "Stop", "path": "", "session_id": "",
        })

    def get_agent_properties(self) -> dict:
        """The assistant's run mode property, as the service answers it.

        Observed: an empty request answers no properties; this one, the
        guide's, answers ``{"contents": {"properties": {"2": "normal"}}}``.
        """
        return self.call("AgentControlService", "GetAgentPropertiesRequest", {"property_ids": [int(RUN_MODE_KEY)]})

    def agent_run_mode(self) -> str | None:
        """The assistant's run mode (``normal``, ``only_voice``...), None if the answer has none."""
        return _run_mode(self.get_agent_properties())


def _run_mode(answer: dict) -> str | None:
    contents = answer.get("contents")
    properties = contents.get("properties") if isinstance(contents, dict) else None
    mode = properties.get(RUN_MODE_KEY) if isinstance(properties, dict) else None
    return mode if isinstance(mode, str) else None


class FakeRpc:
    """Stands in for :class:`A3Rpc` with the fake transport: records each call in ``calls``, sends nothing."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []
        self.mdu_host: str | None = None
        #: What :meth:`arm_motion` answers.
        self.playing: tuple[bool | None, str] = (False, "")

    def stop_motion_player(self) -> dict:
        self.calls.append(("stop_motion_player", ()))
        return {}

    def start_motion_player(self) -> dict:
        self.calls.append(("start_motion_player", ()))
        return {}

    def arm_motion(self) -> tuple[bool | None, str]:
        self.calls.append(("arm_motion", ()))
        return self.playing

    def reset_arm_motion(self, motion_id: str) -> dict:
        self.calls.append(("reset_arm_motion", (motion_id,)))
        self.playing = (False, "")
        return {}

    def stop_dance(self) -> dict:
        self.calls.append(("stop_dance", ()))
        return {}

    def get_agent_properties(self) -> dict:
        self.calls.append(("get_agent_properties", ()))
        return {}

    def agent_run_mode(self) -> str | None:
        return _run_mode(self.get_agent_properties())
