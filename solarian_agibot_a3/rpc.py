"""The few local HTTP JSON services of the A3 that Solarian calls.

Solarian runs on the robot's HDU, and every call goes to ``127.0.0.1`` there:
the app manager, to stop and restore ``motion_player`` (which otherwise
fights arm and neck commands), and Agibot's assistant, whose run mode is only
read. Only the pairs in :data:`ALLOWED` are ever sent; :data:`DENIED` names
the dangerous ones with the reason they are never sent. Nothing here changes
the robot's motion action: a person does that.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable

HOST = "127.0.0.1"
APP_MANAGER_PORT = 50080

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


class A3Rpc:
    """HTTP JSON calls to the robot's own services on ``127.0.0.1``.

    ``agent_port`` is the port of Agibot's ``AgentControlService``. It has no
    default: it comes from the deployment (ASSUMPTION: the port is not
    documented), and the assistant calls fail until it is set. ``post``
    replaces the HTTP request in the tests.
    """

    def __init__(self, timeout_s: float = 2.0, agent_port: int | None = None, post: Post | None = None):
        self.timeout_s = timeout_s
        self.agent_port = agent_port
        self.post = post or _urllib_post

    def _url(self, service: str, method: str) -> str:
        if service == "EmApp":
            return f"http://{HOST}:{APP_MANAGER_PORT}/json/{method}"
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
        url = self._url(service, method)
        try:
            answer = self.post(url, payload, self.timeout_s)
        except urllib.error.HTTPError as exc:
            raise RpcError(f"{url} answered HTTP {exc.code}: {exc.reason}") from exc
        except (OSError, ValueError) as exc:
            # URLError, timeouts and refused connections are all OSError.
            raise RpcError(f"{url} could not be called: {exc}") from exc
        code, msg = _header_code(answer)
        if code:
            raise RpcError(f"{url} answered code {code}: {msg}")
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

    def stop_motion_player(self) -> dict:
        self.calls.append(("stop_motion_player", ()))
        return {}

    def start_motion_player(self) -> dict:
        self.calls.append(("start_motion_player", ()))
        return {}

    def get_agent_properties(self) -> dict:
        self.calls.append(("get_agent_properties", ()))
        return {}

    def agent_run_mode(self) -> str | None:
        return _run_mode(self.get_agent_properties())
