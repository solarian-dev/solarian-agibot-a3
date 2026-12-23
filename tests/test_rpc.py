import io
import json
import os
import socket
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
import urllib.error

import pytest

from solarian_agibot_a3 import rpc as rpc_module
from solarian_agibot_a3.rpc import ALLOWED, DENIED, A3Rpc, FakeRpc, RpcError, RpcRefused


class Recorder:
    def __init__(self, answer=None, error=None):
        self.answer = {} if answer is None else answer
        self.error = error
        self.calls = []

    def __call__(self, url, body, timeout):
        self.calls.append((url, body, timeout))
        if self.error:
            raise self.error
        return self.answer


@pytest.fixture
def post():
    return Recorder()


@pytest.fixture
def rpc(post):
    return A3Rpc(timeout_s=1.5, agent_port=4321, post=post, mdu_host="192.0.2.12")


@pytest.mark.parametrize(
    "call, url, body",
    [
        (lambda r: r.stop_motion_player(), "http://127.0.0.1:50080/json/stop_app", {"app_name": "motion_player"}),
        (lambda r: r.start_motion_player(), "http://127.0.0.1:50080/json/start_app", {"app_name": "motion_player"}),
        (lambda r: r.get_agent_properties(),
         "http://127.0.0.1:4321/rpc/aimdk.protocol.AgentControlService/GetAgentPropertiesRequest",
         {"property_ids": [2]}),
    ],
)
def test_each_allowed_call_builds_its_exact_url_and_body(rpc, post, call, url, body):
    call(rpc)
    assert post.calls == [(url, body, 1.5)]


def test_only_the_robots_own_endpoints_are_ever_addressed(rpc, post):
    rpc.stop_motion_player()
    rpc.start_motion_player()
    rpc.get_agent_properties()
    assert all(u.startswith("http://127.0.0.1:") for u, _, _ in post.calls)
    rpc.arm_motion()
    rpc.reset_arm_motion("")
    rpc.stop_dance()
    assert len(post.calls) == len(ALLOWED) and all(u.startswith("http://192.0.2.12:") for u, _, _ in post.calls[3:])


MOTION_COMMAND = "http://192.0.2.12:56444/rpc/aimdk.protocol.MotionCommandService"


def test_a_stop_calls_the_motion_computer_as_its_docs_say(rpc, post):
    rpc.arm_motion()
    rpc.reset_arm_motion("speech_10s")
    rpc.stop_dance()
    assert post.calls == [
        (f"{MOTION_COMMAND}/GetMotionStatus", {}, 1.0),
        (f"{MOTION_COMMAND}/SendMotionCommand",
         {"motion_id": "speech_10s", "duration_ms": 0, "cmd_end": False, "cmd_pause": False, "cmd_reset": True,
          "cmd_repeat": False}, 1.0),
        ("http://192.0.2.12:52893/rpc/aimdk.protocol.SkillPilotService/SkillPackage",
         {"source": "custom", "command": "Stop", "path": "", "session_id": ""}, 1.0),
    ]


@pytest.mark.parametrize(
    "service, method, payload",
    [
        ("MotionCommandService", "SendMotionCommand", {"motion_id": "speech_10s", "cmd_reset": False}),
        ("MotionCommandService", "SendMotionCommand", {"motion_id": "speech_10s"}),
        ("SkillPilotService", "SkillPackage", {"command": "Start", "path": "/x"}),
        ("SkillPilotService", "SkillPackage", {"command": "Pause"}),
        ("SkillPilotService", "PlayEmoticon", {}),
        ("MotionControlMotionService", "StopMotion", {}),
    ],
)
def test_the_motion_computer_is_never_asked_to_move_the_robot(rpc, post, service, method, payload):
    with pytest.raises(RpcRefused):
        rpc.call(service, method, payload)
    assert post.calls == []


@pytest.mark.parametrize(
    "answer, playing",
    [
        ({"status": "OPERATING", "motion_id": "wave"}, (True, "wave")),
        ({"status": "MotionStatus_PAUSE", "motion_id": "wave"}, (True, "wave")),
        ({"status": "IDLE", "motion_id": ""}, (False, "")),
        ({"status": 2}, (None, "")),
        ({}, (None, "")),
    ],
)
def test_an_answer_that_does_not_say_whether_a_motion_plays_is_unknown(answer, playing):
    assert A3Rpc(post=Recorder(answer=answer), mdu_host="192.0.2.12").arm_motion() == playing


def test_a_reset_the_robot_says_failed_is_an_error():
    with pytest.raises(RpcError, match="failed"):
        A3Rpc(
            post=Recorder(answer={"header": {"code": "0"}, "state": "CommonState_FAILURE"}), mdu_host="192.0.2.12",
        ).reset_arm_motion("")


SERVICES = ["MotionControlActionService", "McActionService", "EmApp", "HalCameraService", "AgentControlService"]


@pytest.mark.parametrize("method", sorted(DENIED))
@pytest.mark.parametrize("service", SERVICES)
def test_denied_methods_are_refused_on_any_service_before_any_io(rpc, post, service, method):
    with pytest.raises(RpcRefused, match="never called"):
        rpc.call(service, method, {})
    assert post.calls == []


def test_denied_list_covers_the_known_dangerous_calls():
    assert {"SetAction", "OTAExecuteBashCommand", "FactoryReset", "ShutDownDevice", "RebootRobot",
            "DeleteResource", "SetBmsMosfeCommand", "SetFallCheck"} <= DENIED.keys()


@pytest.mark.parametrize(
    "service, method",
    [("HalCameraService", "EnableCameraImgTopic"), ("AgentControlService", "SetAgentPropertiesRequest")],
)
def test_the_writes_a_person_makes_are_refused_before_any_io(rpc, post, service, method):
    assert (service, method) not in ALLOWED
    with pytest.raises(RpcRefused, match="a person does"):
        rpc.call(service, method, {"contents": {"properties": {"2": "only_voice"}}})
    assert post.calls == []
    assert not hasattr(A3Rpc, "enable_camera") and not hasattr(A3Rpc, "set_agent_run_mode")


@pytest.mark.parametrize(
    "service, method",
    [
        ("MotionControlActionService", "GetAction"),
        ("HalPowerService", "ResetPower"),
        ("RobotSettingService", "ResetRobot"),
        ("EmApp", "GetAllAppInfos"),
        ("HalCameraService", "SetAgentPropertiesRequest"),
        ("AgentControlService", "EnableCameraImgTopic"),
        ("emapp", "stop_app"),
    ],
)
def test_calls_off_the_allow_list_are_refused_before_any_io(rpc, post, service, method):
    with pytest.raises(RpcRefused):
        rpc.call(service, method, {})
    assert post.calls == []


@pytest.mark.parametrize("payload", [{"app_name": "agent"}, {}, {"app_name": "motion_player", "x": 1}])
def test_the_app_manager_is_only_asked_about_motion_player(rpc, post, payload):
    with pytest.raises(RpcRefused):
        rpc.call("EmApp", "stop_app", payload)
    assert post.calls == []


def test_agent_calls_need_the_port(post):
    rpc = A3Rpc(post=post)
    with pytest.raises(RpcError, match="agent_port"):
        rpc.get_agent_properties()
    rpc.stop_motion_player()
    assert [u for u, _, _ in post.calls] == ["http://127.0.0.1:50080/json/stop_app"]


@pytest.mark.parametrize(
    "error, match",
    [
        (urllib.error.HTTPError("u", 500, "Internal", {}, io.BytesIO()), "HTTP 500"),
        (urllib.error.URLError("refused"), "could not be called"),
        (TimeoutError("timed out"), "could not be called"),
        (socket.timeout("timed out"), "could not be called"),
        (ConnectionRefusedError(), "could not be called"),
        (json.JSONDecodeError("bad", "x", 0), "could not be called"),
    ],
)
def test_transport_errors_become_rpc_errors_naming_the_endpoint(error, match):
    rpc = A3Rpc(post=Recorder(error=error))
    with pytest.raises(RpcError, match=match) as info:
        rpc.stop_motion_player()
    assert "127.0.0.1:50080/json/stop_app" in str(info.value)
    assert not isinstance(info.value, RpcRefused)


@pytest.mark.parametrize(
    "answer", [{"header": {"code": 3, "msg": "busy"}}, {"response": {"header": {"code": 3, "msg": "busy"}}}]
)
def test_nonzero_header_code_raises_with_code_and_msg(answer):
    rpc = A3Rpc(post=Recorder(answer=answer))
    with pytest.raises(RpcError, match="code 3: busy"):
        rpc.stop_motion_player()


@pytest.mark.parametrize(
    "answer",
    [{}, {"header": {"code": 0}}, {"header": {"code": "0", "msg": ""}}, {"response": {"header": {}}}, {"body": "ok"},
     {"response": "ok"}],
)
def test_zero_or_missing_codes_return_the_answer(answer):
    assert A3Rpc(post=Recorder(answer=answer)).stop_motion_player() == answer


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.text.encode()


@pytest.mark.parametrize(
    "text, answer", [("", {}), ('{"header": {"code": 0}}', {"header": {"code": 0}}), ("ok", {"body": "ok"}),
                     ("[1]", {"body": [1]})],
)
def test_default_post_sends_json_with_the_timeout(monkeypatch, text, answer):
    seen = []

    def urlopen(request, timeout):
        seen.append((request.full_url, request.get_method(), request.get_header("Content-type"),
                     json.loads(request.data), timeout))
        return FakeResponse(text)

    monkeypatch.setattr(rpc_module._OPENER, "open", urlopen)
    assert A3Rpc(timeout_s=0.7).start_motion_player() == answer
    assert seen == [("http://127.0.0.1:50080/json/start_app", "POST", "application/json",
                     {"app_name": "motion_player"}, 0.7)]


def test_default_post_timeouts_become_rpc_errors(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.URLError(socket.timeout("timed out"))

    monkeypatch.setattr(rpc_module._OPENER, "open", urlopen)
    with pytest.raises(RpcError, match="127.0.0.1:50080"):
        A3Rpc().stop_motion_player()


def test_fake_rpc_records_every_call_and_has_the_same_methods():
    fake = FakeRpc()
    assert fake.stop_motion_player() == {}
    fake.start_motion_player()
    assert fake.get_agent_properties() == {}
    assert fake.calls == [
        ("stop_motion_player", ()),
        ("start_motion_player", ()),
        ("get_agent_properties", ()),
    ]
    public = {n for n in dir(A3Rpc) if not n.startswith("_")} - {"call"}
    assert public <= {n for n in dir(FakeRpc) if not n.startswith("_")}


def test_fake_rpc_does_no_io(monkeypatch):
    def urlopen(*args, **kwargs):
        raise AssertionError("FakeRpc did I/O")

    monkeypatch.setattr(rpc_module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(rpc_module._OPENER, "open", urlopen)
    fake = FakeRpc()
    fake.stop_motion_player()
    fake.start_motion_player()


def test_the_module_names_no_other_host_and_no_mqtt():
    source = open(rpc_module.__file__).read()
    assert "10.42." not in source and "192.168." not in source and "1883" not in source
    assert rpc_module.HOST == "127.0.0.1"


def test_a_stop_without_the_motion_computers_address_fails_and_sends_nothing(post):
    rpc = A3Rpc(post=post)
    for call in (rpc.arm_motion, lambda: rpc.reset_arm_motion(""), rpc.stop_dance):
        with pytest.raises(RpcError, match="a3_mdu_host"):
            call()
    assert post.calls == []


class LocalService(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "http://198.51.100.1:9/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b'{"header": {"code": 0}}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_service():
    server = HTTPServer(("127.0.0.1", 0), LocalService)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_the_default_post_ignores_proxy_settings(local_service):
    # A fresh interpreter with a proxy set before the module loads; the proxy
    # is a closed port, so going through it would fail the call.
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env.update(http_proxy="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9", all_proxy="http://127.0.0.1:9")
    script = (
        "import sys, urllib.request; from solarian_agibot_a3 import rpc; "
        "assert urllib.request.getproxies().get('http'); "
        "print(rpc._urllib_post(sys.argv[1] + '/json/stop_app', {}, 2.0))"
    )
    result = subprocess.run([sys.executable, "-c", script, local_service], env=env, capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "{'header': {'code': 0}}"


def test_redirects_are_not_followed_and_become_rpc_errors(local_service):
    rpc = A3Rpc(post=lambda url, body, timeout: rpc_module._urllib_post(local_service + "/redirect", body, timeout))
    with pytest.raises(RpcError, match="HTTP 302"):
        rpc.stop_motion_player()


@pytest.mark.parametrize(
    "answer, mode",
    [
        ({"header": {"code": "0"}, "contents": {"properties": {"2": "normal"}}}, "normal"),
        ({"contents": {"properties": {"2": "only_voice"}}}, "only_voice"),
        ({"header": {"code": "0", "msg": "Get agent properties successfully"}}, None),
        ({"contents": {"properties": {"1": "es"}}}, None),
        ({"contents": "odd"}, None),
    ],
)
def test_the_run_mode_is_read_from_the_answer_the_robot_gives(answer, mode):
    rpc = A3Rpc(agent_port=4321, post=lambda url, body, timeout: answer)
    assert rpc.agent_run_mode() == mode
