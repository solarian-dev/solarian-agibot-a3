"""The two A3 messages Solarian reads and writes, without protobuf.

The A3 publishes its protobuf messages over ROS 2 wrapped in
``ros2_plugin_proto/msg/RosMsgWrapper`` (``serialization_type``, ``context``,
``data``) on topics whose last part names the message type. Solarian reads
the current action (``MotionControlActionInfoChannel``) and sends walking
velocities (``MotionControlLocomotionVelocityChannel``); for that a minimal
reader of the protobuf wire format is enough, so the plugin needs neither the
protobuf package nor Agibot's ``.proto`` files.

The field numbers come from Agibot's A3 DevKit 3.1 proto definitions:

- ``MotionControlActionInfoChannel { Header header = 1; MotionControlActionInfo data = 2; }``
- ``MotionControlActionInfo { MotionControlAction current_action = 1;
  string ext_action = 2; MotionControlActionStatus status = 3;
  MotionControlActionStep stage = 4; }``

Observed on the robot (``action_info`` as ``pb``, 20 Hz, in PASSIVE):
``header`` = 1, ``data`` = 2, ``current_action`` = 1 reading 1 (PASSIVE in
the DevKit enum, consistent with a robot nobody had switched to a mode),
``status`` = 3 reading 200 (RUNNING in the DevKit enum), ``stage`` = 4 (a message whose field 2
is the description string), and a varint field 5 the DevKit proto does not
have, so unknown fields must be skipped. ``ext_action`` was absent.

ASSUMPTION: ``ext_action`` = 2 comes from the DevKit only; the field was
absent in the capture.

ASSUMPTION: the other enum numbers, MOTION = 210 and PD_STAND = 100 among
them, come from the DevKit only; the robot has not been seen reporting them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

#: ``MotionControlAction`` numbers and names.
ACTIONS: dict[int, str] = {
    0: "UNKNOWN",
    1: "PASSIVE",
    2: "DAMPING",
    100: "PD_STAND",
    200: "LOCOMOTION",
    210: "MOTION",
    220: "AVATAR",
    250: "DANCE",
    300: "SIT_DOWN",
    350: "STAND_UP",
    400: "LIE_DOWN",
    450: "GET_UP",
    500: "PACKAGE_LIE_DOWN",
    550: "PACKAGE_GET_UP",
    5000: "USE_EXT_CMD",
}

#: ``MotionControlActionStatus`` numbers and names.
ACTION_STATUS: dict[int, str] = {0: "UNKNOWN", 100: "PREPARE", 200: "RUNNING", 300: "DONE"}

_ACTION_PREFIX = "MotionControlAction_"
_STATUS_PREFIX = "MotionControlActionStatus_"

_VARINT, _I64, _LEN, _START_GROUP, _END_GROUP, _I32 = 0, 1, 2, 3, 4, 5


def escape_topic_part(text: str) -> str:
    """``text`` as one part of a ROS 2 name, escaped the way AimRT's ROS 2 plugin does."""
    return text.replace("_", "_5F").replace(":", "_3A").replace(".", "_2E")


def wrapper_topic(base: str, message: str) -> str:
    """The topic that carries ``aimdk.protocol.<message>`` as protobuf on ``base``."""
    return base + "/" + escape_topic_part("pb:aimdk.protocol." + message)


ACTION_INFO_TOPIC = wrapper_topic("/mc/state/action_info", "MotionControlActionInfoChannel")
LOCOMOTION_TOPIC = wrapper_topic("/motion/control/locomotion_velocity", "MotionControlLocomotionVelocityChannel")


@dataclass(frozen=True)
class ActionInfo:
    """The robot's motion action as it reports it, by name.

    A number the plugin does not know reads ``UNKNOWN(<n>)``.
    """

    current_action: str
    ext_action: str
    status: str


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if pos >= len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
    raise ValueError("varint longer than 10 bytes")


def _field(data: bytes, pos: int, depth: int = 0) -> tuple[int, int, int | bytes, int]:
    """The field at ``pos``: number, wire type, its varint or bytes, and where the next starts.

    A group (wire types 3 and 4, legacy proto2) reads as the bytes between its
    start and end markers, so an unknown one is skipped whole.
    """
    key, pos = _varint(data, pos)
    number, wire = key >> 3, key & 7
    if number == 0:
        raise ValueError("field number 0")
    if wire == _START_GROUP:
        if depth >= 100:
            raise ValueError("groups nested too deep")
        start = pos
        while True:
            if pos >= len(data):
                raise ValueError(f"unterminated group {number}")
            end = pos
            inner, inner_wire, _, pos = _field(data, pos, depth + 1)
            if inner_wire == _END_GROUP:
                if inner != number:
                    raise ValueError(f"group {number} ended by {inner}")
                return number, wire, data[start:end], pos
    if wire == _END_GROUP:
        if depth == 0:
            raise ValueError(f"end of group {number} outside a group")
        return number, wire, b"", pos
    if wire == _VARINT:
        value, pos = _varint(data, pos)
    elif wire in (_I64, _I32):
        end = pos + (8 if wire == _I64 else 4)
        if end > len(data):
            raise ValueError(f"truncated fixed-size field {number}")
        value, pos = data[pos:end], end
    elif wire == _LEN:
        size, pos = _varint(data, pos)
        end = pos + size
        if end > len(data):
            raise ValueError(f"truncated field {number}")
        value, pos = data[pos:end], end
    else:
        raise ValueError(f"unsupported wire type {wire} in field {number}")
    return number, wire, value, pos


def _fields(data: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    """Each field of one message: number, wire type, and its varint or bytes."""
    pos = 0
    while pos < len(data):
        number, wire, value, pos = _field(data, pos)
        yield number, wire, value


def _expect(number: int, wire: int, expected: int) -> None:
    if wire != expected:
        raise ValueError(f"field {number} has wire type {wire}, expected {expected}")


def _enum_name(names: dict[int, str], value: int) -> str:
    # Enums are int32: negative numbers arrive as 64-bit two's complement varints.
    if value >= 1 << 63:
        value -= 1 << 64
    return names.get(value, f"UNKNOWN({value})")


def _decode_pb(data: bytes) -> ActionInfo:
    # Repeated occurrences of an embedded message merge, which is parsing them joined.
    parts = []
    for number, wire, value in _fields(data):
        if number == 2:
            _expect(number, wire, _LEN)
            parts.append(value)
    info = b"".join(parts)
    action, ext_action, status = 0, "", 0
    for number, wire, value in _fields(info):
        if number == 1:
            _expect(number, wire, _VARINT)
            action = value
        elif number == 2:
            _expect(number, wire, _LEN)
            try:
                ext_action = value.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"ext_action is not UTF-8: {exc}") from None
        elif number == 3:
            _expect(number, wire, _VARINT)
            status = value
    return ActionInfo(_enum_name(ACTIONS, action), ext_action, _enum_name(ACTION_STATUS, status))


def _json_enum(value, names: dict[int, str], prefix: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"not an enum value: {value!r}")
    if isinstance(value, int):
        return names.get(value, f"UNKNOWN({value})")
    return value.removeprefix(prefix)


def _decode_json(data: bytes) -> ActionInfo:
    try:
        message = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid JSON: {exc!r}") from None
    if not isinstance(message, dict):
        raise ValueError("the message is not a JSON object")
    info = message.get("data") or {}
    if not isinstance(info, dict):
        raise ValueError("data is not a JSON object")

    # ASSUMPTION: AimRT keeps the proto field names; the lowerCamelCase ones of
    # proto3 JSON are read too in case it does not.
    def field(name: str, camel: str, default):
        return info.get(name, info.get(camel, default))

    ext_action = field("ext_action", "extAction", "")
    if not isinstance(ext_action, str):
        raise ValueError(f"ext_action is not a string: {ext_action!r}")
    return ActionInfo(
        _json_enum(field("current_action", "currentAction", 0), ACTIONS, _ACTION_PREFIX),
        ext_action,
        _json_enum(field("status", "status", 0), ACTION_STATUS, _STATUS_PREFIX),
    )


def decode_action_info(serialization_type: str, data: bytes) -> ActionInfo:
    """A ``MotionControlActionInfoChannel`` as ``pb`` or ``json``; ValueError if it does not parse."""
    if serialization_type == "pb":
        return _decode_pb(bytes(data))
    if serialization_type == "json":
        return _decode_json(bytes(data))
    raise ValueError(f"unsupported serialization type {serialization_type!r}")


def encode_locomotion(forward: float, lateral: float, angular: float) -> tuple[str, bytes]:
    """A ``MotionControlLocomotionVelocityChannel``: serialization type and body.

    Velocities are on the robot's [-1, 1] scale; this does not clamp them.
    ASSUMPTION: the body (``mode`` 0 and the three ``*_velocity`` fields)
    and the ``json`` serialization type come from Agibot's DevKit example
    ``examples/mc/walk.py`` only. The topic's name and the SDK map say ``pb``;
    whether AimRT accepts a JSON wrapper there must be checked on the robot
    first, or walking silently does nothing.
    """
    velocities = [float(forward), float(lateral), float(angular)]
    if not all(math.isfinite(v) for v in velocities):
        raise ValueError(f"velocities must be finite: {velocities}")
    body = {
        "data": {
            "mode": 0,
            "forward_velocity": velocities[0],
            "lateral_velocity": velocities[1],
            "angular_velocity": velocities[2],
        }
    }
    return "json", json.dumps(body).encode()


def wrapper_bytes(octets: bytes | bytearray | Iterable) -> bytes:
    """``RosMsgWrapper.data`` as bytes: rclpy gives a list of 1-byte ``bytes``, or an array of ints."""
    if isinstance(octets, (bytes, bytearray, memoryview)):
        return bytes(octets)
    items = list(octets)
    if items and isinstance(items[0], (bytes, bytearray)):
        return b"".join(items)
    return bytes(items)


def to_octets(data: bytes) -> list[bytes]:
    """``data`` as rclpy takes it for an ``octet[]`` field, as the DevKit example assigns it."""
    return [bytes([b]) for b in data]
