import array
import json
import math

import numpy as np
import pytest

from solarian_agibot_a3.proto import (
    ACTION_INFO_TOPIC,
    LOCOMOTION_TOPIC,
    ActionInfo,
    decode_action_info,
    encode_locomotion,
    escape_topic_part,
    to_octets,
    wrapper_bytes,
    wrapper_topic,
)


def varint(n):
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def key(number, wire):
    return varint(number << 3 | wire)


def length(number, body):
    return key(number, 2) + varint(len(body)) + body


def info(action=None, ext=None, status=None, stage=None):
    body = b""
    if action is not None:
        body += key(1, 0) + varint(action)
    if ext is not None:
        body += length(2, ext.encode())
    if status is not None:
        body += key(3, 0) + varint(status)
    if stage is not None:
        body += length(4, stage)
    return body


HEADER = length(1, key(1, 0) + varint(7) + length(2, b"\x08\x01\x10\x02"))
UNKNOWN_FIELDS = key(9, 0) + varint(300) + key(10, 1) + b"\x00" * 8 + length(11, b"xyz") + key(12, 5) + b"\x00" * 4


# Verbatim from the robot's `ros2 topic list`.
def test_topics_match_the_robots_names():
    assert ACTION_INFO_TOPIC == "/mc/state/action_info/pb_3Aaimdk_2Eprotocol_2EMotionControlActionInfoChannel"
    assert LOCOMOTION_TOPIC == (
        "/motion/control/locomotion_velocity/pb_3Aaimdk_2Eprotocol_2EMotionControlLocomotionVelocityChannel"
    )
    assert wrapper_topic("/a", "B_C") == "/a/pb_3Aaimdk_2Eprotocol_2EB_5FC"


def test_underscore_is_escaped_before_the_escapes_it_introduces():
    assert escape_topic_part("a_b:c.d") == "a_5Fb_3Ac_2Ed"
    assert escape_topic_part("_3A") == "_5F3A"


@pytest.mark.parametrize("number, name", [(210, "MOTION"), (100, "PD_STAND"), (1, "PASSIVE")])
@pytest.mark.parametrize("with_header", [False, True])
def test_pb_action_info(number, name, with_header):
    data = (HEADER if with_header else b"") + length(2, info(number, "", 200, stage=b"\x08\x05"))
    assert decode_action_info("pb", data) == ActionInfo(name, "", "RUNNING")


def test_unknown_fields_before_and_after_are_skipped():
    inner = UNKNOWN_FIELDS + info(210, "ext", 300) + UNKNOWN_FIELDS
    data = UNKNOWN_FIELDS + HEADER + length(2, inner) + UNKNOWN_FIELDS
    assert decode_action_info("pb", data) == ActionInfo("MOTION", "ext", "DONE")


# One message captured from the robot's action_info in PASSIVE, byte for byte.
CAPTURED_STAMP = key(1, 0) + b"\xdf\xdf\x86\xd9\x06" + key(2, 0) + b"\xc1\xba\xe7\xcb\x02"
CAPTURED_HEADER = length(1, length(2, CAPTURED_STAMP) + length(3, b"module_mc"))
CAPTURED_DATA = length(
    2,
    key(1, 0) + varint(1) + key(3, 0) + varint(200) + length(4, length(2, b"ActionStage::default")) + key(5, 0) + varint(1),
)


def test_the_action_info_captured_on_the_robot():
    data = CAPTURED_HEADER + CAPTURED_DATA
    assert data[:2] == b"\x0a\x19" and CAPTURED_DATA[:2] == b"\x12\x1f" and CAPTURED_DATA.endswith(b"\x28\x01")
    assert len(data) == 2 + 0x19 + 2 + 0x1F
    assert decode_action_info("pb", data) == ActionInfo("PASSIVE", "", "RUNNING")


def test_unknown_field_5_is_skipped_whatever_its_wire_type():
    known = key(1, 0) + varint(210) + key(3, 0) + varint(300)
    for field_5 in (
        key(5, 0) + varint(1),
        key(5, 1) + b"\x00" * 8,
        length(5, b"abc"),
        key(5, 5) + b"\x00" * 4,
        key(5, 3) + key(1, 0) + varint(9) + key(6, 3) + key(6, 4) + key(5, 4),  # a group, nested
    ):
        for inner in (field_5 + known, known + field_5):
            assert decode_action_info("pb", length(2, inner)) == ActionInfo("MOTION", "", "DONE")


def test_missing_data_or_fields_are_proto3_defaults():
    assert decode_action_info("pb", b"") == ActionInfo("UNKNOWN", "", "UNKNOWN")
    assert decode_action_info("pb", HEADER) == ActionInfo("UNKNOWN", "", "UNKNOWN")
    assert decode_action_info("pb", length(2, b"")) == ActionInfo("UNKNOWN", "", "UNKNOWN")


def test_unknown_and_negative_enum_numbers_are_named_by_number():
    assert decode_action_info("pb", length(2, info(4242, status=77))) == ActionInfo("UNKNOWN(4242)", "", "UNKNOWN(77)")
    assert decode_action_info("pb", length(2, info((1 << 64) - 1))).current_action == "UNKNOWN(-1)"


def test_repeated_data_merges_last_field_wins():
    data = length(2, info(100, "a")) + length(2, info(210))
    assert decode_action_info("pb", data) == ActionInfo("MOTION", "a", "UNKNOWN")


@pytest.mark.parametrize(
    "data",
    [
        length(2, info(210))[:-1],  # body shorter than its length
        key(2, 2),  # length missing
        key(1, 0) + b"\x80",  # varint cut
        b"\xff" * 11,  # varint too long
        key(9, 1) + b"\x00" * 7,  # 64-bit cut
        key(9, 5) + b"\x00" * 3,  # 32-bit cut
        key(9, 3),  # group never ended
        key(9, 3) + key(8, 4),  # group ended by another number
        key(9, 4),  # end of a group never started
        key(9, 7),  # wire type 7
        b"\x00\x00",  # field number 0
        key(2, 0) + varint(1),  # data with the wrong wire type
        length(2, key(1, 2) + b"\x00"),  # current_action as bytes
        length(2, length(2, b"\xff\xfe")),  # ext_action not UTF-8
    ],
)
def test_invalid_pb_raises_value_error(data):
    with pytest.raises(ValueError):
        decode_action_info("pb", data)


def test_every_truncation_of_a_valid_message_terminates():
    data = HEADER + length(2, info(210, "ext", 200, b"\x08\x01"))
    for end in range(len(data)):
        try:
            decode_action_info("pb", data[:end])
        except ValueError:
            pass


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"data": {"current_action": "MotionControlAction_MOTION", "status": "MotionControlActionStatus_RUNNING"}},
         ActionInfo("MOTION", "", "RUNNING")),
        ({"data": {"current_action": 100, "ext_action": "x", "status": 300}}, ActionInfo("PD_STAND", "x", "DONE")),
        ({"data": {"currentAction": "MOTION", "extAction": "y"}}, ActionInfo("MOTION", "y", "UNKNOWN")),
        ({"data": {"current_action": 9}}, ActionInfo("UNKNOWN(9)", "", "UNKNOWN")),
        ({"header": {}}, ActionInfo("UNKNOWN", "", "UNKNOWN")),
        ({}, ActionInfo("UNKNOWN", "", "UNKNOWN")),
    ],
)
def test_json_action_info(body, expected):
    assert decode_action_info("json", json.dumps(body).encode()) == expected


@pytest.mark.parametrize(
    "data",
    [b"{", b"[]", b'{"data": 3}', b'{"data": {"current_action": true}}', b'{"data": {"current_action": 1.5}}',
     b'{"data": {"ext_action": 3}}', b"\xff", b"[" * 100000, b'{"data":' * 100000],
)
def test_invalid_json_raises_value_error(data):
    with pytest.raises(ValueError):
        decode_action_info("json", data)


def test_other_serialization_types_are_refused():
    with pytest.raises(ValueError):
        decode_action_info("ros2", b"")


def test_locomotion_is_the_devkit_json_shape():
    kind, body = encode_locomotion(0.1, -0.2, 1)
    assert kind == "json"
    assert json.loads(body) == {
        "data": {"mode": 0, "forward_velocity": 0.1, "lateral_velocity": -0.2, "angular_velocity": 1.0}
    }
    assert isinstance(json.loads(body)["data"]["angular_velocity"], float)


def test_locomotion_does_not_clamp_but_refuses_non_finite():
    assert json.loads(encode_locomotion(5, 0, 0)[1])["data"]["forward_velocity"] == 5.0
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            encode_locomotion(0, bad, 0)


def test_octets_round_trip_in_every_shape_rclpy_gives():
    data = bytes(range(256))
    octets = to_octets(data)
    assert octets[:2] == [b"\x00", b"\x01"] and all(len(o) == 1 for o in octets)
    assert wrapper_bytes(octets) == data
    assert wrapper_bytes(data) == data
    assert wrapper_bytes(bytearray(data)) == data
    assert wrapper_bytes(array.array("B", data)) == data
    assert wrapper_bytes(np.frombuffer(data, dtype=np.uint8)) == data
    assert wrapper_bytes(list(data)) == data
    assert wrapper_bytes([]) == b""
