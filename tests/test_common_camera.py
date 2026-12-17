import threading
import time

import numpy as np
import pytest

from solarian_agibot_a3.common.camera import LatestFrame, rotate


def test_the_latest_frame_and_its_age():
    latest = LatestFrame()
    latest.push(b"one")
    latest.push(b"two")

    frame, age = latest.get("the robot's ros2:rgb_head camera")

    assert frame == b"two"
    assert 0.0 <= age < 0.5


def test_a_read_waits_for_the_first_frame():
    latest = LatestFrame()
    threading.Timer(0.05, latest.push, args=(b"late",)).start()

    assert latest.get("the robot's camera", timeout_s=2.0)[0] == b"late"


def test_no_frame_in_time_fails_the_read():
    with pytest.raises(ConnectionError, match=r"no image from the X2's ros2:rgb_head camera in 0 s"):
        LatestFrame().get("the X2's ros2:rgb_head camera", timeout_s=0.05)


def test_a_camera_that_stopped_sending_fails_the_read(monkeypatch):
    latest = LatestFrame()
    latest.push(b"old")
    start = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: start + 5.0)

    with pytest.raises(ConnectionError, match=r"the X2's ros2:rgb_head camera sent nothing for 5\.\d s"):
        latest.get("the X2's ros2:rgb_head camera")


@pytest.mark.parametrize("rotation, shape", [(0, (48, 64, 3)), (90, (64, 48, 3)), (180, (48, 64, 3)), (-90, (64, 48, 3))])
def test_rotate(rotation, shape):
    pytest.importorskip("cv2")
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[0, 0] = 255

    turned = rotate(frame, rotation)

    assert turned.shape == shape
    corner = {0: (0, 0), 90: (0, 47), 180: (47, 63), -90: (63, 0)}[rotation]
    assert turned[corner].tolist() == [255] * 3
