"""The A3's raw microphones without the robot's own voice, as S16LE mono on stdout.

The voice backend runs this as a process of its own, so the robot process's
joint states and control loop never delay the 125 capture messages a second.
Runs until stdin closes, which happens when the backend stops or dies. Lines
on stderr that start with ``WARNING:`` are for the backend's log.
"""

from __future__ import annotations

import json
import os
import sys
import threading

from solarian_agibot_a3.common.echo import CAPTURE_LATE_S, CAPTURE_WARN_EVERY_S, capture_stdout, make_capture_pipeline, warn

from solarian_agibot_a3.voice import CAPTURE_DEPTH, CAPTURE_TOPIC

#: s after subscribing without a message before the capture says so.
SILENT_START_S = 5.0


def main() -> None:
    out = capture_stdout()
    echo = make_capture_pipeline(json.loads(sys.argv[1]), out, "A3")

    from audio_msgs.msg import AudioCapture

    from solarian_agibot_a3.common import ros

    node = ros.shared_node()
    clock = node.get_clock()
    warned_at = None
    heard = threading.Event()

    def on_capture(msg) -> None:
        nonlocal warned_at
        heard.set()
        now_s = clock.now().nanoseconds * 1e-9
        late_s = now_s - (msg.stamps.sec + msg.stamps.nanosec * 1e-9)
        if late_s > CAPTURE_LATE_S and (warned_at is None or now_s - warned_at > CAPTURE_WARN_EVERY_S):
            warned_at = now_s
            warn(f"The A3's microphones reached Solarian {late_s:.1f} s late; the voice hears the person that much later.")
        try:
            echo.push(msg.mic_channels, msg.ref_channels, bytes(msg.data.data))
        except (ValueError, RuntimeError) as exc:
            warn(str(exc))
            os._exit(1)

    # Observed on the robot: the capture is published reliable + volatile. A
    # best-effort reader, as on the X2, matches it and never holds the robot's
    # audio back waiting for this process.
    node.create_subscription(AudioCapture, CAPTURE_TOPIC, on_capture, ros.qos(reliable=False, depth=CAPTURE_DEPTH))

    def check_heard() -> None:
        if not heard.wait(SILENT_START_S):
            warn(f"No sound from the A3's microphones ({CAPTURE_TOPIC}) {SILENT_START_S:.0f} s after starting; "
                 "check that this process has the robot's ROS 2 Jazzy setup and Agibot's message packages "
                 "sourced, and that the robot's audio service is running.")

    threading.Thread(target=check_heard, name="a3-capture-check", daemon=True).start()
    sys.stdin.buffer.read()
    # Not a normal exit: tearing down ROS and the audio processing at
    # interpreter exit can abort.
    os._exit(0)


if __name__ == "__main__":
    main()
