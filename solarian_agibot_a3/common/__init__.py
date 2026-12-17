"""What an Agibot robot plugin needs under its modules, copied from solarian-agibot-x2.

``ros`` (the shared node, QoS, re-sent service calls), ``bridge`` (one bridge
and one robot lock per process, the periodic thread, smoothing, odometry),
``bus`` and ``actuator`` (joints normalized from the model's limits),
``operator`` (a person taking the robot over and handing it back), ``audio``
and ``echo`` (the speaker stream, the capture process, echo cancellation) and
``camera`` (the latest frame).

The X2 plugin keeps its own copy; a fix to one may apply to the other.
"""
