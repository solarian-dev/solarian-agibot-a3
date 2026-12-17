"""The robot's ROS 2 side. The only module that imports ``rclpy``.

It runs on the robot's computer, in the environment the robot's SDK sets up:
its ROS 2 and its message packages sourced before ``solarian run-robot``.
Nothing else in the package needs ROS, so the sim and the tests run anywhere.
"""

from __future__ import annotations

import atexit
import os
import threading
import time
from typing import Any

_lock = threading.Lock()
_node: Any = None
_forked_from_ros = False


def _after_fork_in_child() -> None:
    # The child inherits the parent's node but not the thread spinning it, and
    # FastDDS does not start again reliably in a fork: a fresh participant
    # there often never discovers the robot's services.
    global _lock, _node, _forked_from_ros
    _forked_from_ros = _node is not None
    _lock = threading.Lock()
    _node = None


os.register_at_fork(after_in_child=_after_fork_in_child)


def shared_node() -> Any:
    """This process's ROS node, spinning on a daemon thread.

    One per process, so every module that talks to the robot runs as a thread
    of the robot's process. Agibot asks for no more than two new nodes a
    second while the robot balances, because DDS discovery competes with its
    motion controller.

    Make a module's subscriptions, publishers and clients once and keep them
    for the life of the process. With the robot's own DDS profile (shared
    memory), destroying one that has seen traffic blocks for seconds while
    holding the GIL, which freezes every thread, the control loop included.
    """
    global _node
    with _lock:
        if _node is None:
            if _forked_from_ros:
                raise RuntimeError(
                    "This process was forked from one already running ROS 2, where it cannot "
                    "start again reliably. Run the module as a thread: execution: thread in its yaml."
                )
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.signals import SignalHandlerOptions

            if not rclpy.ok():
                # Ctrl-C is Solarian's: with rclpy's handler, ROS shuts down
                # before the modules' disconnect can release the robot.
                rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node(f"solarian_{os.getpid()}")
            executor = SingleThreadedExecutor()
            executor.add_node(node)

            def spin() -> None:
                # With a timeout: the executor holds the node while it waits,
                # and a subscription made from another thread blocks until
                # the wait ends, forever if nothing arrives.
                while rclpy.ok() and not stopping.is_set():
                    executor.spin_once(timeout_sec=0.1)

            stopping = threading.Event()
            spinner = threading.Thread(target=spin, name="ros", daemon=True)
            spinner.start()

            # Still spinning when C++ tears ROS down, the process aborts
            # ("terminate called without an active exception").
            @atexit.register
            def stop_spinning() -> None:
                stopping.set()
                spinner.join(timeout=1.0)

            _node = node
        return _node


def qos(*, reliable: bool, transient_local: bool = False, depth: int = 10) -> Any:
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if transient_local else DurabilityPolicy.VOLATILE,
    )


def now_msg() -> Any:
    return shared_node().get_clock().now().to_msg()


def call(
    client: Any, request: Any, header: Any, attempts: int = 8, timeout_s: float = 0.25, max_timeout_s: float = 2.0
) -> Any:
    """Call a service the way Agibot's examples do, re-sending until answered.

    A request between the robot's computers is sometimes lost, and the
    vendor's answer is to send it again with a fresh stamp. ``header`` is the
    request's header, whose ``stamp`` each attempt renews.

    An answer can also come late: a busy service, such as the X2's audio
    focus, takes seconds. So earlier requests stay pending and the first
    answer to any of them counts, and the wait doubles each attempt up to
    ``max_timeout_s``.
    """
    if not client.wait_for_service(timeout_sec=2.0):
        raise TimeoutError(f"the service {client.srv_name} is not available")
    futures = []
    wait = timeout_s
    try:
        for _ in range(attempts):
            header.stamp = now_msg()
            futures.append(client.call_async(request))
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                for future in futures:
                    if future.done():
                        return future.result()
                time.sleep(0.005)
            wait = min(2 * wait, max_timeout_s)
    finally:
        for future in futures:
            if not future.done():
                client.remove_pending_request(future)
    raise TimeoutError(f"{client.srv_name} did not answer in {attempts} attempts")
