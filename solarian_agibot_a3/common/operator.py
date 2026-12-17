"""Who has the robot: Solarian, or a person with the robot's remote or app.

A robot's bridge decides when a person took the robot over, which differs
per robot, and keeps the state in an :class:`OperatorWatch`. Its base module
reports the changes as events through :class:`OperatorEvents`.
"""

from __future__ import annotations

import logging
from typing import Any

from solarian.core.action import ModuleAction, action_handler
from solarian_agibot.action import AgibotAction
from solarian_agibot.event import AgibotEvent

logger = logging.getLogger(__name__)


class OperatorWatch:
    """Whether a person took the robot from Solarian, and who.

    ``home`` is what a person does to give it back, as the warning tells
    them (the mode a person puts the robot in, such as ``stable stand``).

    Not thread-safe: the bridge calls it under its own lock, and when
    :meth:`take_back` returns True clears its targets, so each group starts
    again from where it stands.
    """

    def __init__(self, robot: str, home: str):
        self.robot = robot
        self.home = home
        #: Who took the robot (the robot's name for the input source, or
        #: ``mode`` for a mode change), or None while Solarian has it.
        self.operator: str | None = None

    def yield_to(self, operator: str, why: str, back: str | None = None) -> bool:
        """Stop commanding the robot; False if a person already has it.

        ``back`` is what a person does to hand it back, as the warning says;
        by default they put it in ``home``.
        """
        if self.operator is not None:
            return False
        logger.warning(
            "%s: %s; Solarian stops moving the robot until %s, "
            "or AgibotAction.RESUME_CONTROL is sent to the base module.",
            self.robot, why, back or f"a person puts it in {self.home}",
        )
        self.operator = operator
        return True

    def take_back(self, why: str) -> bool:
        """Command the robot again; False if Solarian already has it."""
        if self.operator is None:
            return False
        logger.info("%s: %s; Solarian has the robot again", self.robot, why)
        self.operator = None
        return True


class OperatorEvents:
    """Mixin for a robot's base module, first in its bases::

        class A3BaseModule(OperatorEvents, AgibotBaseModule):
            bridge_bus_class = A3Bus

    It emits :attr:`AgibotEvent.OPERATOR_TOOK_OVER` when the bridge's
    ``operator`` is set and :attr:`AgibotEvent.CONTROL_RESUMED` when it
    clears, once per change, and passes :attr:`AgibotAction.RESUME_CONTROL`
    to the bridge's ``resume()``. The bridge is the ``bridge`` of the
    module's connected bus of ``bridge_bus_class``; in sim there is none
    and nobody takes over.
    """

    #: The robot's bus class, whose instances carry the bridge.
    bridge_bus_class: type

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: The bridge's ``operator`` as last reported in an event.
        self.reported_operator: str | None = None

    def bridge(self) -> Any | None:
        """The robot's bridge, or None in sim, where the axes are on another bus."""
        for bus in self.module_bus.component_bus_by_port.values():
            if isinstance(bus, self.bridge_bus_class) and bus.is_connected:
                return bus.bridge
        return None

    @action_handler(AgibotAction.RESUME_CONTROL)
    def _handle_resume_control(self, action: ModuleAction, t_now: float) -> bool:
        if (bridge := self.bridge()) is not None:
            bridge.resume()
        return True

    def control_step(self):
        super().control_step()
        bridge = self.bridge()
        if bridge is None or bridge.operator == self.reported_operator:
            return
        operator, self.reported_operator = bridge.operator, bridge.operator
        if operator is None:
            self.emit(AgibotEvent.CONTROL_RESUMED)
        else:
            self.emit(AgibotEvent.OPERATOR_TOOK_OVER, by=operator)
