"""Support for running independent tool calls of one LLM response at once.

The agent loop hands a group of parallel-safe tool calls to a thread pool
(see ``BaseAgent._run_parallel_group``). Tools are ordinary blocking code
(HTTP to a sandbox, file I/O, a nested subagent), so threads give the
speed-up without making every tool and host callback ``async``.

Hosts must still see events in the same order as a sequential run:
``call_1, <events from inside call_1>, result_1, call_2, ...`` — terno-ai
persists messages as a parent/child chain and renders them in that order.
:class:`EventGate` gives that guarantee. Each call in a group gets a gate;
events emitted while the call runs (e.g. a ``spawn_agent`` subagent's text
and tool calls) are buffered until the main loop reaches that call, then
flushed and passed through live. So the host's ``on_event`` is only ever
called by one thread at a time, and never sees two calls interleaved.

The gate is found through a context variable, so nested parallelism (a
subagent running its own parallel group inside a worker) forwards into the
enclosing gate instead of jumping straight to the host.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextvars import ContextVar, Token
from typing import Any

EventHook = Callable[[Any], None]

_ACTIVE_GATE: ContextVar[EventGate | None] = ContextVar(
    "terno_agent_active_event_gate", default=None
)


def is_parallel_safe(tool: object | None) -> bool:
    """Whether ``tool`` may run concurrently with other calls of its group.

    Opt-in: a tool says so with a truthy ``parallel_safe`` attribute. Tools
    that ask the user something, mutate the agent (tool loading, skills), or
    write files stay sequential.
    """
    return bool(getattr(tool, "parallel_safe", False))


def _deliver(hook: EventHook, event: Any) -> None:
    # Matches BaseAgent._emit: a broken host callback must never break the run.
    try:
        hook(event)
    except Exception:
        pass


class EventGate:
    """Holds one parallel call's events until the loop reaches that call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buffer: list[tuple[EventHook, Any]] = []
        self._live = False
        # The gate enclosing this group, if this group itself runs inside a
        # parallel worker (a subagent's own parallel calls).
        self._parent = _ACTIVE_GATE.get()

    def emit(self, hook: EventHook, event: Any) -> None:
        with self._lock:
            if self._live:
                self._forward(hook, event)
            else:
                self._buffer.append((hook, event))

    def go_live(self) -> None:
        """Flush buffered events in order, then pass new ones straight on."""
        with self._lock:
            for hook, event in self._buffer:
                self._forward(hook, event)
            self._buffer.clear()
            self._live = True

    def _forward(self, hook: EventHook, event: Any) -> None:
        if self._parent is not None:
            self._parent.emit(hook, event)
        else:
            _deliver(hook, event)


def route_event(hook: EventHook, event: Any) -> bool:
    """Send ``event`` through the gate of the parallel call running in this
    context. Returns ``False`` when there is none (the caller delivers it)."""
    gate = _ACTIVE_GATE.get()
    if gate is None:
        return False
    gate.emit(hook, event)
    return True


def enter_gate(gate: EventGate) -> Token:
    return _ACTIVE_GATE.set(gate)


def exit_gate(token: Token) -> None:
    _ACTIVE_GATE.reset(token)


__all__ = [
    "EventGate",
    "enter_gate",
    "exit_gate",
    "is_parallel_safe",
    "route_event",
]
