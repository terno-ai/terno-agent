"""Support for running independent tool calls of one LLM response at once.

The agent loop hands a group of parallel-safe tool calls to a thread pool
(see ``BaseAgent._run_parallel_group``). Tools are ordinary blocking code
(HTTP to a sandbox, file I/O, a nested subagent), so threads give the
speed-up without making every tool and host callback ``async``.

What the host sees for a group of calls 1..n:

* ``ToolCallEvent`` for every call, in call order, as soon as they start.
* Then each call's ``ToolResultEvent`` the moment that call finishes, in the
  order they finish (match a result to its call by ``result.call_id``).
* Events emitted while a call runs (e.g. a ``spawn_agent`` subagent's text and
  tool calls) are held by that call's :class:`EventGate` and delivered right
  before its result, all together. Two subagents running at once therefore
  never interleave their streamed text. Each such event carries
  ``parent_call_id`` (see :func:`parent_call_id`).

All events reach the host's ``on_event`` from the agent's own thread, one at
a time, so a host callback does not need to be thread-safe.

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

# The outermost tool call running in this context, as (agent, call id): the
# call that everything emitted from here by another agent happens inside.
_OUTER_CALL: ContextVar[tuple[object, str] | None] = ContextVar(
    "terno_agent_outer_tool_call", default=None
)


def is_parallel_safe(tool: object | None) -> bool:
    """Whether ``tool`` may run concurrently with other calls of its group.

    Opt-in: a tool says so with a truthy ``parallel_safe`` attribute. Tools
    that ask the user something, mutate the agent (tool loading, skills), or
    write files stay sequential.
    """
    return bool(getattr(tool, "parallel_safe", False))


def parent_call_id(agent: object) -> str | None:
    """Id of the outermost tool call ``agent``'s events happen inside: set
    when ``agent`` runs inside another agent's tool call (a subagent run by
    ``spawn_agent``), ``None`` for the outermost agent itself."""
    outer = _OUTER_CALL.get()
    if outer is None or outer[0] is agent:
        return None
    return outer[1]


def enter_call(agent: object, call_id: str) -> Token | None:
    """Mark ``agent``'s call ``call_id`` as running here, unless an outer
    call already is."""
    if _OUTER_CALL.get() is not None:
        return None
    return _OUTER_CALL.set((agent, call_id))


def exit_call(token: Token | None) -> None:
    if token is not None:
        _OUTER_CALL.reset(token)


def _deliver(hook: EventHook, event: Any) -> None:
    # Matches BaseAgent._emit: a broken host callback must never break the run.
    try:
        hook(event)
    except Exception:
        pass


class EventGate:
    """Holds one parallel call's events until the call finishes."""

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
    "parent_call_id",
    "enter_call",
    "enter_gate",
    "exit_call",
    "exit_gate",
    "is_parallel_safe",
    "route_event",
]
