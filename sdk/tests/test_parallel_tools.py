"""Parallel tool calls: concurrency, ordering, grouping, events, cancel."""

from __future__ import annotations

import threading
import time

from terno_agent.agents.base import BaseAgent
from terno_agent.core.events import TextDelta, ToolCallEvent, ToolResultEvent
from terno_agent.core.messages import AssistantMessage, ToolCall, ToolResultMessage
from terno_agent.core.tool import ToolSchema
from terno_agent.llm.base import LLMResponse


class _OneShotLLM:
    """First call returns ``calls`` as tool calls; the second answers."""

    model = "scripted"

    def __init__(self, calls: list[ToolCall]):
        self._calls = calls
        self.n = 0

    def complete(
        self, messages, tools=None, *, max_tokens=4096, temperature=0.2, on_text_delta=None
    ):
        self.n += 1
        if self.n == 1:
            return LLMResponse(AssistantMessage(tool_calls=self._calls), "tool_use")
        return LLMResponse(AssistantMessage(content="done"), "end_turn")


class _SleepTool:
    """Sleeps, records start/end times; parallel-safe unless told otherwise."""

    def __init__(self, name="sleep", *, parallel_safe=True, log=None):
        self.parallel_safe = parallel_safe
        self._name = name
        self.log = log if log is not None else []
        self._lock = threading.Lock()

    @property
    def schema(self):
        return ToolSchema(self._name, "sleep", {"type": "object", "properties": {}})

    def run(self, seconds=0.2, label=""):
        start = time.monotonic()
        time.sleep(seconds)
        with self._lock:
            self.log.append((label, start, time.monotonic()))
        return f"{label} slept"


def _calls(name, *specs):
    return [
        ToolCall(id=f"c{i}", name=name, arguments={"seconds": s, "label": f"c{i}"})
        for i, s in enumerate(specs)
    ]


def _results(agent):
    msg = next(m for m in agent.history if isinstance(m, ToolResultMessage))
    return [(r.call_id, r.content) for r in msg.results]


def test_parallel_safe_calls_overlap_and_keep_order():
    tool = _SleepTool()
    agent = BaseAgent(_OneShotLLM(_calls("sleep", 0.4, 0.1, 0.1)), "p", [tool])

    start = time.monotonic()
    agent.run("go")
    elapsed = time.monotonic() - start

    assert elapsed < 0.55  # sequential would take 0.6s
    assert _results(agent) == [("c0", "c0 slept"), ("c1", "c1 slept"), ("c2", "c2 slept")]


def _timeline(events, t0):
    out = []
    for e, t in events:
        if isinstance(e, ToolCallEvent):
            out.append(("call", e.call.id, t - t0))
        elif isinstance(e, ToolResultEvent):
            out.append(("result", e.result.call_id, t - t0))
    return out


def test_all_calls_are_reported_at_once_and_results_as_they_finish():
    events = []
    tool = _SleepTool()
    agent = BaseAgent(
        _OneShotLLM(_calls("sleep", 0.5, 0.05, 0.2)),
        "p",
        [tool],
        on_event=lambda e: events.append((e, time.monotonic())),
    )
    t0 = time.monotonic()
    agent.run("go")
    seq = _timeline(events, t0)

    # Every call is announced before any result, in call order, right away.
    assert [(k, cid) for k, cid, _ in seq[:3]] == [("call", "c0"), ("call", "c1"), ("call", "c2")]
    assert all(t < 0.05 for _, _, t in seq[:3])
    # Results arrive in the order the calls finish, each as soon as it does.
    assert [(k, cid) for k, cid, _ in seq[3:]] == [
        ("result", "c1"), ("result", "c2"), ("result", "c0"),
    ]
    times = {cid: t for k, cid, t in seq if k == "result"}
    assert times["c1"] < 0.2 and times["c2"] < 0.4
    # The history keeps the calls' order regardless.
    assert [cid for cid, _ in _results(agent)] == ["c0", "c1", "c2"]


def test_unsafe_call_splits_groups_and_never_overlaps():
    log = []
    safe = _SleepTool("safe", log=log)
    unsafe = _SleepTool("unsafe", parallel_safe=False, log=log)
    calls = [
        ToolCall("a", "safe", {"seconds": 0.15, "label": "a"}),
        ToolCall("b", "safe", {"seconds": 0.15, "label": "b"}),
        ToolCall("u", "unsafe", {"seconds": 0.05, "label": "u"}),
        ToolCall("c", "safe", {"seconds": 0.05, "label": "c"}),
    ]
    agent = BaseAgent(_OneShotLLM(calls), "p", [safe, unsafe])
    agent.run("go")

    times = {label: (s, e) for label, s, e in log}
    # a and b ran together...
    assert times["a"][0] < times["b"][1] and times["b"][0] < times["a"][1]
    # ...the unsafe call started only after both ended, and c after it.
    assert times["u"][0] >= max(times["a"][1], times["b"][1])
    assert times["c"][0] >= times["u"][1]
    assert [cid for cid, _ in _results(agent)] == ["a", "b", "u", "c"]


def test_disabled_runs_sequentially():
    log = []
    tool = _SleepTool(log=log)
    agent = BaseAgent(_OneShotLLM(_calls("sleep", 0.1, 0.1)), "p", [tool])
    agent.parallel_tool_calls = False
    agent.run("go")
    (_, s0, e0), (_, s1, _e1) = sorted(log, key=lambda x: x[1])
    assert s1 >= e0


class _NestedAgentTool:
    """Runs a nested agent sharing the host hook, like spawn_agent does."""

    parallel_safe = True

    def __init__(self, on_event, delay):
        self.on_event = on_event
        self.delay = delay

    @property
    def schema(self):
        return ToolSchema("nested", "nested", {"type": "object", "properties": {}})

    def run(self, label=""):
        llm = _TextLLM(label, self.delay)
        sub = BaseAgent(llm, "sub", [], on_event=self.on_event)
        return sub.run("x").answer


class _TextLLM:
    model = "scripted"

    def __init__(self, label, delay):
        self.label, self.delay = label, delay

    def complete(
        self, messages, tools=None, *, max_tokens=4096, temperature=0.2, on_text_delta=None
    ):
        time.sleep(self.delay)
        on_text_delta(f"<{self.label}>")
        return LLMResponse(AssistantMessage(content=self.label), "end_turn")


def test_subagent_events_are_not_interleaved():
    events = []
    lock = threading.Lock()
    callers = set()

    def hook(event):
        # The host must never be called from two threads at once.
        assert lock.acquire(blocking=False), "host hook entered concurrently"
        try:
            callers.add(threading.current_thread().name)
            events.append(event)
        finally:
            lock.release()

    class _Delays(_NestedAgentTool):
        def run(self, label=""):
            self.delay = 0.3 if label == "one" else 0.05
            return super().run(label=label)

    slow = _Delays(hook, 0)
    calls = [ToolCall("s1", "nested", {"label": "one"}), ToolCall("s2", "nested", {"label": "two"})]
    agent = BaseAgent(_OneShotLLM(calls), "p", [slow], on_event=hook)
    agent.run("go")

    stream = []
    for e in events:
        if isinstance(e, ToolCallEvent):
            stream.append(f"call:{e.call.id}")
        elif isinstance(e, ToolResultEvent):
            stream.append(f"result:{e.result.call_id}")
        elif isinstance(e, TextDelta) and e.text.startswith("<"):
            stream.append(e.text)
    # s2 finishes first; each call's own events arrive together, right
    # before its result.
    assert stream == ["call:s1", "call:s2", "<two>", "result:s2", "<one>", "result:s1"]


def test_nested_events_carry_the_outer_call_id():
    events = []
    nested = _NestedAgentTool(events.append, 0.01)
    calls = [ToolCall("s1", "nested", {"label": "one"}), ToolCall("s2", "nested", {"label": "two"})]
    agent = BaseAgent(_OneShotLLM(calls), "p", [nested], on_event=events.append)
    agent.run("go")

    for e in events:
        if isinstance(e, TextDelta) and e.text in ("<one>", "<two>"):
            assert e.parent_call_id == ("s1" if e.text == "<one>" else "s2")
        elif isinstance(e, ToolCallEvent | ToolResultEvent):
            assert e.parent_call_id is None  # the outer agent's own events


def test_sequential_call_tags_nested_events_too():
    events = []
    nested = _NestedAgentTool(events.append, 0.01)
    nested.parallel_safe = False
    agent = BaseAgent(
        _OneShotLLM([ToolCall("only", "nested", {"label": "x"})]), "p", [nested],
        on_event=events.append,
    )
    agent.run("go")
    tagged = [e for e in events if isinstance(e, TextDelta) and e.text == "<x>"]
    assert tagged and tagged[0].parent_call_id == "only"


def test_thread_cleanup_runs_in_each_worker():
    seen = []
    tool = _SleepTool()
    agent = BaseAgent(_OneShotLLM(_calls("sleep", 0.05, 0.05, 0.05)), "p", [tool])
    agent.tool_thread_cleanup = lambda: seen.append(threading.current_thread().name)
    agent.run("go")
    assert len(seen) == 3
    assert all(name != threading.main_thread().name for name in seen)


def test_cancel_during_parallel_group_returns_cancelled_run():
    tool = _SleepTool()
    agent = BaseAgent(_OneShotLLM(_calls("sleep", 0.3, 0.3)), "p", [tool])
    threading.Timer(0.05, agent.cancel_token.cancel).start()

    class _CancelAware(_SleepTool):
        def run(self, seconds=0.2, label=""):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                agent.cancel_token.check()
                time.sleep(0.01)
            return "finished"

    agent.tools["sleep"] = _CancelAware()
    run = agent.run("go")
    assert run.cancelled is True


def test_cancel_is_noticed_while_a_parallel_tool_is_stuck():
    class _Stuck(_SleepTool):
        def run(self, seconds=0.2, label=""):
            time.sleep(seconds)  # ignores the cancel token
            return "finished"

    agent = BaseAgent(_OneShotLLM(_calls("sleep", 2.0, 2.0)), "p", [_Stuck()])
    threading.Timer(0.1, agent.cancel_token.cancel).start()
    start = time.monotonic()
    run = agent.run("go")
    assert run.cancelled is True
    assert time.monotonic() - start < 1.0
