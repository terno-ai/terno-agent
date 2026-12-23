"""Agent run loop.

A `BaseAgent` ties together an LLM client, a system prompt, and a set of
tools. The `run` loop is the standard "think → call tools → think" cycle,
terminating when the model produces a final assistant message with no tool
calls (or when a per-agent iteration cap is reached).

Conversation history is maintained on the agent across multiple `run()`
calls so that `terno chat` and repeated SDK calls form a real
multi-turn conversation. A `HookManager` is dispatched at well-defined
points so users can plug in compaction, telemetry, memory extraction,
etc., without modifying the loop.

The agent also emits per-iteration `AgentEvent`s to an optional
``on_event`` callback — used by the CLI to render streamed text.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from terno_agent.core.cancel import CancelToken
from terno_agent.core.compaction import estimate_tokens
from terno_agent.core.events import (
    EventHook,
    IterationStart,
    TextDelta,
    ToolCallEvent,
    ToolResultEvent,
    TurnEnd,
)
from terno_agent.core.exceptions import AgentCancelled, AgentError, ToolError
from terno_agent.core.hooks import (
    HookContext,
    HookEvent,
    HookManager,
    PreToolUseContext,
    UsageMeter,
)
from terno_agent.core.messages import (
    ContentPart,
    Message,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    to_display_messages,
)
from terno_agent.core.parallel import (
    EventGate,
    parent_call_id,
    enter_call,
    enter_gate,
    exit_call,
    exit_gate,
    is_parallel_safe,
    route_event,
)
from terno_agent.core.tool import Tool, ToolOutput
from terno_agent.core.tool_output import ToolOutputLimiter
from terno_agent.llm.base import LLMClient

Trace = list[Message]

# Returns short messages the model should see as soon as possible (e.g. "a
# background task finished"). Called at the start of a turn and after each
# round of tool calls; an empty list means nothing to say.
NoticeSource = Callable[[], list[str]]

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AgentRun:
    answer: str
    trace: Trace = field(default_factory=list)
    iterations: int = 0
    cancelled: bool = False


class BaseAgent:
    name: str = "agent"
    max_iterations: int = 12
    max_tools: int | None = None
    # Run a response's independent (``parallel_safe``) tool calls at once,
    # at most ``max_parallel_tools`` at a time. See ``_run_parallel_group``.
    parallel_tool_calls: bool = True
    max_parallel_tools: int = 4
    # Called in each worker thread after its tool call, e.g. to close the
    # thread's database connections in a Django host.
    tool_thread_cleanup: Callable[[], None] | None = None

    def __init__(
        self,
        llm: LLMClient,
        system_prompt: str,
        tools: Iterable[Tool] = (),
        *,
        on_event: EventHook | None = None,
        hook_manager: HookManager | None = None,
        cancel_token: CancelToken | None = None,
        tool_output_limiter: ToolOutputLimiter | None = None,
        deferred_tools: Iterable[Tool] = (),
    ) -> None:
        self.llm = llm
        self.system_prompt = system_prompt
        self.tools: dict[str, Tool] = {t.schema.name: t for t in tools}
        self.deferred_tools: dict[str, Tool] = {
            t.schema.name: t for t in deferred_tools if t.schema.name not in self.tools
        }
        self.on_event = on_event
        self.hooks = hook_manager or HookManager()
        self.cancel_token = cancel_token or CancelToken()
        self.usage = UsageMeter()
        self.history: Trace = [SystemMessage(system_prompt)]
        # Shortens oversized tool results (full text saved to a file) before
        # they enter the history; ``None`` passes results through unchanged.
        self.tool_output_limiter = tool_output_limiter
        self.notice_sources: list[NoticeSource] = []

    # ----- public history controls -------------------------------------- #

    def clear_history(self) -> None:
        """Drop the current conversation; keep the system message."""
        self.history = [SystemMessage(self.system_prompt)]
        self.usage.reset()

    def set_history(self, messages: Iterable[Message]) -> None:
        """Seed the conversation with prior turns, keeping the system message.

        Replaces everything after the system prompt with ``messages`` so a
        freshly built agent continues a conversation persisted elsewhere
        (e.g. a host application's database). The next ``run`` appends the
        new user turn after these. ``messages`` must not contain a
        ``SystemMessage`` — the system prompt is owned by the agent.

        Updated in place so existing references to ``history`` (the
        ``Agent.history`` property, compaction hooks) stay valid.
        """
        seeded = list(messages)
        if any(isinstance(m, SystemMessage) for m in seeded):
            raise ValueError(
                "set_history messages must not include a SystemMessage; "
                "the system prompt is managed by the agent."
            )
        self.history[:] = [self.history[0], *seeded]

    def load_tools(self, names: Iterable[str]) -> list[Tool]:
        """Move deferred tools into the active set; returns the ones moved.

        Appended in order, never reordered, so the tool list sent to the
        provider only grows (friendlier to prompt caching).
        """
        loaded: list[Tool] = []
        for name in names:
            if self.max_tools is not None and len(self.tools) >= self.max_tools:
                break
            tool = self.deferred_tools.pop(name, None)
            if tool is not None:
                self.tools[name] = tool
                loaded.append(tool)
        return loaded

    def add_hook(self, event: str, hook) -> None:
        """Shorthand for ``self.hooks.register(event, hook)``."""
        self.hooks.register(event, hook)

    # ----- run loop ----------------------------------------------------- #

    def run(
        self,
        task: str,
        *,
        extra_context: str | None = None,
        content_parts: list[ContentPart] | None = None,
    ) -> AgentRun:
        # Per-call context becomes part of the user message rather than the
        # persistent system prompt, so memory recall / per-task hints are
        # scoped to one turn.
        notices = self._collect_notices()
        if notices:
            extra_context = notices if not extra_context else f"{notices}\n\n---\n{extra_context}"
        if content_parts is not None:
            user_content: str | list[ContentPart] = content_parts
            if extra_context:
                user_content = [
                    TextPart(f"<context>\n{extra_context}\n</context>"),
                    *content_parts,
                ]
        else:
            user_content = task
            if extra_context:
                user_content = f"<context>\n{extra_context}\n</context>\n\n{task}"
        user_message = UserMessage(user_content)
        self.history.append(user_message)

        last_iteration = 0
        turn_input = self.usage.total_input_tokens
        turn_output = self.usage.total_output_tokens
        turn_calls = self.usage.llm_calls

        try:
            for i in range(1, self.max_iterations + 1):
                last_iteration = i
                self.cancel_token.check()
                # Before the snapshot, so hosts see the history actually sent.
                self._dispatch_pre_llm()
                prompt_snapshot = (
                    to_display_messages(self.history)
                    if self.on_event is not None
                    else []
                )
                self._emit(
                    IterationStart(
                        agent=self.name, iteration=i, messages=prompt_snapshot
                    )
                )

                schemas = [t.schema for t in self.tools.values()]
                response = self.llm.complete(
                    self.history,
                    tools=schemas,
                    on_text_delta=self._emit_text_delta,
                )
                self.usage.record(response)
                self._log_call_tokens(i, response, schemas)
                assistant = response.message
                self.history.append(assistant)
                self._emit(TurnEnd(agent=self.name, message=assistant))

                if not assistant.tool_calls:
                    self._log_turn_tokens(i, turn_input, turn_output, turn_calls)
                    run = AgentRun(
                        answer=assistant.content,
                        trace=self._trace_since(user_message),
                        iterations=i,
                    )
                    self._dispatch_chat_end(run)
                    return run

                results = self._execute_tool_calls(assistant.tool_calls)
                self.history.append(ToolResultMessage(results=results))
        except AgentCancelled:
            self._log_turn_tokens(last_iteration, turn_input, turn_output, turn_calls)
            run = AgentRun(
                answer="(cancelled by user)",
                trace=self._trace_since(user_message),
                iterations=last_iteration,
                cancelled=True,
            )
            self._dispatch_chat_end(run)
            return run

        raise AgentError(
            f"{self.name} exceeded max_iterations ({self.max_iterations}) without finishing."
        )

    # ----- internals ---------------------------------------------------- #

    def _execute_tool_calls(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        """Run one response's tool calls; results keep the calls' order.

        Consecutive ``parallel_safe`` calls form a group that runs at once;
        any other call runs alone, in place. So a ``write_file`` followed by
        two ``run_python`` calls still writes first, then runs both together.
        """
        results: list[ToolResult] = []
        groups = self._plan_tool_groups(tool_calls)
        last_group = len(groups) - 1
        for g, group in enumerate(groups):
            if len(group) > 1:
                results.extend(
                    self._run_parallel_group(group, attach_notices=g == last_group)
                )
                continue
            tc = group[0]
            self.cancel_token.check()
            self._emit(ToolCallEvent(agent=self.name, call=tc))
            result = self._guarded_tool_call(tc)
            if g == last_group:
                result = self._with_notices(result)
            self._emit(ToolResultEvent(agent=self.name, result=result))
            results.append(result)
        return results

    def _plan_tool_groups(self, tool_calls: list[ToolCall]) -> list[list[ToolCall]]:
        if not self.parallel_tool_calls or self.max_parallel_tools < 2:
            return [[tc] for tc in tool_calls]
        groups: list[list[ToolCall]] = []
        current: list[ToolCall] = []
        for tc in tool_calls:
            tool = self.tools.get(tc.name) or self.deferred_tools.get(tc.name)
            if is_parallel_safe(tool):
                current.append(tc)
                continue
            if current:
                groups.append(current)
                current = []
            groups.append([tc])
        if current:
            groups.append(current)
        return groups

    def _run_parallel_group(
        self, group: list[ToolCall], attach_notices: bool = False
    ) -> list[ToolResult]:
        """Run ``group`` on a thread pool, reporting each call as it happens.

        Hooks run first, on this thread, so permission prompts never race.
        Then every call starts, and the host gets a ``ToolCallEvent`` for each
        of them at once, in call order. Each ``ToolResultEvent`` follows the
        moment its call finishes, in the order the calls finish, preceded by
        whatever the call emitted while it ran (held by its
        :class:`EventGate`, so two calls' events never interleave). All host
        events are emitted from this thread. The returned results keep the
        calls' order. A cancel stops waiting at once; workers still running
        finish or notice the cancel token on their own.

        With ``attach_notices``, notices are collected once every call has
        finished and added to the last result emitted, before its event.
        """
        prepared = []
        for tc in group:
            self.cancel_token.check()
            prepared.append(self._prepare_tool_call(tc))

        gates = [EventGate() for _ in group]
        executor = ThreadPoolExecutor(
            max_workers=min(self.max_parallel_tools, len(group)),
            thread_name_prefix=f"{self.name}-tool",
        )
        try:
            running: dict = {}
            for i, (tc, (tool, early), gate) in enumerate(zip(group, prepared, gates, strict=True)):
                if early is None:
                    # Carry the caller's context (log fields, an enclosing
                    # gate) into the worker thread.
                    ctx = contextvars.copy_context()
                    running[executor.submit(ctx.run, self._run_in_worker, tc, tool, gate)] = i

            for tc in group:
                self._emit(ToolCallEvent(agent=self.name, call=tc))

            results: list[ToolResult | None] = [None] * len(group)
            last_early = max(
                (i for i, (_t, early) in enumerate(prepared) if early is not None),
                default=-1,
            )
            for i, (_tool, early) in enumerate(prepared):
                if early is not None:
                    if attach_notices and not running and i == last_early:
                        early = self._with_notices(early)
                    results[i] = early
                    self._emit(ToolResultEvent(agent=self.name, result=early))

            pending = set(running)
            while pending:
                done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                finished = sorted(done, key=running.__getitem__)
                for n, future in enumerate(finished):
                    i = running[future]
                    result = future.result()
                    gates[i].go_live()
                    if attach_notices and not pending and n == len(finished) - 1:
                        # Every call is done: notices go on the last result out.
                        result = self._with_notices(result)
                    results[i] = result
                    self._emit(ToolResultEvent(agent=self.name, result=result))
                self.cancel_token.check()
            return results
        finally:
            # Normal exit: every future is done. On cancel/error: don't block
            # on stragglers, and drop calls that have not started yet.
            executor.shutdown(wait=False, cancel_futures=True)

    def _run_in_worker(self, tc: ToolCall, tool: Tool, gate: EventGate) -> ToolResult:
        token = enter_gate(gate)
        try:
            self.cancel_token.check()
            return self._run_tool_call(tc, tool)
        finally:
            exit_gate(token)
            if self.tool_thread_cleanup is not None:
                try:
                    self.tool_thread_cleanup()
                except Exception:
                    pass

    def _prepare_tool_call(self, tc: ToolCall) -> tuple[Tool | None, ToolResult | None]:
        """Resolve the tool and dispatch ``pre_tool_use`` hooks.

        Returns ``(tool, None)`` when the call should run, or ``(None,
        result)`` when it ends early (unknown tool, tool limit, denied).
        """
        tool = self.tools.get(tc.name)
        if tool is None and tc.name in self.deferred_tools:
            loaded = self.load_tools([tc.name])
            if not loaded:
                return None, ToolResult(
                    call_id=tc.id,
                    content=f"Cannot load {tc.name}: the tool limit ({self.max_tools}) is reached.",
                    is_error=True,
                )
            tool = loaded[0]
        if tool is None:
            return None, ToolResult(
                call_id=tc.id, content=f"Unknown tool: {tc.name}", is_error=True
            )
        if self.hooks.has(HookEvent.PRE_TOOL_USE):
            ctx = PreToolUseContext(agent=self, tool_call=tc, tool=tool)
            self.hooks.dispatch(HookEvent.PRE_TOOL_USE, ctx)
            if ctx.decision == "deny":
                return None, ToolResult(call_id=tc.id, content=ctx.feedback, is_error=True)
        return tool, None

    def _guarded_tool_call(self, tc: ToolCall) -> ToolResult:
        """Dispatch ``pre_tool_use`` hooks; deny short-circuits the tool."""
        tool, early = self._prepare_tool_call(tc)
        if early is not None:
            return early
        return self._run_tool_call(tc, tool)

    def _run_tool_call(self, tc: ToolCall, tool: Tool | None = None) -> ToolResult:
        tool = tool or self.tools.get(tc.name)
        if tool is None:
            return ToolResult(call_id=tc.id, content=f"Unknown tool: {tc.name}", is_error=True)
        # Everything the tool emits (a subagent's events) is tagged with the
        # outermost call it runs inside; see ``_emit``.
        token = enter_call(self, tc.id)
        try:
            output = tool.run(**tc.arguments)
            if isinstance(output, ToolOutput):
                return ToolResult(
                    call_id=tc.id,
                    content=self._limit(tc, output.text),
                    images=tuple(output.images),
                )
            return ToolResult(call_id=tc.id, content=self._limit(tc, output), is_error=False)
        except AgentCancelled:
            raise
        except ToolError as exc:
            # Error text can be as large as output (an MCP error body, a long
            # traceback), so it goes through the same limit.
            return ToolResult(call_id=tc.id, content=self._limit(tc, str(exc)), is_error=True)
        except Exception as exc:  # pragma: no cover - defensive
            return ToolResult(call_id=tc.id, content=f"Unhandled tool error: {exc}", is_error=True)
        finally:
            exit_call(token)

    def _limit(self, tc: ToolCall, text: str) -> str:
        if self.tool_output_limiter is None or not isinstance(text, str):
            return text
        return self.tool_output_limiter.apply(tc.name, tc.arguments, text)

    def _with_notices(self, result: ToolResult) -> ToolResult:
        notices = self._collect_notices()
        if not notices:
            return result
        return ToolResult(
            call_id=result.call_id,
            content=f"{result.content}\n\n<notice>\n{notices}\n</notice>",
            is_error=result.is_error,
            images=result.images,
        )

    def _collect_notices(self) -> str:
        lines: list[str] = []
        for source in self.notice_sources:
            try:
                lines.extend(source())
            except Exception:
                logger.exception("Notice source failed")
        return "\n".join(lines)

    def _emit(self, event) -> None:
        if self.on_event is None:
            return
        # Emitted from inside a tool call (a subagent run by spawn_agent):
        # tell the host which call it belongs to.
        parent = parent_call_id(self)
        if parent is not None and getattr(event, "parent_call_id", "") is None:
            event.parent_call_id = parent
        # Inside a parallel worker, hold the event until that call finishes;
        # see core/parallel.py.
        if route_event(self.on_event, event):
            return
        try:
            self.on_event(event)
        except Exception:
            pass

    def _emit_text_delta(self, text: str) -> None:
        # Streaming is the lowest-latency place to notice cancellation;
        # raising here propagates out of the LLM client's stream loop.
        self.cancel_token.check()
        self._emit(TextDelta(agent=self.name, text=text))

    # Background agents (the memory extractor) set this: their diagnostic
    # lines (``[tokens]``, ``[memory]``) would print over the user's prompt.
    quiet = False

    def _log_call_tokens(self, step: int, response, schemas) -> None:
        """One line per LLM call: what the provider counted, and roughly
        where it went (tool schemas / system prompt / conversation history)."""
        if self.quiet:
            return
        payload = [[s.name, s.description, s.parameters] for s in schemas]
        tools = len(json.dumps(payload, default=str)) // 4
        system = estimate_tokens(self.history[:1])
        history = estimate_tokens(self.history[1:])
        _log_tokens(
            f"{self.name} step={step} in={response.input_tokens:,} out={response.output_tokens:,} "
            f"| est tools~{tools:,} ({len(schemas)}, {len(self.deferred_tools)} deferred) "
            f"system~{system:,} "
            f"history~{history:,} ({len(self.history) - 1} msgs)"
        )

    def _log_turn_tokens(self, steps: int, start_in: int, start_out: int, start_calls: int) -> None:
        if self.quiet:
            return
        _log_tokens(
            f"{self.name} turn total: {self.usage.llm_calls - start_calls} calls, {steps} steps, "
            f"in={self.usage.total_input_tokens - start_in:,} "
            f"out={self.usage.total_output_tokens - start_out:,}"
        )

    def _trace_since(self, user_message: UserMessage) -> Trace:
        """This run's messages: from its user message on.

        Found by identity because ``pre_llm`` hooks may rewrite the history
        (compaction keeps the user message but moves it).
        """
        for idx in range(len(self.history) - 1, -1, -1):
            if self.history[idx] is user_message:
                return self.history[idx:]
        return list(self.history)

    def _dispatch_pre_llm(self) -> None:
        if not self.hooks.has(HookEvent.PRE_LLM):
            return
        ctx = HookContext(
            event=HookEvent.PRE_LLM,
            agent=self,
            history=self.history,
            usage=self.usage,
        )
        self.hooks.dispatch(HookEvent.PRE_LLM, ctx)

    def _dispatch_chat_end(self, run: AgentRun) -> None:
        if not self.hooks.has(HookEvent.CHAT_END):
            return
        ctx = HookContext(
            event=HookEvent.CHAT_END,
            agent=self,
            history=self.history,
            usage=self.usage,
            run=run,
        )
        self.hooks.dispatch(HookEvent.CHAT_END, ctx)


def _log_tokens(message: str) -> None:
    # stderr, like the compaction trace, so it shows in a host's console
    # without depending on logging configuration.
    print(f"[tokens] {message}", file=sys.stderr)


__all__ = ["AgentRun", "BaseAgent", "EventHook", "NoticeSource", "Trace"]
