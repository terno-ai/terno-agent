"""Tool that spawns a fresh `TernoAgent` as a subagent.

The subagent shares the parent's LLM client, working directory, task
store, and event hook, but starts with a caller-supplied system prompt
and no message history. The tool returns the subagent's final answer
as plain text.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from terno_agent.core.cancel import CancelToken
from terno_agent.core.events import EventHook
from terno_agent.core.exceptions import ToolError
from terno_agent.core.tool import ToolSchema
from terno_agent.llm.base import LLMClient
from terno_agent.sandbox.base import Sandbox

if TYPE_CHECKING:
    from terno_agent.core.hooks import PreToolUseHook
    from terno_agent.core.tool_output import ToolOutputLimiter
    from terno_agent.mcp.manager import McpManager
    from terno_agent.tools.ask_user import AskCallback
    from terno_agent.tools.tasks import TaskStore


@dataclass
class SpawnAgentTool:
    # Each call builds its own subagent, so several can run at once; each
    # one's events reach the host together, tagged with its call's id, when
    # it finishes (see core/parallel.py).
    parallel_safe = True

    llm: LLMClient
    workdir: Path
    task_store: TaskStore
    sandbox: Sandbox | None = None
    mcp_manager: McpManager | None = None
    bash_timeout_s: int = 120
    run_python_timeout_s: int = 30
    max_iterations: int | None = None
    on_event: EventHook | None = None
    cancel_token: CancelToken | None = None
    ask_callback: AskCallback | None = None
    permission_hook: PreToolUseHook | None = None
    tool_output_limiter: ToolOutputLimiter | None = None
    defer_mcp_tools: bool = False
    defer_mcp_min_tokens: int = 3_000
    # Tool cap for the subagent's requests (see ``Config.max_tools``).
    max_tools: int | None = None
    # Parallel tool calls inside the subagent (see ``Config``).
    parallel_tool_calls: bool = True
    max_parallel_tools: int = 4
    tool_thread_cleanup: Callable[[], None] | None = None

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="spawn_agent",
            description=(
                "Spawn a fresh Terno subagent with a caller-supplied system "
                "prompt and run it on a task. The subagent has the same tools "
                "you do (recursively) and returns its final answer as a "
                "string. Use this to parallelize independent work or to "
                "isolate a focused subtask from your context — the subagent "
                "does not see your messages, so the prompt + task must be "
                "self-contained."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": (
                            "System prompt for the subagent. Describes its "
                            "role, scope, and any rules it should follow."
                        ),
                    },
                    "task": {
                        "type": "string",
                        "description": (
                            "The initial user-message task for the subagent. "
                            "If omitted, the prompt is used as the task."
                        ),
                    },
                },
                "required": ["prompt"],
            },
        )

    def run(self, **kwargs: Any) -> str:
        prompt = (kwargs.get("prompt") or "").strip()
        if not prompt:
            raise ToolError("spawn_agent requires a 'prompt' argument.")
        task = (kwargs.get("task") or prompt).strip()

        from terno_agent.agents.terno import TernoAgent

        subagent = TernoAgent(
            self.llm,
            system_prompt=prompt,
            workdir=self.workdir,
            task_store=self.task_store,
            # The subagent shares the parent's store; the parent already
            # observes it, so don't overwrite the change callback.
            wire_task_events=False,
            sandbox=self.sandbox,
            mcp_manager=self.mcp_manager,
            bash_timeout_s=self.bash_timeout_s,
            run_python_timeout_s=self.run_python_timeout_s,
            max_iterations=self.max_iterations,
            on_event=self.on_event,
            cancel_token=self.cancel_token,
            ask_callback=self.ask_callback,
            permission_hook=self.permission_hook,
            tool_output_limiter=self.tool_output_limiter,
            defer_mcp_tools=self.defer_mcp_tools,
            defer_mcp_min_tokens=self.defer_mcp_min_tokens,
            max_tools=self.max_tools,
            parallel_tool_calls=self.parallel_tool_calls,
            max_parallel_tools=self.max_parallel_tools,
            tool_thread_cleanup=self.tool_thread_cleanup,
        )
        result = subagent.run(task)
        return result.answer


__all__ = ["SpawnAgentTool"]
