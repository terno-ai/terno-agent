"""Keep old browser snapshots from filling the context.

A snapshot is up to a few thousand characters and is re-sent on every later
LLM call. Once the page has moved on, an old one only costs tokens (and its
refs are stale), so all but the newest are cut to their ``Page:`` line.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from terno_agent.core.hooks import HookContext
from terno_agent.core.messages import AssistantMessage, Message, ToolResultMessage

SNAPSHOT_TOOL = "browser_snapshot"
SNAPSHOT_REMOVED_NOTE = "[older snapshot removed to save tokens; take a new one if needed]"


@dataclass
class BrowserSnapshotPruner:
    """``pre_llm`` hook: keep the newest ``keep_latest`` snapshots in full."""

    keep_latest: int = 1

    def __call__(self, ctx: HookContext) -> None:
        prune_old_snapshots(ctx.history, self.keep_latest)


def prune_old_snapshots(history: list[Message], keep_latest: int = 1) -> int:
    """Cut all but the newest ``keep_latest`` snapshot results to a one-line
    summary, in place. Returns how many were cut."""
    snapshot_calls = {
        call.id
        for message in history
        if isinstance(message, AssistantMessage)
        for call in message.tool_calls
        if call.name == SNAPSHOT_TOOL
    }
    kept = 0
    cut = 0
    for message in reversed(history):
        if not isinstance(message, ToolResultMessage):
            continue
        for i in range(len(message.results) - 1, -1, -1):
            result = message.results[i]
            if result.call_id not in snapshot_calls or result.is_error:
                continue
            if SNAPSHOT_REMOVED_NOTE in result.content:
                continue
            if kept < keep_latest:
                kept += 1
                continue
            message.results[i] = replace(result, content=_summary(result.content))
            cut += 1
    return cut


def _summary(content: str) -> str:
    page = next((line for line in content.splitlines() if line.startswith("Page: ")), "")
    return f"{page}\n{SNAPSHOT_REMOVED_NOTE}" if page else SNAPSHOT_REMOVED_NOTE
