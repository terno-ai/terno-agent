"""Old browser snapshots are cut to one line before each LLM call."""

from terno_agent.config import BrowserConfig
from terno_agent.core.messages import AssistantMessage, ToolCall, ToolResult, ToolResultMessage
from terno_agent.tools.browser.history import SNAPSHOT_REMOVED_NOTE, prune_old_snapshots


def _turn(call_id: str, name: str, content: str):
    return [
        AssistantMessage(tool_calls=[ToolCall(id=call_id, name=name, arguments={})]),
        ToolResultMessage([ToolResult(call_id=call_id, content=content)]),
    ]


def _snapshot(title: str) -> str:
    return f"<untrusted_page_content>\nPage: '{title}' https://x.test/\n" + "x" * 3000


def test_keeps_the_newest_snapshot_and_cuts_older_ones():
    history = [
        *_turn("a", "browser_snapshot", _snapshot("One")),
        *_turn("b", "browser_click", "Clicked e3."),
        *_turn("c", "browser_snapshot", _snapshot("Two")),
    ]
    assert prune_old_snapshots(history) == 1
    old, click, new = (history[i].results[0].content for i in (1, 3, 5))
    assert old == f"Page: 'One' https://x.test/\n{SNAPSHOT_REMOVED_NOTE}"
    assert click == "Clicked e3."
    assert new == _snapshot("Two")
    assert prune_old_snapshots(history) == 0  # idempotent


def test_errors_are_left_alone():
    history = [
        AssistantMessage(tool_calls=[ToolCall(id="a", name="browser_snapshot", arguments={})]),
        ToolResultMessage([ToolResult(call_id="a", content="boom", is_error=True)]),
        *_turn("b", "browser_snapshot", _snapshot("Two")),
    ]
    assert prune_old_snapshots(history) == 0


def test_kill_switch_env(monkeypatch):
    monkeypatch.setenv("TERNO_BROWSER_ENABLED", "false")
    assert not BrowserConfig.from_env().enabled
    monkeypatch.delenv("TERNO_BROWSER_ENABLED")
    assert BrowserConfig.from_env().enabled
