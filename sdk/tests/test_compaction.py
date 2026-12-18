"""Tests for core/compaction.py — history compaction, token estimation, rendering."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.core.compaction import (
    SUMMARY_HEADER,
    CompactionHook,
    _clip,
    _dumps,
    _is_summary,
    _render_call,
    _render_for_summary,
    _render_user_content,
    _split_current_turn,
    estimate_tokens,
)
from terno_agent.core.hooks import HookContext
from terno_agent.core.messages import (
    AssistantMessage,
    AttachmentManifestPart,
    FilePart,
    ImagePart,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)


# ---------------------------------------------------------------------------
# estimate_tokens
# ---------------------------------------------------------------------------


def test_estimate_tokens_empty():
    assert estimate_tokens([]) == 0


def test_estimate_tokens_system():
    msgs = [SystemMessage("hello world")]
    assert estimate_tokens(msgs) == len("hello world") // 4


def test_estimate_tokens_user_string():
    msgs = [UserMessage("test message")]
    assert estimate_tokens(msgs) == len("test message") // 4


def test_estimate_tokens_user_parts():
    msgs = [
        UserMessage([
            TextPart(text="hello"),
            ImagePart(attachment_id="1", filename="pic.png", mime_type="image/png", path=Path("/tmp/pic.png")),
            AttachmentManifestPart(text="manifest text"),
        ])
    ]
    result = estimate_tokens(msgs)
    assert result == (len("hello") + len("manifest text")) // 4 + 1000


def test_estimate_tokens_assistant():
    tc = ToolCall(id="1", name="read_file", arguments={"path": "/a.py"})
    msgs = [AssistantMessage(content="thinking", tool_calls=[tc])]
    expected_chars = len("thinking") + len("read_file") + len('{"path": "/a.py"}')
    assert estimate_tokens(msgs) == expected_chars // 4


def test_estimate_tokens_tool_result():
    msgs = [
        ToolResultMessage(results=[
            ToolResult(call_id="1", content="file contents here"),
            ToolResult(call_id="2", content="more stuff"),
        ])
    ]
    total_chars = len("file contents here") + len("more stuff")
    assert estimate_tokens(msgs) == total_chars // 4


# ---------------------------------------------------------------------------
# _clip
# ---------------------------------------------------------------------------


def test_clip_short():
    assert _clip("hello", 100) == "hello"


def test_clip_at_limit():
    text = "x" * 50
    assert _clip(text, 50) == text


def test_clip_long():
    text = "a" * 100
    result = _clip(text, 20)
    assert "omitted" in result
    assert result.startswith("a" * 10)
    assert result.endswith("a" * 10)


# ---------------------------------------------------------------------------
# _dumps
# ---------------------------------------------------------------------------


def test_dumps_dict():
    result = _dumps({"key": "val"})
    assert '"key"' in result


def test_dumps_non_serializable():
    result = _dumps(object())
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# _is_summary
# ---------------------------------------------------------------------------


def test_is_summary_true():
    msg = AssistantMessage(content=f"{SUMMARY_HEADER}\nSummary text here.")
    assert _is_summary(msg) is True


def test_is_summary_not_assistant():
    msg = UserMessage("hello")
    assert _is_summary(msg) is False


def test_is_summary_has_tool_calls():
    msg = AssistantMessage(
        content=f"{SUMMARY_HEADER}\ntext",
        tool_calls=[ToolCall(id="1", name="x", arguments={})],
    )
    assert _is_summary(msg) is False


def test_is_summary_wrong_prefix():
    msg = AssistantMessage(content="Just a regular message.")
    assert _is_summary(msg) is False


# ---------------------------------------------------------------------------
# _render_call
# ---------------------------------------------------------------------------


def test_render_call_simple():
    tc = ToolCall(id="1", name="read_file", arguments={"path": "/a.py"})
    result = _render_call(tc)
    assert "read_file" in result
    assert "path=/a.py" in result


def test_render_call_bulky_arg():
    tc = ToolCall(id="1", name="write_file", arguments={"content": "x" * 500})
    result = _render_call(tc)
    assert "chars]" in result  # bulky args get replaced with size


def test_render_call_no_args():
    tc = ToolCall(id="1", name="list_tasks", arguments={})
    result = _render_call(tc)
    assert "list_tasks()" == result


# ---------------------------------------------------------------------------
# _render_user_content
# ---------------------------------------------------------------------------


def test_render_user_content_string():
    assert _render_user_content("hello") == "hello"


def test_render_user_content_parts():
    parts = [
        TextPart(text="some text"),
        AttachmentManifestPart(text="manifest"),
        ImagePart(attachment_id="img1", filename="pic.png", mime_type="image/png", path=Path("/tmp/pic.png")),
        FilePart(
            attachment_id="f1",
            filename="file.txt",
            mime_type="text/plain",
            size_bytes=100,
            sha256="abc123",
            text="file content",
        ),
    ]
    result = _render_user_content(parts)
    assert "some text" in result
    assert "manifest" in result
    assert "image attachment" in result
    assert "file attachment" in result
    assert "contents omitted" in result


# ---------------------------------------------------------------------------
# _render_for_summary
# ---------------------------------------------------------------------------


def test_render_for_summary_all_types():
    msgs = [
        SystemMessage("system note"),
        UserMessage("user question"),
        AssistantMessage(
            content="thinking",
            tool_calls=[ToolCall(id="1", name="bash", arguments={"cmd": "ls"})],
        ),
        ToolResultMessage(results=[
            ToolResult(call_id="1", content="file1\nfile2"),
        ]),
        ToolResultMessage(results=[
            ToolResult(call_id="2", content="", is_error=True),
        ]),
    ]
    result = _render_for_summary(msgs)
    assert "SYSTEM_NOTE:" in result
    assert "USER:" in result
    assert "ASSISTANT:" in result
    assert "[tool_call]" in result
    assert "TOOL_RESULT [ok]:" in result
    assert "TOOL_RESULT [ERROR]:" in result


def test_render_for_summary_assistant_no_content():
    msgs = [AssistantMessage(content="")]
    result = _render_for_summary(msgs)
    assert "ASSISTANT:" in result


# ---------------------------------------------------------------------------
# _split_current_turn
# ---------------------------------------------------------------------------


def test_split_current_turn_empty():
    assert _split_current_turn([], 3, 5000) is None


def test_split_current_turn_no_user_message():
    result = _split_current_turn([SystemMessage("sys")], 3, 5000)
    assert result is None


def test_split_current_turn_basic():
    history = [
        SystemMessage("system"),
        UserMessage("old question"),
        AssistantMessage(content="old answer"),
        UserMessage("new question"),
        AssistantMessage(content="step 1", tool_calls=[ToolCall(id="1", name="a", arguments={})]),
        ToolResultMessage(results=[ToolResult(call_id="1", content="r1")]),
    ]
    result = _split_current_turn(history, keep_steps=3, kept_budget_tokens=10_000)
    assert result is not None
    system_msg, head, kept = result
    assert isinstance(system_msg, SystemMessage)
    assert system_msg.content == "system"
    assert any(isinstance(m, UserMessage) and m.content == "new question" for m in kept)


def test_split_current_turn_no_system():
    history = [
        UserMessage("question"),
        AssistantMessage(content="answer"),
    ]
    result = _split_current_turn(history, keep_steps=1, kept_budget_tokens=10_000)
    assert result is not None
    system_msg, head, kept = result
    assert system_msg.content == ""


def test_split_current_turn_reduces_steps_on_budget():
    history = [
        SystemMessage("s"),
        UserMessage("q"),
        AssistantMessage(content="a" * 10000),
        ToolResultMessage(results=[ToolResult(call_id="1", content="r" * 10000)]),
        AssistantMessage(content="b" * 10000),
        ToolResultMessage(results=[ToolResult(call_id="2", content="s" * 10000)]),
    ]
    result = _split_current_turn(history, keep_steps=5, kept_budget_tokens=100)
    assert result is not None


# ---------------------------------------------------------------------------
# CompactionHook.__call__
# ---------------------------------------------------------------------------


def _make_hook_ctx(history, agent=None):
    ctx = MagicMock(spec=HookContext)
    ctx.history = history
    ctx.agent = agent
    ctx.run = None
    return ctx


def test_compaction_hook_emits_context_usage():
    hook = CompactionHook(llm=MagicMock(), trigger_tokens=100_000)
    history = [
        SystemMessage("system"),
        UserMessage("hi"),
    ]
    agent = MagicMock()
    ctx = _make_hook_ctx(history, agent=agent)
    hook(ctx)
    agent._emit.assert_called_once()
    event = agent._emit.call_args[0][0]
    assert hasattr(event, "history_tokens")


def test_compaction_hook_no_compaction_below_trigger():
    hook = CompactionHook(llm=MagicMock(), trigger_tokens=100_000)
    history = [SystemMessage("s"), UserMessage("short")]
    ctx = _make_hook_ctx(history)
    hook(ctx)
    assert len(ctx.history) == 2  # unchanged


def test_compaction_hook_triggers_summary():
    llm = MagicMock()
    response = MagicMock()
    response.message.content = "Here is the summary."
    response.input_tokens = 100
    response.output_tokens = 50
    llm.complete.return_value = response

    history = [
        SystemMessage("system prompt"),
        UserMessage("old question " * 500),
        AssistantMessage(content="old answer " * 500),
        UserMessage("new question"),
        AssistantMessage(
            content="step1",
            tool_calls=[ToolCall(id="1", name="bash", arguments={"cmd": "ls"})],
        ),
        ToolResultMessage(results=[ToolResult(call_id="1", content="result " * 100)]),
    ]
    agent = MagicMock()
    ctx = _make_hook_ctx(history, agent=agent)
    hook = CompactionHook(
        llm=llm,
        trigger_tokens=10,
        target_tokens=5,
        keep_steps=1,
        max_summary_tokens=100,
    )
    hook(ctx)
    llm.complete.assert_called_once()
    assert any(
        isinstance(m, AssistantMessage) and SUMMARY_HEADER in (m.content or "")
        for m in ctx.history
    )


def test_compaction_hook_summary_failure_sets_retry():
    llm = MagicMock()
    llm.complete.side_effect = RuntimeError("LLM error")

    history = [
        SystemMessage("s"),
        UserMessage("old " * 500),
        AssistantMessage(content="answer " * 500),
        UserMessage("new"),
    ]
    agent = MagicMock()
    ctx = _make_hook_ctx(history, agent=agent)
    hook = CompactionHook(
        llm=llm,
        trigger_tokens=10,
        target_tokens=5,
        keep_steps=1,
    )
    hook(ctx)
    assert hook._retry_at_tokens > 0


def test_compaction_hook_skips_when_head_is_all_summaries():
    llm = MagicMock()
    history = [
        SystemMessage("s"),
        AssistantMessage(content=f"{SUMMARY_HEADER}\nold summary"),
        UserMessage("new question"),
    ]
    ctx = _make_hook_ctx(history)
    hook = CompactionHook(
        llm=llm,
        trigger_tokens=1,
        target_tokens=0,
        keep_steps=0,
    )
    hook(ctx)
    llm.complete.assert_not_called()


def test_compaction_hook_no_agent():
    hook = CompactionHook(llm=MagicMock(), trigger_tokens=100_000)
    ctx = _make_hook_ctx([SystemMessage("s"), UserMessage("hi")], agent=None)
    hook(ctx)  # should not crash
