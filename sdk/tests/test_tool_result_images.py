"""Images in tool results: agent loop, provider serialization, pruning."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from terno_agent.agents.base import BaseAgent
from terno_agent.agents.terno import TernoAgent
from terno_agent.core.compaction import (
    IMAGE_REMOVED_NOTE,
    estimate_tokens,
    prune_tool_images,
)
from terno_agent.core.hooks import HookEvent
from terno_agent.core.messages import (
    AssistantMessage,
    ImagePart,
    Message,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from terno_agent.core.tool import ToolOutput, ToolSchema
from terno_agent.llm import openai_client, terno_llm
from terno_agent.llm.anthropic_client import _to_anthropic
from terno_agent.llm.base import LLMResponse

_JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


@pytest.fixture
def image(tmp_path: Path) -> ImagePart:
    path = tmp_path / "shot.jpg"
    path.write_bytes(_JPEG)
    return ImagePart(attachment_id="shot", filename="shot.jpg", mime_type="image/jpeg", path=path)


class _ScriptedLLM:
    model = "scripted"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def complete(self, messages: list[Message], tools=None, **_kwargs) -> LLMResponse:
        if not self._responses:
            return LLMResponse(message=AssistantMessage(content="done"), stop_reason="end_turn")
        return self._responses.pop(0)


class _ScreenshotTool:
    def __init__(self, image: ImagePart, text: str = "Screenshot taken") -> None:
        self._image = image
        self._text = text

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="shot", description="take a screenshot", parameters={"type": "object"}
        )

    def run(self, **_kwargs) -> ToolOutput:
        return ToolOutput(text=self._text, images=(self._image,))


def _call_shot() -> LLMResponse:
    return LLMResponse(
        message=AssistantMessage(tool_calls=[ToolCall(id="c1", name="shot", arguments={})]),
        stop_reason="tool_use",
    )


def _tool_message(*results: ToolResult) -> ToolResultMessage:
    return ToolResultMessage(results=list(results))


# --------------------------------------------------------------------------- #
# Agent loop
# --------------------------------------------------------------------------- #


def test_agent_keeps_tool_output_images(image: ImagePart):
    agent = BaseAgent(_ScriptedLLM([_call_shot()]), "sys", [_ScreenshotTool(image)])
    agent.run("look")
    result = next(m for m in agent.history if isinstance(m, ToolResultMessage)).results[0]
    assert result.content == "Screenshot taken"
    assert result.images == (image,)
    assert not result.is_error


def test_notices_keep_images(image: ImagePart):
    agent = BaseAgent(_ScriptedLLM([_call_shot()]), "sys", [_ScreenshotTool(image)])
    agent.notice_sources.append(lambda: ["task finished"])
    agent.run("look")
    result = next(m for m in agent.history if isinstance(m, ToolResultMessage)).results[0]
    assert "task finished" in result.content
    assert result.images == (image,)


def test_plain_string_tools_unchanged():
    result = ToolResult(call_id="c", content="hi")
    assert result.images == ()


# --------------------------------------------------------------------------- #
# Provider serialization
# --------------------------------------------------------------------------- #


def test_anthropic_tool_result_with_image(image: ImagePart):
    payload = _to_anthropic(_tool_message(ToolResult("c1", "Screenshot taken", images=(image,))))
    content = payload["content"][0]["content"]
    assert content[0] == {"type": "text", "text": "Screenshot taken"}
    assert content[1]["type"] == "image"
    assert content[1]["source"]["media_type"] == "image/jpeg"
    assert base64.b64decode(content[1]["source"]["data"]) == _JPEG


def test_anthropic_skips_empty_text_block(image: ImagePart):
    payload = _to_anthropic(_tool_message(ToolResult("c1", "", images=(image,))))
    content = payload["content"][0]["content"]
    assert [block["type"] for block in content] == ["image"]


def test_anthropic_text_only_result_stays_string():
    payload = _to_anthropic(_tool_message(ToolResult("c1", "plain")))
    assert payload["content"][0]["content"] == "plain"


def test_openai_moves_images_to_user_message_after_tool_messages(image: ImagePart):
    out = openai_client._serialize_messages(
        [
            _tool_message(
                ToolResult("c1", "Screenshot taken", images=(image,)), ToolResult("c2", "ok")
            )
        ]
    )
    assert [m["role"] for m in out] == ["tool", "tool", "user"]
    assert out[0]["content"] == f"Screenshot taken\n{openai_client._IMAGE_NOTE}"
    assert out[1]["content"] == "ok"
    blocks = out[2]["content"]
    assert blocks[0] == {"type": "text", "text": "Image(s) returned by tool call c1:"}
    assert blocks[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_openai_without_images_adds_no_user_message():
    out = openai_client._serialize_messages([_tool_message(ToolResult("c1", "ok"))])
    assert out == [{"role": "tool", "tool_call_id": "c1", "content": "ok"}]


def test_terno_llm_shares_openai_serializer():
    assert terno_llm._serialize_messages is openai_client._serialize_messages


# --------------------------------------------------------------------------- #
# History size
# --------------------------------------------------------------------------- #


def test_estimate_tokens_counts_tool_images(image: ImagePart):
    without = estimate_tokens([_tool_message(ToolResult("c1", "x" * 40))])
    with_image = estimate_tokens([_tool_message(ToolResult("c1", "x" * 40, images=(image,)))])
    assert with_image - without == 1_000


def test_prune_keeps_newest_images(image: ImagePart):
    history: list[Message] = [UserMessage("go")]
    for n in range(4):
        history.append(_tool_message(ToolResult(f"c{n}", f"shot {n}", images=(image,))))
    dropped = prune_tool_images(history, keep_latest=2)
    results = [m.results[0] for m in history if isinstance(m, ToolResultMessage)]
    assert dropped == 2
    assert [len(r.images) for r in results] == [0, 0, 1, 1]
    assert results[0].content == f"shot 0\n{IMAGE_REMOVED_NOTE}"
    assert results[3].content == "shot 3"


def test_prune_splits_a_multi_image_result(image: ImagePart):
    other = ImagePart(attachment_id="b", filename="b.jpg", mime_type="image/jpeg", path=image.path)
    history: list[Message] = [_tool_message(ToolResult("c1", "two", images=(image, other)))]
    assert prune_tool_images(history, keep_latest=1) == 1
    assert history[0].results[0].images == (other,)


def test_prune_is_noop_without_images():
    history: list[Message] = [_tool_message(ToolResult("c1", "ok"))]
    assert prune_tool_images(history, keep_latest=2) == 0
    assert history[0].results[0].content == "ok"


def test_terno_agent_prunes_before_each_call(image: ImagePart, tmp_path: Path):
    llm = _ScriptedLLM([_call_shot(), _call_shot(), _call_shot()])
    agent = TernoAgent(llm, workdir=tmp_path, wire_task_events=False)
    agent.tools["shot"] = _ScreenshotTool(image)
    assert agent.hooks.has(HookEvent.PRE_LLM)
    agent.run("look three times")
    kept = sum(
        len(r.images)
        for m in agent.history
        if isinstance(m, ToolResultMessage)
        for r in m.results
    )
    # Three screenshots, then a final call that prunes before answering.
    assert kept == 2
