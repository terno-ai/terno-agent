"""LLM client protocol.

Every provider implementation accepts our neutral `Message` list and
`ToolSchema` list and returns an `AssistantMessage`. The agent loop never sees
provider-specific objects.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from terno_agent.core.messages import AssistantMessage, Message
from terno_agent.core.tool import ToolSchema

TextDeltaCallback = Callable[[str], None]


@dataclass(slots=True)
class LLMResponse:
    message: AssistantMessage
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0


# Models that take text only; an image sent to them is dropped or rejected.
_TEXT_ONLY_MODELS = ("gpt-3.5", "o1-mini", "o1-preview", "o3-mini", "gpt-4-0613",
                     "gpt-4-32k", "davinci", "babbage")


def sees_images(llm: object) -> bool:
    """Whether images in tool results reach this model.

    ``TERNO_LLM_IMAGES=true|false`` overrides; otherwise a client's own
    ``supports_images`` attribute, else every model but known text-only ones.
    """
    override = os.getenv("TERNO_LLM_IMAGES", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    own = getattr(llm, "supports_images", None)
    if isinstance(own, bool):
        return own
    model = str(getattr(llm, "model", "") or "").lower()
    return not any(name in model for name in _TEXT_ONLY_MODELS)


@runtime_checkable
class LLMClient(Protocol):
    """A provider-agnostic chat completion client.

    Implementations always stream internally and call ``on_text_delta`` for
    each text chunk as it arrives. The returned ``LLMResponse`` contains the
    fully assembled message including any tool calls.
    """

    model: str

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        *,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        on_text_delta: TextDeltaCallback | None = None,
    ) -> LLMResponse: ...
