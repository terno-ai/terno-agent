"""Tool abstraction shared by all agents.

A `Tool` is a callable with a JSON-schema-described signature. Each provider
client renders the schema into the format its API expects (Anthropic
`input_schema`, OpenAI `function.parameters`, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from terno_agent.core.messages import ImagePart


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """What a tool returns when it has images as well as text.

    Most tools return a plain ``str``; this is only for tools that produce
    pictures (screenshots). ``text`` still goes through the output limiter.
    """

    text: str
    images: tuple[ImagePart, ...] = ()


@runtime_checkable
class Tool(Protocol):
    """Anything the agent can invoke as a tool."""

    @property
    def schema(self) -> ToolSchema: ...

    def run(self, **kwargs: Any) -> str | ToolOutput:
        """Run the tool and return a string result (or a `ToolOutput` when it
        also returns images).

        Implementations should return human/LLM-readable text. Raise
        `ToolError` for failures the agent should see as a tool error.
        """
        ...
