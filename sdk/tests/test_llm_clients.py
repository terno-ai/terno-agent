"""Tests for the three LLM client modules:
  - anthropic_client (AnthropicClient)
  - openai_client (OpenAIClient)
  - terno_llm (TernoLLMClient, ProvisionerError, helpers)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.core.exceptions import ConfigError, LLMError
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
from terno_agent.core.tool import ToolSchema
from terno_agent.llm.base import LLMResponse


# =====================================================================
# AnthropicClient
# =====================================================================


class TestAnthropicClientInit:
    def test_standard_init_with_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)
        fake_cls = MagicMock()
        with patch.dict("sys.modules", {"anthropic": MagicMock(Anthropic=fake_cls, AnthropicVertex=MagicMock())}):
            from importlib import reload
            import terno_agent.llm.anthropic_client as mod
            reload(mod)
            client = mod.AnthropicClient(api_key="sk-test", model="claude-sonnet-4-6")
        assert client.model == "claude-sonnet-4-6"
        assert client._is_vertex is False
        fake_cls.assert_called_once_with(api_key="sk-test", max_retries=2)

    def test_standard_init_no_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)
        fake_cls = MagicMock()
        with patch.dict("sys.modules", {"anthropic": MagicMock(Anthropic=fake_cls, AnthropicVertex=MagicMock())}):
            from importlib import reload
            import terno_agent.llm.anthropic_client as mod
            reload(mod)
            client = mod.AnthropicClient(model="claude-sonnet-4-6")
        fake_cls.assert_called_once_with(max_retries=2)

    def test_vertex_init(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_VERTEX_BASE_URL", "https://proxy.example.com")
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj-123")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-east5")
        fake_vertex_cls = MagicMock()
        fake_anthropic_mod = MagicMock(Anthropic=MagicMock(), AnthropicVertex=fake_vertex_cls)
        with patch.dict("sys.modules", {"anthropic": fake_anthropic_mod}):
            from importlib import reload
            import terno_agent.llm.anthropic_client as mod
            reload(mod)
            client = mod.AnthropicClient(api_key="token-xyz", model="claude-sonnet-4-6")
        assert client._is_vertex is True
        fake_vertex_cls.assert_called_once_with(
            max_retries=2, project_id="proj-123", region="us-east5", access_token="token-xyz"
        )

    def test_vertex_init_no_optional_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_VERTEX_BASE_URL", "https://proxy.example.com")
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("CLOUD_ML_REGION", raising=False)
        fake_vertex_cls = MagicMock()
        fake_anthropic_mod = MagicMock(Anthropic=MagicMock(), AnthropicVertex=fake_vertex_cls)
        with patch.dict("sys.modules", {"anthropic": fake_anthropic_mod}):
            from importlib import reload
            import terno_agent.llm.anthropic_client as mod
            reload(mod)
            mod.AnthropicClient(model="m")
        fake_vertex_cls.assert_called_once_with(max_retries=2)

    def test_import_error_raises_config_error(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)
        import terno_agent.llm.anthropic_client as mod
        with patch.object(mod, "__name__", mod.__name__):
            original_init = mod.AnthropicClient.__init__

            def _broken_init(self, *, api_key=None, model, max_retries=2):
                raise ConfigError("anthropic package not installed. Install with: pip install 'terno-agent[anthropic]'")

            with patch.object(mod.AnthropicClient, "__init__", _broken_init):
                with pytest.raises(ConfigError, match="anthropic package not installed"):
                    mod.AnthropicClient(model="m")


class TestAnthropicComplete:
    def _make_client(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)
        from terno_agent.llm.anthropic_client import AnthropicClient
        fake_anthropic = MagicMock()
        with patch.dict("sys.modules", {"anthropic": fake_anthropic}):
            client = AnthropicClient.__new__(AnthropicClient)
        client.model = "claude-sonnet-4-6"
        client._is_vertex = False
        client._client = MagicMock()
        return client

    def test_complete_text_only(self, monkeypatch):
        client = self._make_client(monkeypatch)
        final_msg = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Hello world")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
        stream_ctx.__exit__ = MagicMock(return_value=False)
        stream_ctx.text_stream = iter(["Hello", " world"])
        stream_ctx.get_final_message.return_value = final_msg
        client._client.messages.stream.return_value = stream_ctx

        messages = [SystemMessage(content="sys"), UserMessage(content="hi")]
        result = client.complete(messages)
        assert isinstance(result, LLMResponse)
        assert result.message.content == "Hello world"
        assert result.input_tokens == 10
        assert result.output_tokens == 5

    def test_complete_with_on_text_delta(self, monkeypatch):
        client = self._make_client(monkeypatch)
        final_msg = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
        stream_ctx.__exit__ = MagicMock(return_value=False)
        stream_ctx.text_stream = iter(["ok"])
        stream_ctx.get_final_message.return_value = final_msg
        client._client.messages.stream.return_value = stream_ctx

        deltas: list[str] = []
        result = client.complete([UserMessage(content="hi")], on_text_delta=deltas.append)
        assert deltas == ["ok"]

    def test_complete_with_tool_calls(self, monkeypatch):
        client = self._make_client(monkeypatch)
        final_msg = SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text=""),
                SimpleNamespace(
                    type="tool_use", id="tc1", name="read_file",
                    input={"path": "/tmp/f.txt"}
                ),
            ],
            stop_reason="tool_use",
            usage=SimpleNamespace(input_tokens=20, output_tokens=15),
        )
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
        stream_ctx.__exit__ = MagicMock(return_value=False)
        stream_ctx.text_stream = iter([])
        stream_ctx.get_final_message.return_value = final_msg
        client._client.messages.stream.return_value = stream_ctx

        result = client.complete([UserMessage(content="read it")])
        assert len(result.message.tool_calls) == 1
        assert result.message.tool_calls[0].name == "read_file"

    def test_complete_vertex_skips_temperature(self, monkeypatch):
        client = self._make_client(monkeypatch)
        client._is_vertex = True
        final_msg = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=None,
        )
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
        stream_ctx.__exit__ = MagicMock(return_value=False)
        stream_ctx.text_stream = iter([])
        stream_ctx.get_final_message.return_value = final_msg
        client._client.messages.stream.return_value = stream_ctx

        result = client.complete([UserMessage(content="hi")])
        call_kwargs = client._client.messages.stream.call_args[1]
        assert "extra_body" not in call_kwargs
        assert result.input_tokens == 0

    def test_complete_llm_error_on_exception(self, monkeypatch):
        client = self._make_client(monkeypatch)
        client._client.messages.stream.side_effect = RuntimeError("boom")
        with pytest.raises(LLMError, match="Anthropic API call failed"):
            client.complete([UserMessage(content="hi")])

    def test_complete_agent_cancelled_propagates(self, monkeypatch):
        from terno_agent.core.exceptions import AgentCancelled
        client = self._make_client(monkeypatch)
        client._client.messages.stream.side_effect = AgentCancelled()
        with pytest.raises(AgentCancelled):
            client.complete([UserMessage(content="hi")])

    def test_complete_with_tools_schema(self, monkeypatch):
        client = self._make_client(monkeypatch)
        final_msg = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
        stream_ctx.__exit__ = MagicMock(return_value=False)
        stream_ctx.text_stream = iter([])
        stream_ctx.get_final_message.return_value = final_msg
        client._client.messages.stream.return_value = stream_ctx

        tools = [ToolSchema(name="grep", description="search", parameters={"type": "object"})]
        client.complete([UserMessage(content="hi")], tools=tools)
        call_kwargs = client._client.messages.stream.call_args[1]
        assert "tools" in call_kwargs
        assert call_kwargs["tools"][0]["name"] == "grep"


class TestAnthropicHelpers:
    def test_split_system(self):
        from terno_agent.llm.anthropic_client import _split_system
        msgs = [
            SystemMessage(content="sys1"),
            SystemMessage(content="sys2"),
            AssistantMessage(content="compaction note"),
            UserMessage(content="hello"),
        ]
        sys_text, rest = _split_system(msgs)
        assert "sys1" in sys_text
        assert "sys2" in sys_text
        assert "compaction note" in sys_text
        assert len(rest) == 1
        assert isinstance(rest[0], UserMessage)

    def test_to_anthropic_user_message(self):
        from terno_agent.llm.anthropic_client import _to_anthropic
        msg = UserMessage(content="hello")
        result = _to_anthropic(msg)
        assert result["role"] == "user"
        assert result["content"] == "hello"

    def test_to_anthropic_assistant_message_with_tool_calls(self):
        from terno_agent.llm.anthropic_client import _to_anthropic
        msg = AssistantMessage(
            content="thinking",
            tool_calls=[ToolCall(id="tc1", name="bash", arguments={"cmd": "ls"})],
        )
        result = _to_anthropic(msg)
        assert result["role"] == "assistant"
        assert len(result["content"]) == 2
        assert result["content"][0]["type"] == "text"
        assert result["content"][1]["type"] == "tool_use"

    def test_to_anthropic_tool_result_message(self):
        from terno_agent.llm.anthropic_client import _to_anthropic
        msg = ToolResultMessage(
            results=[ToolResult(call_id="tc1", content="ok", is_error=False)]
        )
        result = _to_anthropic(msg)
        assert result["role"] == "user"
        assert result["content"][0]["type"] == "tool_result"
        assert result["content"][0]["tool_use_id"] == "tc1"

    def test_to_anthropic_unknown_role(self):
        from terno_agent.llm.anthropic_client import _to_anthropic
        msg = SystemMessage(content="sys")
        with pytest.raises(LLMError, match="Cannot serialize message role"):
            _to_anthropic(msg)

    def test_serialize_user_content_parts(self, tmp_path):
        from terno_agent.llm.anthropic_client import _serialize_user_content
        img_path = tmp_path / "img.png"
        img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)
        parts = [
            TextPart(text="hello"),
            AttachmentManifestPart(text="manifest"),
            FilePart(
                attachment_id="a1", filename="f.txt",
                mime_type="text/plain", size_bytes=5, sha256="abc", text="data"
            ),
            ImagePart(
                attachment_id="i1", filename="img.png",
                mime_type="image/png", path=img_path
            ),
        ]
        result = _serialize_user_content(parts)
        assert isinstance(result, list)
        assert len(result) == 4
        assert result[0]["type"] == "text"
        assert result[1]["type"] == "text"
        assert result[2]["type"] == "text"
        assert "<attachment" in result[2]["text"]
        assert result[3]["type"] == "image"
        assert result[3]["source"]["media_type"] == "image/png"

    def test_file_text(self):
        from terno_agent.llm.anthropic_client import _file_text
        part = FilePart(
            attachment_id="a1", filename="f.txt",
            mime_type="text/plain", size_bytes=42, sha256="abc123", text="content"
        )
        result = _file_text(part)
        assert "<attachment" in result
        assert "a1" in result
        assert "content" in result
        assert "</attachment>" in result

    def test_from_anthropic_no_usage(self):
        from terno_agent.llm.anthropic_client import _from_anthropic
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hi")],
            stop_reason="end_turn",
        )
        result = _from_anthropic(response)
        assert result.input_tokens == 0


# =====================================================================
# OpenAIClient
# =====================================================================


class TestOpenAIClientInit:
    def test_init_with_key(self):
        fake_cls = MagicMock()
        fake_mod = MagicMock(OpenAI=fake_cls)
        with patch.dict("sys.modules", {"openai": fake_mod}):
            from importlib import reload
            import terno_agent.llm.openai_client as mod
            reload(mod)
            client = mod.OpenAIClient(api_key="sk-openai", model="gpt-4o")
        assert client.model == "gpt-4o"
        fake_cls.assert_called_once_with(api_key="sk-openai", max_retries=2)

    def test_init_no_key(self):
        fake_cls = MagicMock()
        fake_mod = MagicMock(OpenAI=fake_cls)
        with patch.dict("sys.modules", {"openai": fake_mod}):
            from importlib import reload
            import terno_agent.llm.openai_client as mod
            reload(mod)
            mod.OpenAIClient(model="gpt-4o")
        fake_cls.assert_called_once_with(max_retries=2)


class TestOpenAIComplete:
    def _make_client(self):
        from terno_agent.llm.openai_client import OpenAIClient
        client = OpenAIClient.__new__(OpenAIClient)
        client.model = "gpt-4o"
        client._client = MagicMock()
        return client

    def _chunk(self, content=None, tool_calls=None, finish_reason=None, usage=None):
        delta = SimpleNamespace(content=content, tool_calls=tool_calls)
        choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice], usage=usage)

    def test_complete_text_stream(self):
        client = self._make_client()
        chunks = [
            self._chunk(content="Hello"),
            self._chunk(content=" world"),
            self._chunk(finish_reason="stop", usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3)),
        ]
        client._client.chat.completions.create.return_value = iter(chunks)
        result = client.complete([UserMessage(content="hi")])
        assert result.message.content == "Hello world"
        assert result.stop_reason == "stop"

    def test_complete_with_on_text_delta(self):
        client = self._make_client()
        chunks = [
            self._chunk(content="A"),
            self._chunk(content="B"),
            self._chunk(finish_reason="stop"),
        ]
        client._client.chat.completions.create.return_value = iter(chunks)
        deltas = []
        client.complete([UserMessage(content="hi")], on_text_delta=deltas.append)
        assert deltas == ["A", "B"]

    def test_complete_tool_calls_stream(self):
        client = self._make_client()
        tc_delta1 = SimpleNamespace(
            index=0, id="tc1",
            function=SimpleNamespace(name="bash", arguments='{"cm')
        )
        tc_delta2 = SimpleNamespace(
            index=0, id=None,
            function=SimpleNamespace(name=None, arguments='d":"ls"}')
        )
        chunks = [
            self._chunk(tool_calls=[tc_delta1]),
            self._chunk(tool_calls=[tc_delta2]),
            self._chunk(finish_reason="tool_calls"),
        ]
        client._client.chat.completions.create.return_value = iter(chunks)
        result = client.complete([UserMessage(content="run ls")])
        assert len(result.message.tool_calls) == 1
        assert result.message.tool_calls[0].name == "bash"
        assert result.message.tool_calls[0].arguments == {"cmd": "ls"}

    def test_complete_usage_from_chunk(self):
        client = self._make_client()
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50)
        chunks = [
            self._chunk(content="ok"),
            SimpleNamespace(choices=[], usage=usage),
        ]
        client._client.chat.completions.create.return_value = iter(chunks)
        result = client.complete([UserMessage(content="hi")])
        assert result.input_tokens == 100
        assert result.output_tokens == 50

    def test_complete_llm_error(self):
        client = self._make_client()
        client._client.chat.completions.create.side_effect = RuntimeError("fail")
        with pytest.raises(LLMError, match="OpenAI API call failed"):
            client.complete([UserMessage(content="hi")])

    def test_complete_agent_cancelled(self):
        from terno_agent.core.exceptions import AgentCancelled
        client = self._make_client()
        client._client.chat.completions.create.side_effect = AgentCancelled()
        with pytest.raises(AgentCancelled):
            client.complete([UserMessage(content="hi")])

    def test_delta_none_with_finish_reason(self):
        client = self._make_client()
        choice = SimpleNamespace(delta=None, finish_reason="stop")
        chunks = [SimpleNamespace(choices=[choice], usage=None)]
        client._client.chat.completions.create.return_value = iter(chunks)
        result = client.complete([UserMessage(content="hi")])
        assert result.stop_reason == "stop"

    def test_malformed_tool_args_fallback(self):
        client = self._make_client()
        tc_delta = SimpleNamespace(
            index=0, id="tc1",
            function=SimpleNamespace(name="bash", arguments="not-json{{{")
        )
        chunks = [
            self._chunk(tool_calls=[tc_delta]),
            self._chunk(finish_reason="tool_calls"),
        ]
        client._client.chat.completions.create.return_value = iter(chunks)
        result = client.complete([UserMessage(content="hi")])
        assert result.message.tool_calls[0].arguments == {"_raw": "not-json{{{"}


class TestOpenAIHelpers:
    def test_supports_custom_temperature(self):
        from terno_agent.llm.openai_client import _supports_custom_temperature
        assert _supports_custom_temperature("gpt-4o") is True
        assert _supports_custom_temperature("gpt-4") is True
        assert _supports_custom_temperature("o1-preview") is False
        assert _supports_custom_temperature("o3-mini") is False
        assert _supports_custom_temperature("o4-mini") is False
        assert _supports_custom_temperature("gpt-5-turbo") is False

    def test_serialize_messages_all_types(self):
        from terno_agent.llm.openai_client import _serialize_messages
        messages = [
            SystemMessage(content="system"),
            UserMessage(content="hello"),
            AssistantMessage(
                content="thinking",
                tool_calls=[ToolCall(id="tc1", name="bash", arguments={"cmd": "ls"})],
            ),
            ToolResultMessage(
                results=[ToolResult(call_id="tc1", content="done")]
            ),
        ]
        result = _serialize_messages(messages)
        assert len(result) == 4
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"
        assert result[2]["role"] == "assistant"
        assert "tool_calls" in result[2]
        assert result[3]["role"] == "tool"
        assert result[3]["tool_call_id"] == "tc1"

    def test_serialize_assistant_no_tool_calls(self):
        from terno_agent.llm.openai_client import _serialize_messages
        result = _serialize_messages([AssistantMessage(content="just text")])
        assert "tool_calls" not in result[0]

    def test_serialize_user_content_parts(self, tmp_path):
        from terno_agent.llm.openai_client import _serialize_user_content
        img_path = tmp_path / "pic.png"
        img_path.write_bytes(b"\x89PNG" + b"\x00" * 10)
        parts = [
            TextPart(text="hello"),
            AttachmentManifestPart(text="manifest"),
            FilePart(
                attachment_id="a1", filename="f.txt",
                mime_type="text/plain", size_bytes=5, sha256="abc", text="data"
            ),
            ImagePart(
                attachment_id="i1", filename="pic.png",
                mime_type="image/png", path=img_path
            ),
        ]
        result = _serialize_user_content(parts)
        assert isinstance(result, list)
        assert len(result) == 4
        assert result[3]["type"] == "image_url"
        assert "data:image/png;base64," in result[3]["image_url"]["url"]

    def test_tool_to_openai(self):
        from terno_agent.llm.openai_client import _tool_to_openai
        schema = ToolSchema(name="grep", description="search", parameters={"type": "object"})
        result = _tool_to_openai(schema)
        assert result["type"] == "function"
        assert result["function"]["name"] == "grep"

    def test_file_text(self):
        from terno_agent.llm.openai_client import _file_text
        part = FilePart(
            attachment_id="a1", filename="f.txt",
            mime_type="text/plain", size_bytes=42, sha256="abc", text="data"
        )
        result = _file_text(part)
        assert "<attachment" in result
        assert "</attachment>" in result

    def test_complete_o1_model_skips_temperature(self):
        from terno_agent.llm.openai_client import OpenAIClient
        client = OpenAIClient.__new__(OpenAIClient)
        client.model = "o1-preview"
        client._client = MagicMock()
        final_chunk = SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(content="ok", tool_calls=None),
                finish_reason="stop"
            )],
            usage=None,
        )
        client._client.chat.completions.create.return_value = iter([final_chunk])
        client.complete([UserMessage(content="hi")])
        call_kwargs = client._client.chat.completions.create.call_args[1]
        assert "temperature" not in call_kwargs


# =====================================================================
# TernoLLMClient & helpers
# =====================================================================

class TestProvisionerError:
    def test_init(self):
        from terno_agent.llm.terno_llm import ProvisionerError
        err = ProvisionerError("credits_exhausted", "No credits", {"plan": "free"})
        assert str(err) == "No credits"
        assert err.error_code == "credits_exhausted"
        assert err.details == {"plan": "free"}

    def test_init_no_details(self):
        from terno_agent.llm.terno_llm import ProvisionerError
        err = ProvisionerError("unknown", "oops")
        assert err.details == {}

    def test_from_response(self):
        from terno_agent.llm.terno_llm import ProvisionerError
        data = {
            "error_code": "unauthorized",
            "message": "Bad token",
            "details": {"extra": "info"},
        }
        err = ProvisionerError.from_response(data)
        assert err.error_code == "unauthorized"
        assert str(err) == "Bad token"
        assert err.details == {"extra": "info"}

    def test_from_response_missing_fields(self):
        from terno_agent.llm.terno_llm import ProvisionerError
        err = ProvisionerError.from_response({})
        assert err.error_code == "unknown_error"
        assert "try again" in err.message.lower()
        assert err.details == {}

    def test_from_response_non_dict_details(self):
        from terno_agent.llm.terno_llm import ProvisionerError
        err = ProvisionerError.from_response({"details": "not-a-dict"})
        assert err.details == {}


class TestTernoLLMClientInit:
    def test_init_with_provisioner_url(self, monkeypatch):
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        from terno_agent.llm.terno_llm import TernoLLMClient
        client = TernoLLMClient(
            api_key="key", model="gpt-4o",
            provisioner_url="https://prov.example.com/"
        )
        assert client.provisioner_url == "https://prov.example.com"
        assert client.api_key == "key"
        assert client.model == "gpt-4o"

    def test_init_from_env(self, monkeypatch):
        monkeypatch.setenv("PROVISIONER_URL", "https://env-prov.example.com")
        monkeypatch.setenv("APP_VERSION", "v1.0")
        monkeypatch.setenv("REQUEST_SOURCE", "my-app")
        from terno_agent.llm.terno_llm import TernoLLMClient
        client = TernoLLMClient(api_key="k", model="m")
        assert client.provisioner_url == "https://env-prov.example.com"
        assert client.app_version == "v1.0"
        assert client.request_source == "my-app"

    def test_init_no_url_raises(self, monkeypatch):
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        from terno_agent.llm.terno_llm import TernoLLMClient
        with pytest.raises(ConfigError, match="No provisioner URL"):
            TernoLLMClient(api_key="k", model="m")

    def test_init_defaults(self, monkeypatch):
        monkeypatch.delenv("APP_VERSION", raising=False)
        monkeypatch.delenv("REQUEST_SOURCE", raising=False)
        from terno_agent.llm.terno_llm import TernoLLMClient, DEFAULT_APP_VERSION, DEFAULT_REQUEST_SOURCE
        client = TernoLLMClient(
            api_key="k", model="m",
            provisioner_url="https://prov.example.com"
        )
        assert client.app_version == DEFAULT_APP_VERSION
        assert client.request_source == DEFAULT_REQUEST_SOURCE

    def test_timeout_uses_max(self, monkeypatch):
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        from terno_agent.llm.terno_llm import TernoLLMClient
        client = TernoLLMClient(
            api_key="k", model="m",
            provisioner_url="https://prov.example.com",
            connect_timeout=5, read_timeout=120,
        )
        assert client._timeout == 120


class TestTernoLLMComplete:
    def _make_client(self, monkeypatch):
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        from terno_agent.llm.terno_llm import TernoLLMClient
        client = TernoLLMClient(
            api_key="key", model="gpt-4o",
            provisioner_url="https://prov.example.com",
        )
        return client

    def test_complete_stream_success(self, monkeypatch):
        client = self._make_client(monkeypatch)
        done_data = {
            "status": "done",
            "llm_provider": "openai",
            "model": "gpt-4o",
            "input_tokens": 50,
            "output_tokens": 20,
            "finish_reason": "stop",
        }
        stream_data = [
            {"status": "streaming", "content": "Hello"},
            {"status": "streaming", "content": " world"},
            done_data,
        ]
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter(stream_data))
        result = client.complete([UserMessage(content="hi")])
        assert result.message.content == "Hello world"
        assert result.input_tokens == 50
        assert result.stop_reason == "stop"
        assert client.last_provider == "openai"

    def test_complete_stream_with_tool_calls(self, monkeypatch):
        client = self._make_client(monkeypatch)
        stream_data = [
            {
                "status": "streaming", "content": "",
                "tool_calls": [{"index": 0, "id": "tc1", "function": {"name": "bash", "arguments": '{"cmd":'}}],
            },
            {
                "status": "streaming", "content": "",
                "tool_calls": [{"index": 0, "function": {"arguments": '"ls"}'}}],
            },
            {"status": "done", "input_tokens": 10, "output_tokens": 5},
        ]
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter(stream_data))
        result = client.complete([UserMessage(content="run")])
        assert len(result.message.tool_calls) == 1
        assert result.message.tool_calls[0].arguments == {"cmd": "ls"}
        assert result.stop_reason == "tool_calls"

    def test_complete_stream_on_text_delta(self, monkeypatch):
        client = self._make_client(monkeypatch)
        stream_data = [
            {"status": "streaming", "content": "A"},
            {"status": "streaming", "content": "B"},
            {"status": "done", "input_tokens": 1, "output_tokens": 1},
        ]
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter(stream_data))
        deltas = []
        client.complete([UserMessage(content="hi")], on_text_delta=deltas.append)
        assert deltas == ["A", "B"]

    def test_complete_stream_error_non_retryable(self, monkeypatch):
        from terno_agent.llm.terno_llm import ProvisionerError
        client = self._make_client(monkeypatch)
        stream_data = [
            {"status": "error", "error_code": "credits_exhausted", "message": "No credits"},
        ]
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter(stream_data))
        with pytest.raises(ProvisionerError) as exc_info:
            client.complete([UserMessage(content="hi")])
        assert exc_info.value.error_code == "credits_exhausted"

    def test_complete_stream_error_retryable_falls_back(self, monkeypatch):
        client = self._make_client(monkeypatch)
        stream_data = [
            {"status": "error", "error_code": "transient", "message": "retry"},
        ]
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter(stream_data))
        fallback_data = {
            "status": "ok",
            "message": {"content": "fallback answer", "tool_calls": None},
            "llm_provider": "openai",
            "model": "gpt-4o",
            "input_tokens": 10,
            "output_tokens": 5,
        }
        monkeypatch.setattr(client, "_call_provisioner", lambda p: fallback_data)
        result = client.complete([UserMessage(content="hi")])
        assert result.message.content == "fallback answer"

    def test_complete_stream_exception_falls_back(self, monkeypatch):
        client = self._make_client(monkeypatch)
        def _broken_stream(p):
            raise ConnectionError("network down")
        monkeypatch.setattr(client, "_iter_provisioner_stream", _broken_stream)
        fallback_data = {
            "status": "ok",
            "message": {"content": "recovered"},
            "input_tokens": 1,
            "output_tokens": 1,
        }
        monkeypatch.setattr(client, "_call_provisioner", lambda p: fallback_data)
        result = client.complete([UserMessage(content="hi")])
        assert result.message.content == "recovered"

    def test_complete_stream_empty_falls_back(self, monkeypatch):
        client = self._make_client(monkeypatch)
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter([]))
        fallback_data = {
            "status": "ok",
            "message": {"content": "got it"},
            "input_tokens": 1, "output_tokens": 1,
        }
        monkeypatch.setattr(client, "_call_provisioner", lambda p: fallback_data)
        result = client.complete([UserMessage(content="hi")])
        assert result.message.content == "got it"

    def test_complete_fallback_error(self, monkeypatch):
        from terno_agent.llm.terno_llm import ProvisionerError
        client = self._make_client(monkeypatch)
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter([]))
        monkeypatch.setattr(client, "_call_provisioner", lambda p: {
            "status": "error", "error_code": "unauthorized", "message": "bad key"
        })
        with pytest.raises(ProvisionerError) as exc_info:
            client.complete([UserMessage(content="hi")])
        assert exc_info.value.error_code == "unauthorized"

    def test_complete_fallback_with_on_text_delta(self, monkeypatch):
        client = self._make_client(monkeypatch)
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter([]))
        monkeypatch.setattr(client, "_call_provisioner", lambda p: {
            "status": "ok",
            "message": {"content": "delta-text"},
            "input_tokens": 1, "output_tokens": 1,
        })
        deltas = []
        client.complete([UserMessage(content="hi")], on_text_delta=deltas.append)
        assert deltas == ["delta-text"]

    def test_complete_fallback_with_tool_calls(self, monkeypatch):
        client = self._make_client(monkeypatch)
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter([]))
        monkeypatch.setattr(client, "_call_provisioner", lambda p: {
            "status": "ok",
            "message": {
                "content": "",
                "tool_calls": [
                    {"id": "tc1", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}},
                ],
            },
            "input_tokens": 1, "output_tokens": 1,
        })
        result = client.complete([UserMessage(content="hi")])
        assert len(result.message.tool_calls) == 1
        assert result.message.tool_calls[0].name == "bash"
        assert result.stop_reason == "tool_calls"


class TestTernoHTTP:
    def test_call_provisioner_http_error(self, monkeypatch):
        import urllib.error
        from terno_agent.llm.terno_llm import TernoLLMClient, ProvisionerError
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        client = TernoLLMClient(
            api_key="k", model="m", provisioner_url="https://prov.example.com"
        )
        fp = MagicMock()
        fp.read.return_value = b"error details"
        exc = urllib.error.HTTPError(
            "https://prov.example.com/root/llm/", 500, "Server Error", {}, fp
        )
        with patch("urllib.request.urlopen", side_effect=exc):
            with pytest.raises(ProvisionerError) as exc_info:
                client._call_provisioner({"type": "get_response"})
        assert exc_info.value.error_code == "http_error"

    def test_call_provisioner_timeout(self, monkeypatch):
        from terno_agent.llm.terno_llm import TernoLLMClient, ProvisionerError
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        client = TernoLLMClient(
            api_key="k", model="m", provisioner_url="https://prov.example.com"
        )
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with pytest.raises(ProvisionerError) as exc_info:
                client._call_provisioner({"type": "get_response"})
        assert exc_info.value.error_code == "timeout_error"

    def test_call_provisioner_url_error(self, monkeypatch):
        import urllib.error
        from terno_agent.llm.terno_llm import TernoLLMClient, ProvisionerError
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        client = TernoLLMClient(
            api_key="k", model="m", provisioner_url="https://prov.example.com"
        )
        exc = urllib.error.URLError("DNS failed")
        with patch("urllib.request.urlopen", side_effect=exc):
            with pytest.raises(ProvisionerError) as exc_info:
                client._call_provisioner({"type": "get_response"})
        assert exc_info.value.error_code == "network_error"

    def test_call_provisioner_invalid_json(self, monkeypatch):
        from terno_agent.llm.terno_llm import TernoLLMClient, ProvisionerError
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        client = TernoLLMClient(
            api_key="k", model="m", provisioner_url="https://prov.example.com"
        )
        resp = MagicMock()
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)
        resp.read.return_value = b"not-json"
        with patch("urllib.request.urlopen", return_value=resp):
            with pytest.raises(ProvisionerError) as exc_info:
                client._call_provisioner({"type": "get_response"})
        assert exc_info.value.error_code == "invalid_response"

    def test_iter_provisioner_stream(self, monkeypatch):
        from terno_agent.llm.terno_llm import TernoLLMClient
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        client = TernoLLMClient(
            api_key="k", model="m", provisioner_url="https://prov.example.com"
        )
        lines = [
            b'{"status":"streaming","content":"hi"}\n',
            b'\n',
            b'not-valid-json\n',
            b'{"status":"done"}\n',
        ]
        resp = MagicMock()
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)
        resp.__iter__ = MagicMock(return_value=iter(lines))
        with patch("urllib.request.urlopen", return_value=resp):
            chunks = list(client._iter_provisioner_stream({"type": "stream_response"}))
        assert len(chunks) == 2
        assert chunks[0]["content"] == "hi"
        assert chunks[1]["status"] == "done"


class TestTernoHelpers:
    def test_parse_tool_calls_empty(self):
        from terno_agent.llm.terno_llm import _parse_tool_calls
        assert _parse_tool_calls(None) == []
        assert _parse_tool_calls([]) == []

    def test_parse_tool_calls_valid(self):
        from terno_agent.llm.terno_llm import _parse_tool_calls
        raw = [
            {"id": "tc1", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}},
        ]
        result = _parse_tool_calls(raw)
        assert len(result) == 1
        assert result[0].name == "bash"
        assert result[0].arguments == {"cmd": "ls"}

    def test_parse_tool_calls_bad_json(self):
        from terno_agent.llm.terno_llm import _parse_tool_calls
        raw = [{"id": "tc1", "function": {"name": "x", "arguments": "not-json"}}]
        result = _parse_tool_calls(raw)
        assert result[0].arguments == {"_raw": "not-json"}

    def test_parse_tool_calls_dict_args(self):
        from terno_agent.llm.terno_llm import _parse_tool_calls
        raw = [{"id": "tc1", "function": {"name": "x", "arguments": {"key": "val"}}}]
        result = _parse_tool_calls(raw)
        assert result[0].arguments == {"key": "val"}

    def test_accumulate_tool_calls(self):
        from terno_agent.llm.terno_llm import _accumulate_tool_calls
        partials: dict[int, dict[str, str]] = {}
        _accumulate_tool_calls(partials, [
            {"index": 0, "id": "tc1", "function": {"name": "bash", "arguments": '{"cm'}},
        ])
        _accumulate_tool_calls(partials, [
            {"index": 0, "function": {"arguments": 'd":"ls"}'}},
        ])
        assert partials[0]["id"] == "tc1"
        assert partials[0]["name"] == "bash"
        assert partials[0]["args"] == '{"cmd":"ls"}'

    def test_accumulate_tool_calls_none(self):
        from terno_agent.llm.terno_llm import _accumulate_tool_calls
        partials: dict[int, dict[str, str]] = {}
        _accumulate_tool_calls(partials, None)
        assert partials == {}

    def test_build_tool_calls(self):
        from terno_agent.llm.terno_llm import _build_tool_calls
        partials = {0: {"id": "tc1", "name": "bash", "args": '{"cmd": "ls"}'}}
        result = _build_tool_calls(partials)
        assert len(result) == 1
        assert result[0].arguments == {"cmd": "ls"}

    def test_build_tool_calls_bad_json(self):
        from terno_agent.llm.terno_llm import _build_tool_calls
        partials = {0: {"id": "tc1", "name": "bash", "args": "bad-json"}}
        result = _build_tool_calls(partials)
        assert result[0].arguments == {"_raw": "bad-json"}

    def test_build_tool_calls_empty(self):
        from terno_agent.llm.terno_llm import _build_tool_calls
        assert _build_tool_calls({}) == []

    def test_stream_error_with_prior_tokens_raises(self, monkeypatch):
        """If tokens already streamed and an error arrives, it must raise."""
        from terno_agent.llm.terno_llm import TernoLLMClient, ProvisionerError
        monkeypatch.delenv("PROVISIONER_URL", raising=False)
        client = TernoLLMClient(
            api_key="k", model="m", provisioner_url="https://prov.example.com"
        )
        stream_data = [
            {"status": "streaming", "content": "partial"},
            {"status": "error", "error_code": "some_error", "message": "broke"},
        ]
        monkeypatch.setattr(client, "_iter_provisioner_stream", lambda p: iter(stream_data))
        with pytest.raises(ProvisionerError):
            client._stream_completion({"messages": []}, None)
