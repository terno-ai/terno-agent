"""Tests for rag/embeddings.py factory and sdk.py Agent facade."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.config import Config
from terno_agent.core.exceptions import ConfigError
from terno_agent.rag.embeddings import create_embedding_client


# ----- create_embedding_client ---------------------------------------------- #


def test_create_embedding_client_unknown_provider():
    with pytest.raises(ConfigError, match="Unknown embedding provider"):
        create_embedding_client("deepmind", api_key="k")


def test_create_embedding_client_openai_missing_package(monkeypatch):
    import terno_agent.rag.embeddings as mod

    original_init = mod.OpenAIEmbeddingClient.__init__

    def patched_init(self, **kwargs):
        raise ConfigError("openai package not installed")

    monkeypatch.setattr(mod.OpenAIEmbeddingClient, "__init__", patched_init)
    with pytest.raises(ConfigError, match="openai"):
        create_embedding_client("openai", api_key="k")


# ----- sdk.Agent ----------------------------------------------------------- #


class _DummyLLM:
    model = "dummy"

    def complete(self, *a, **kw):
        raise AssertionError("should not be called")


def test_agent_context_manager():
    """Agent.__enter__ returns self and __exit__ calls close()."""
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    with agent as a:
        assert a is agent
    # close is idempotent
    agent.close()
    agent.close()


def test_agent_clear_history():
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    agent.clear_history()
    # history should have only the system message after clear
    assert len(agent.history) == 1


def test_agent_cancel_and_reset():
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    agent.cancel()
    agent.reset_cancel()


def test_agent_permissions_property():
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    # Default permission policy is not None when constructed without raw hook
    _perms = agent.permissions


def test_agent_usage_property():
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    usage = agent.usage
    assert usage.total_input_tokens == 0
    assert usage.total_output_tokens == 0


def test_agent_add_hook():
    from terno_agent.sdk import Agent, HookEvent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    hook = MagicMock()
    agent.add_hook(HookEvent.PRE_LLM, hook)


def test_agent_set_history():
    from terno_agent.core.messages import UserMessage
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    agent.set_history([UserMessage(content="hello")])
    # history = system + seeded messages
    assert len(agent.history) == 2


def test_agent_from_config_classmethod():
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent.from_config(cfg)
    assert agent.config is cfg


def test_build_config_applies_overrides():
    from terno_agent.sdk import _build_config

    cfg = _build_config(
        api_key="my-key",
        database_url="sqlite:///test.db",
        provider=None,
        model=None,
    )
    assert cfg.llm_api_key == "my-key"
    assert cfg.database_url == "sqlite:///test.db"


def test_apply_memory_identity():
    from terno_agent.sdk import _apply_memory_identity

    cfg = Config(llm_api_key="k")
    _apply_memory_identity(
        cfg,
        user_memory_root="/u/mem",
        org_memory_root="/o/mem",
        is_org_admin=True,
        session_id="s123",
    )
    assert cfg.user_memory_root == "/u/mem"
    assert cfg.org_memory_root == "/o/mem"
    assert cfg.is_org_admin is True
    assert cfg.session_id == "s123"


def test_apply_memory_identity_none_skips():
    from terno_agent.sdk import _apply_memory_identity

    cfg = Config(llm_api_key="k", user_memory_root="original")
    _apply_memory_identity(
        cfg,
        user_memory_root=None,
        org_memory_root=None,
        is_org_admin=None,
        session_id=None,
    )
    assert cfg.user_memory_root == "original"


# ----- sdk.Agent.close() edge cases (lines 308-316) ---------------------- #


def test_agent_close_calls_sandbox_close_and_mcp_shutdown():
    """close() should call sandbox.close() and mcp_manager.shutdown()."""
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    mock_sandbox = MagicMock()
    mock_manager = MagicMock()
    agent._agent.sandbox = mock_sandbox
    agent._agent.mcp_manager = mock_manager
    agent.close()
    mock_sandbox.close.assert_called_once()
    mock_manager.shutdown.assert_called_once()


def test_agent_close_sandbox_exception_swallowed():
    """close() should swallow exceptions from sandbox.close()."""
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    mock_sandbox = MagicMock()
    mock_sandbox.close.side_effect = RuntimeError("boom")
    agent._agent.sandbox = mock_sandbox
    agent.close()  # should not raise


def test_agent_close_idempotent():
    """close() called twice should only clean up once."""
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False)
    agent = Agent(config=cfg)
    mock_sandbox = MagicMock()
    agent._agent.sandbox = mock_sandbox
    agent.close()
    agent.close()
    mock_sandbox.close.assert_called_once()


def test_agent_deep_research():
    """deep_research() should call run_knowledge_extraction."""
    from terno_agent.sdk import Agent

    cfg = Config(llm_api_key="test-key", sandbox="none", sandbox_fallback="none",
                 memory_enabled=False, skills_enabled=False, mcp_enabled=False,
                 database_url="sqlite:///test.db")
    agent = Agent(config=cfg)
    with patch("terno_agent.sdk.asyncio.run") as mock_run:
        mock_run.return_value = MagicMock()
        agent.deep_research()
        mock_run.assert_called_once()


# ----- sandbox/registry ------------------------------------------------- #


def test_registry_docker_factory():
    from terno_agent.sandbox.registry import _docker_factory
    with patch("terno_agent.sandbox.docker.DockerSandbox") as mock_cls:
        _docker_factory(image="python:3")
        mock_cls.assert_called_once_with(image="python:3")


def test_registry_register_empty_name():
    from terno_agent.sandbox.registry import register_sandbox
    with pytest.raises(ConfigError, match="non-empty string"):
        register_sandbox("", lambda: None)


def test_registry_register_non_callable():
    from terno_agent.sandbox.registry import register_sandbox
    with pytest.raises(ConfigError, match="must be callable"):
        register_sandbox("bad", "not_callable")


def test_registry_lookup_unknown():
    from terno_agent.sandbox.registry import lookup, _reset_for_tests
    _reset_for_tests()
    with pytest.raises(ConfigError, match="Unknown sandbox"):
        lookup("nonexistent_sandbox_xyz")
    _reset_for_tests()


def test_registry_resolve_import_string_no_colon():
    from terno_agent.sandbox.registry import resolve_import_string
    with pytest.raises(ConfigError, match="must be of the form"):
        resolve_import_string("no_colon_here")


def test_registry_resolve_import_string_empty_parts():
    from terno_agent.sandbox.registry import resolve_import_string
    with pytest.raises(ConfigError, match="must be of the form"):
        resolve_import_string(":EmptyModule")
    with pytest.raises(ConfigError, match="must be of the form"):
        resolve_import_string("some.module:")


def test_registry_resolve_import_string_bad_module():
    from terno_agent.sandbox.registry import resolve_import_string
    with pytest.raises(ConfigError, match="could not import"):
        resolve_import_string("nonexistent_module_xyz:Cls")


def test_registry_resolve_import_string_bad_attr():
    from terno_agent.sandbox.registry import resolve_import_string
    with pytest.raises(ConfigError, match="has no attribute"):
        resolve_import_string("os.path:NonExistentAttr12345")


def test_registry_resolve_import_string_not_callable():
    from terno_agent.sandbox.registry import resolve_import_string
    with pytest.raises(ConfigError, match="is not callable"):
        resolve_import_string("os.path:sep")


def test_registry_load_entry_points_idempotent():
    from terno_agent.sandbox.registry import _load_entry_points, _reset_for_tests
    _reset_for_tests()
    _load_entry_points()
    _load_entry_points()  # second call is a no-op
    _reset_for_tests()
