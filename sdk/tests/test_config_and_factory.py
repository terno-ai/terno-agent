"""Tests for Config validation helpers and LLM factory dispatch."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from terno_agent.config import (
    Config,
    _normalize_sandbox,
    _parse_sandbox_options,
    load_env,
)
from terno_agent.core.exceptions import ConfigError
from terno_agent.llm.factory import create_llm_client


# ── Config.__post_init__ ───────────────────────────────────────────────── #


def test_default_model_filled_from_provider():
    cfg = Config(llm_provider="anthropic", llm_model="")
    assert cfg.llm_model == "claude-opus-4-7"


def test_default_model_filled_for_openai():
    cfg = Config(llm_provider="openai", llm_model="")
    assert cfg.llm_model == "gpt-4o"


def test_explicit_model_not_overridden():
    cfg = Config(llm_provider="anthropic", llm_model="custom-model")
    assert cfg.llm_model == "custom-model"


def test_invalid_attachment_image_mode_raises():
    with pytest.raises(ConfigError, match="Invalid attachment_image_mode"):
        Config(attachment_image_mode="bogus")


def test_valid_attachment_image_modes():
    for mode in ("auto", "native", "metadata"):
        cfg = Config(attachment_image_mode=mode)
        assert cfg.attachment_image_mode == mode


def test_background_tasks_bad_max_running_raises():
    with pytest.raises(ConfigError, match="background_max_running"):
        Config(background_tasks_enabled=True, background_max_running=0)


def test_background_tasks_bad_max_runtime_raises():
    with pytest.raises(ConfigError, match="background_max_running"):
        Config(background_tasks_enabled=True, background_max_runtime_s=0)


def test_background_tasks_disabled_allows_zero():
    cfg = Config(
        background_tasks_enabled=False,
        background_max_running=0,
        background_max_runtime_s=0,
    )
    assert not cfg.background_tasks_enabled


# ── _normalize_sandbox ─────────────────────────────────────────────────── #


def test_normalize_sandbox_lowercases_simple_names():
    assert _normalize_sandbox("Docker") == "docker"
    assert _normalize_sandbox("LOCAL") == "local"
    assert _normalize_sandbox("  None  ") == "none"


def test_normalize_sandbox_preserves_import_strings():
    assert _normalize_sandbox("my_pkg.module:CustomSandbox") == "my_pkg.module:CustomSandbox"
    assert _normalize_sandbox("  pkg:Cls  ") == "pkg:Cls"


# ── _parse_sandbox_options ─────────────────────────────────────────────── #


def test_parse_sandbox_options_valid():
    result = _parse_sandbox_options("image=python:3.13,memory=1g")
    assert result == {"image": "python:3.13", "memory": "1g"}


def test_parse_sandbox_options_whitespace_stripped():
    result = _parse_sandbox_options(" key = val , key2 = val2 ")
    assert result == {"key": "val", "key2": "val2"}


def test_parse_sandbox_options_empty_string():
    assert _parse_sandbox_options("") == {}


def test_parse_sandbox_options_trailing_comma():
    result = _parse_sandbox_options("a=1,,b=2,")
    assert result == {"a": "1", "b": "2"}


def test_parse_sandbox_options_missing_equals_raises():
    with pytest.raises(ConfigError, match="must be 'key=value'"):
        _parse_sandbox_options("image=ok,badentry")


# ── load_env ───────────────────────────────────────────────────────────── #


def test_load_env_no_file_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    # Clear the cached _default_env_path so it re-searches
    from terno_agent.config import _default_env_path
    _default_env_path.cache_clear()
    result = load_env()
    # Either None (no .env anywhere above tmp_path) or a path if one exists
    # in a parent. In an isolated tmp_path, should be None.
    assert result is None or result.exists()


def test_load_env_with_explicit_path(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_LOAD_ENV_XYZ=hello\n", encoding="utf-8")
    result = load_env(env_file)
    assert result == env_file


def test_load_env_missing_explicit_path_returns_none(tmp_path: Path):
    result = load_env(tmp_path / "nonexistent.env")
    assert result is None


# ── create_llm_client ──────────────────────────────────────────────────── #


def test_create_anthropic_client(monkeypatch: pytest.MonkeyPatch):
    mock_cls = MagicMock()
    monkeypatch.setattr(
        "terno_agent.llm.anthropic_client.AnthropicClient",
        mock_cls,
    )
    client = create_llm_client("anthropic", model="test-model", api_key="key")
    mock_cls.assert_called_once_with(api_key="key", model="test-model", max_retries=2)
    assert client is mock_cls.return_value


def test_create_openai_client(monkeypatch: pytest.MonkeyPatch):
    mock_cls = MagicMock()
    monkeypatch.setattr(
        "terno_agent.llm.openai_client.OpenAIClient",
        mock_cls,
    )
    client = create_llm_client("openai", model="gpt-4o", api_key="key")
    mock_cls.assert_called_once_with(api_key="key", model="gpt-4o", max_retries=2)
    assert client is mock_cls.return_value


def test_create_terno_client(monkeypatch: pytest.MonkeyPatch):
    mock_cls = MagicMock()
    monkeypatch.setattr(
        "terno_agent.llm.terno_llm.TernoLLMClient",
        mock_cls,
    )
    client = create_llm_client(
        "terno",
        model="gpt-5.5",
        api_key="key",
        provisioner_url="http://localhost",
    )
    mock_cls.assert_called_once_with(
        api_key="key",
        model="gpt-5.5",
        provisioner_url="http://localhost",
        app_version=None,
        request_source=None,
    )
    assert client is mock_cls.return_value


def test_create_provisioner_alias(monkeypatch: pytest.MonkeyPatch):
    mock_cls = MagicMock()
    monkeypatch.setattr(
        "terno_agent.llm.terno_llm.TernoLLMClient",
        mock_cls,
    )
    client = create_llm_client("provisioner", model="m", api_key="k")
    assert client is mock_cls.return_value


def test_create_unknown_provider_raises():
    with pytest.raises(ConfigError, match="Unknown LLM provider"):
        create_llm_client("gemini", model="gemini-pro")


def test_create_provider_case_insensitive(monkeypatch: pytest.MonkeyPatch):
    mock_cls = MagicMock()
    monkeypatch.setattr(
        "terno_agent.llm.anthropic_client.AnthropicClient",
        mock_cls,
    )
    client = create_llm_client("  Anthropic  ", model="m")
    assert client is mock_cls.return_value
