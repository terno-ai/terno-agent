"""Sandbox-initialization fallback behavior."""

from __future__ import annotations

import logging

import pytest

from terno_agent.agents import terno as terno_mod
from terno_agent.agents.terno import _init_sandbox
from terno_agent.config import Config
from terno_agent.core.exceptions import SandboxError
from terno_agent.sandbox.base import ExecutionResult


class _StubSandbox:
    def __init__(self, label: str) -> None:
        self.label = label

    def run_python(self, code: str, *, timeout_s: int = 30, env=None) -> ExecutionResult:
        return ExecutionResult(stdout=self.label, stderr="", exit_code=0)


def _scripted_factory(behaviors: dict[str, object]):
    """Return a `create_sandbox` replacement that consults `behaviors[kind]`.

    ``behaviors[kind]`` is either a Sandbox instance to return or an
    Exception instance to raise.
    """

    def fake_create_sandbox(kind: str, **_options):
        if kind not in behaviors:
            raise SandboxError(f"no scripted behavior for {kind!r}")
        outcome = behaviors[kind]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return fake_create_sandbox


def _cfg(**overrides) -> Config:
    base = {
        "llm_provider": "anthropic",
        "llm_api_key": "x",
        "sandbox": "docker",
        "sandbox_fallback": "local",
    }
    base.update(overrides)
    return Config(**base)


LOGGER_NAME = "terno_agent.agents.terno"


def test_primary_succeeds_no_fallback_attempted(monkeypatch, caplog):
    sb = _StubSandbox("docker-ok")
    monkeypatch.setattr(
        terno_mod, "create_sandbox", _scripted_factory({"docker": sb})
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        result = _init_sandbox(_cfg())
    assert result is sb
    assert caplog.text == ""


def test_falls_back_to_local_when_docker_unavailable(monkeypatch, caplog):
    local_sb = _StubSandbox("local-ok")
    monkeypatch.setattr(
        terno_mod,
        "create_sandbox",
        _scripted_factory(
            {
                "docker": SandboxError("daemon unreachable"),
                "local": local_sb,
            }
        ),
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        result = _init_sandbox(_cfg())
    assert result is local_sb
    assert "falling back to 'local'" in caplog.text
    assert any(r.levelno == logging.INFO for r in caplog.records)


def test_fallback_disabled_emits_warning_and_returns_none(monkeypatch, caplog):
    monkeypatch.setattr(
        terno_mod,
        "create_sandbox",
        _scripted_factory({"docker": SandboxError("daemon unreachable")}),
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        result = _init_sandbox(_cfg(sandbox_fallback=""))
    assert result is None
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "run_python will use a local subprocess fallback" in caplog.text


def test_fallback_none_acts_as_disabled(monkeypatch, caplog):
    monkeypatch.setattr(
        terno_mod,
        "create_sandbox",
        _scripted_factory({"docker": SandboxError("nope")}),
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        result = _init_sandbox(_cfg(sandbox_fallback="none"))
    assert result is None
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "fallback 'none'" not in caplog.text


def test_fallback_equal_to_primary_is_a_noop(monkeypatch, caplog):
    monkeypatch.setattr(
        terno_mod,
        "create_sandbox",
        _scripted_factory({"docker": SandboxError("nope")}),
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        result = _init_sandbox(_cfg(sandbox_fallback="docker"))
    assert result is None
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "fallback 'docker'" not in caplog.text


def test_both_fail_warning_lists_both(monkeypatch, caplog):
    monkeypatch.setattr(
        terno_mod,
        "create_sandbox",
        _scripted_factory(
            {
                "docker": SandboxError("daemon"),
                "local": SandboxError("subprocess broken"),
            }
        ),
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        result = _init_sandbox(_cfg())
    assert result is None
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "docker" in caplog.text
    assert "fallback 'local'" in caplog.text


def test_sandbox_none_short_circuits(monkeypatch, caplog):
    called: list[str] = []

    def should_not_be_called(kind: str, **_options):
        called.append(kind)
        raise AssertionError("create_sandbox must not be called when sandbox='none'")

    monkeypatch.setattr(terno_mod, "create_sandbox", should_not_be_called)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        assert _init_sandbox(_cfg(sandbox="none")) is None
    assert called == []
    assert caplog.text == ""


def test_env_default_includes_local_fallback(monkeypatch):
    monkeypatch.delenv("TERNO_SANDBOX_FALLBACK", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    cfg = Config.from_env()
    assert cfg.sandbox_fallback == "local"


def test_env_can_disable_fallback(monkeypatch):
    monkeypatch.setenv("TERNO_SANDBOX_FALLBACK", "none")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    cfg = Config.from_env()
    assert cfg.sandbox_fallback == "none"
