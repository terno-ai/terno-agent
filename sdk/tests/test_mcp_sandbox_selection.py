"""In-sandbox MCP uses the sandbox's stateful ``mcp_sandbox`` when it has one."""

from __future__ import annotations

from terno_agent.agents.terno import _select_mcp_session_factory
from terno_agent.config import Config
from terno_agent.mcp.config import HttpServerConfig


class _Stateful:
    def run_python(self, code, *, timeout_s=30, env=None):
        raise AssertionError("not called here")


class _PerCallProcess(_Stateful):
    def __init__(self):
        self.mcp_sandbox = _Stateful()


def _session_sandbox(factory):
    session = factory(HttpServerConfig(name="x", url="https://example.invalid/mcp"))
    return session._sandbox


def test_mcp_routes_through_mcp_sandbox_when_present():
    sandbox = _PerCallProcess()
    factory = _select_mcp_session_factory(Config(mcp_require_sandbox=True), sandbox)
    assert _session_sandbox(factory) is sandbox.mcp_sandbox


def test_mcp_uses_the_sandbox_itself_otherwise():
    sandbox = _Stateful()
    factory = _select_mcp_session_factory(Config(mcp_require_sandbox=True), sandbox)
    assert _session_sandbox(factory) is sandbox
