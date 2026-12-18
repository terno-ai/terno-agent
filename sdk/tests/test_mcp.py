"""Tests for MCP modules: session, manager, config edge cases, tool."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from terno_agent.core.exceptions import AgentCancelled, ConfigError, ToolError
from terno_agent.mcp.bridge import CancelledFuture
from terno_agent.mcp.config import (
    DockerMount,
    DockerOptions,
    HttpServerConfig,
    RunnerBlock,
    StdioServerConfig,
    load_mcp_config,
    load_mcp_config_from_dict,
)
from terno_agent.mcp.tool import McpTool, format_content, format_tool_name


# ====================================================================== #
# tool.py — format_tool_name
# ====================================================================== #


class TestFormatToolName:
    def test_simple(self):
        assert format_tool_name("my-server", "my_tool") == "mcp__my-server__my_tool"

    def test_sanitizes_special_chars(self):
        name = format_tool_name("se rver!@#", "to$ol%^")
        assert name.startswith("mcp__se_rver")
        assert "to_ol" in name

    def test_all_special_chars(self):
        name = format_tool_name("!!!!", "####")
        assert name.startswith("mcp__")
        assert "__" in name

    def test_long_name_truncated(self):
        name = format_tool_name("srv", "a" * 100)
        assert len(name) <= 64
        assert name.startswith("mcp__srv__")

    def test_very_long_server_name_truncated(self):
        name = format_tool_name("s" * 100, "t" * 100)
        assert len(name) <= 64

    def test_short_name_not_truncated(self):
        name = format_tool_name("s", "t")
        assert name == "mcp__s__t"


# ====================================================================== #
# tool.py — format_content
# ====================================================================== #


class TestFormatContent:
    def test_empty_blocks(self):
        assert format_content([]) == ""
        assert format_content(None) == ""

    def test_text_block_dict(self):
        blocks = [{"type": "text", "text": "hello world"}]
        assert format_content(blocks) == "hello world"

    def test_text_block_object(self):
        @dataclass
        class TextBlock:
            type: str = "text"
            text: str = "from object"

        assert format_content([TextBlock()]) == "from object"

    def test_image_block(self):
        blocks = [{"type": "image", "mimeType": "image/png", "data": "base64..."}]
        assert format_content(blocks) == "[image: image/png]"

    def test_resource_block(self):
        blocks = [{"type": "resource", "resource": {"uri": "file:///tmp/x.txt"}}]
        assert format_content(blocks) == "[resource: file:///tmp/x.txt]"

    def test_resource_block_no_resource(self):
        blocks = [{"type": "resource"}]
        result = format_content(blocks)
        assert "resource" in result.lower() or "{" in result

    def test_resource_block_no_uri(self):
        blocks = [{"type": "resource", "resource": {"foo": "bar"}}]
        result = format_content(blocks)
        assert "{" in result or "resource" in result.lower()

    def test_unknown_block_stringified(self):
        blocks = [{"type": "unknown_thing", "data": "whatever"}]
        result = format_content(blocks)
        assert "unknown_thing" in result

    def test_multiple_blocks(self):
        blocks = [
            {"type": "text", "text": "line1"},
            {"type": "text", "text": "line2"},
        ]
        assert format_content(blocks) == "line1\nline2"

    def test_text_block_non_string_text(self):
        blocks = [{"type": "text", "text": 42}]
        result = format_content(blocks)
        assert "{" in result


# ====================================================================== #
# tool.py — McpTool
# ====================================================================== #


class TestMcpTool:
    def _make_tool(self, **overrides: Any) -> McpTool:
        defaults = dict(
            server="test-server",
            tool_name="test_tool",
            description="A test tool",
            input_schema={"type": "object", "properties": {"x": {"type": "string"}}},
            session=MagicMock(),
            bridge=MagicMock(),
            timeout_s=30.0,
        )
        defaults.update(overrides)
        return McpTool(**defaults)

    def test_schema_property(self):
        tool = self._make_tool()
        schema = tool.schema
        assert schema.name == "mcp__test-server__test_tool"
        assert "[mcp:test-server]" in schema.description
        assert schema.parameters == tool.input_schema

    def test_schema_empty_input_schema(self):
        tool = self._make_tool(input_schema={})
        schema = tool.schema
        assert schema.parameters == {"type": "object", "properties": {}}

    def test_run_success(self):
        tool = self._make_tool()
        result_mock = MagicMock()
        result_mock.content = [{"type": "text", "text": "result text"}]
        result_mock.isError = False
        tool.bridge.submit.return_value = result_mock
        result = tool.run(x="hello")
        assert result == "result text"
        tool.session.call_tool.assert_called_once_with("test_tool", {"x": "hello"})

    def test_run_cancelled(self):
        tool = self._make_tool()
        tool.bridge.submit.side_effect = CancelledFuture("cancelled")
        with pytest.raises(AgentCancelled, match="cancelled"):
            tool.run()

    def test_run_timeout(self):
        tool = self._make_tool()
        tool.bridge.submit.side_effect = TimeoutError("timed out")
        with pytest.raises(ToolError, match="timed out"):
            tool.run()

    def test_run_tool_error_passthrough(self):
        tool = self._make_tool()
        tool.bridge.submit.side_effect = ToolError("tool broke")
        with pytest.raises(ToolError, match="tool broke"):
            tool.run()

    def test_run_generic_exception(self):
        tool = self._make_tool()
        tool.bridge.submit.side_effect = RuntimeError("unexpected")
        with pytest.raises(ToolError, match="failed.*unexpected"):
            tool.run()

    def test_run_is_error_flag(self):
        tool = self._make_tool()
        result_mock = MagicMock()
        result_mock.content = [{"type": "text", "text": "error msg"}]
        result_mock.isError = True
        tool.bridge.submit.return_value = result_mock
        with pytest.raises(ToolError, match="error msg"):
            tool.run()

    def test_run_is_error_no_content(self):
        tool = self._make_tool()
        result_mock = MagicMock()
        result_mock.content = []
        result_mock.isError = True
        tool.bridge.submit.return_value = result_mock
        with pytest.raises(ToolError, match="returned isError"):
            tool.run()


# ====================================================================== #
# session.py — McpSession
# ====================================================================== #


class TestMcpSession:
    def test_init(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        assert session.config is cfg
        assert session._session is None
        assert session._stack is None

    @pytest.mark.asyncio
    async def test_list_tools_not_connected(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        with pytest.raises(ToolError, match="not connected"):
            await session.list_tools()

    @pytest.mark.asyncio
    async def test_call_tool_not_connected(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        with pytest.raises(ToolError, match="not connected"):
            await session.call_tool("some_tool", {})

    @pytest.mark.asyncio
    async def test_aclose_no_stack(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        await session.aclose()
        assert session._session is None

    @pytest.mark.asyncio
    async def test_aclose_with_stack(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        mock_stack = AsyncMock()
        session._stack = mock_stack
        session._session = MagicMock()
        await session.aclose()
        assert session._stack is None
        assert session._session is None
        mock_stack.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aclose_stack_error_suppressed(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        mock_stack = AsyncMock()
        mock_stack.aclose.side_effect = RuntimeError("teardown boom")
        session._stack = mock_stack
        session._session = MagicMock()
        await session.aclose()
        assert session._stack is None

    @pytest.mark.asyncio
    async def test_connect_no_mcp_package(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        with patch.dict("sys.modules", {"mcp": None}):
            with pytest.raises(ConfigError, match="mcp package not installed"):
                await session.connect()

    @pytest.mark.asyncio
    async def test_connect_transport_failure_cleans_stack(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)

        mock_mcp = MagicMock()
        mock_mcp.ClientSession = MagicMock()

        with patch.dict("sys.modules", {"mcp": mock_mcp}):
            with patch.object(session, "_open_transport",
                              side_effect=RuntimeError("transport failed")):
                with pytest.raises(RuntimeError, match="transport failed"):
                    await session.connect()
        assert session._stack is None
        assert session._session is None

    @pytest.mark.asyncio
    async def test_list_tools_success(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        mock_session = AsyncMock()
        tool1 = MagicMock(name="tool1")
        tool2 = MagicMock(name="tool2")
        mock_result = MagicMock()
        mock_result.tools = [tool1, tool2]
        mock_session.list_tools.return_value = mock_result
        session._session = mock_session
        tools = await session.list_tools()
        assert len(tools) == 2
        assert session._tools == tools

    @pytest.mark.asyncio
    async def test_call_tool_success(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo")
        session = McpSession(cfg)
        mock_session = AsyncMock()
        mock_session.call_tool.return_value = {"result": "ok"}
        session._session = mock_session
        result = await session.call_tool("my_tool", {"key": "val"})
        assert result == {"result": "ok"}
        mock_session.call_tool.assert_awaited_once_with("my_tool", {"key": "val"})

    @pytest.mark.asyncio
    async def test_open_transport_stdio(self):
        from terno_agent.mcp.session import McpSession

        cfg = StdioServerConfig(name="test", command="echo", args=("hello",))
        session = McpSession(cfg)
        with patch.object(session, "_open_stdio", new_callable=AsyncMock,
                          return_value=("r", "w")) as mock_stdio:
            from contextlib import AsyncExitStack
            stack = AsyncExitStack()
            result = await session._open_transport(stack)
            assert result == ("r", "w")
            mock_stdio.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_open_transport_http(self):
        from terno_agent.mcp.session import McpSession

        cfg = HttpServerConfig(name="test", url="http://localhost/sse")
        session = McpSession(cfg)
        with patch.object(session, "_open_http", new_callable=AsyncMock,
                          return_value=("r", "w")) as mock_http:
            from contextlib import AsyncExitStack
            stack = AsyncExitStack()
            result = await session._open_transport(stack)
            assert result == ("r", "w")
            mock_http.assert_awaited_once()


# ====================================================================== #
# manager.py — McpManager
# ====================================================================== #


class _FakeSession:
    """A minimal fake satisfying the session protocol for manager tests."""

    def __init__(self, config: Any, tools: list[Any] | None = None,
                 fail_connect: bool = False):
        self.config = config
        self._tools = tools or []
        self._fail_connect = fail_connect
        self.closed = False

    async def connect(self) -> None:
        if self._fail_connect:
            raise RuntimeError("connect failed")

    async def list_tools(self) -> list[Any]:
        return self._tools

    async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        return {"result": "ok"}

    async def aclose(self) -> None:
        self.closed = True


class TestMcpManager:
    def test_init_defaults(self):
        from terno_agent.mcp.manager import McpManager

        mgr = McpManager()
        assert mgr._started is False
        assert mgr._shut_down is False
        assert mgr.tools() == []

    def test_start_empty_configs(self):
        from terno_agent.mcp.manager import McpManager

        mgr = McpManager()
        mgr.start([])
        assert mgr._started is True
        assert mgr.tools() == []

    def test_start_twice_raises(self):
        from terno_agent.mcp.manager import McpManager

        mgr = McpManager()
        mgr.start([])
        with pytest.raises(RuntimeError, match="already started"):
            mgr.start([])

    def test_start_from_configs_with_sessions(self):
        from terno_agent.mcp.manager import McpManager

        cfg = StdioServerConfig(name="test-srv", command="echo")
        fake_tool = {"name": "greet", "description": "says hi",
                     "inputSchema": {"type": "object", "properties": {}}}

        def factory(c: Any) -> _FakeSession:
            return _FakeSession(c, tools=[fake_tool])

        mgr = McpManager.start_from_configs([cfg], session_factory=factory)
        try:
            tools = mgr.tools()
            assert len(tools) == 1
            assert tools[0].tool_name == "greet"
            assert tools[0].server == "test-srv"
        finally:
            mgr.shutdown()

    def test_shutdown_idempotent(self):
        from terno_agent.mcp.manager import McpManager

        mgr = McpManager()
        mgr.start([])
        mgr.shutdown()
        mgr.shutdown()

    def test_shutdown_closes_sessions(self):
        from terno_agent.mcp.manager import McpManager

        cfg = StdioServerConfig(name="test-srv", command="echo")

        def factory(c: Any) -> _FakeSession:
            return _FakeSession(c, tools=[{"name": "t", "description": "", "inputSchema": {}}])

        mgr = McpManager.start_from_configs([cfg], session_factory=factory)
        mgr.shutdown()
        assert mgr.tools() == []

    def test_start_from_dict(self):
        from terno_agent.mcp.manager import McpManager

        raw = {"mcpServers": {"my-srv": {"command": "echo", "args": ["hi"]}}}

        def factory(c: Any) -> _FakeSession:
            return _FakeSession(c, tools=[{"name": "t1", "description": "d", "inputSchema": {}}])

        mgr = McpManager.start_from_dict(raw, session_factory=factory)
        try:
            assert len(mgr.tools()) == 1
        finally:
            mgr.shutdown()

    def test_start_from_dict_invalid(self):
        from terno_agent.mcp.manager import McpManager

        mgr = McpManager.start_from_dict("not a dict")
        assert mgr.tools() == []

    def test_start_from_path_missing_file(self, tmp_path: Path):
        from terno_agent.mcp.manager import McpManager

        mgr = McpManager.start_from_path(tmp_path / "nonexistent.json")
        assert mgr.tools() == []

    def test_on_tools_discovered_callback(self):
        from terno_agent.mcp.manager import McpManager

        cfg = StdioServerConfig(name="test-srv", command="echo")
        discovered: dict[str, list[Any]] = {}

        def on_disc(server: str, tools: list[dict[str, Any]]) -> None:
            discovered[server] = tools

        def factory(c: Any) -> _FakeSession:
            return _FakeSession(c, tools=[{"name": "t1", "description": "desc",
                                           "inputSchema": {"type": "object"}}])

        mgr = McpManager.start_from_configs(
            [cfg], session_factory=factory, on_tools_discovered=on_disc
        )
        try:
            assert "test-srv" in discovered
            assert discovered["test-srv"][0]["name"] == "t1"
        finally:
            mgr.shutdown()

    def test_connect_failure_skips_server(self):
        from terno_agent.mcp.manager import McpManager

        cfg = StdioServerConfig(name="bad-srv", command="echo")

        def factory(c: Any) -> _FakeSession:
            return _FakeSession(c, fail_connect=True)

        mgr = McpManager.start_from_configs([cfg], session_factory=factory)
        try:
            assert mgr.tools() == []
        finally:
            mgr.shutdown()

    def test_factory_exception_skips_server(self):
        from terno_agent.mcp.manager import McpManager

        cfg = StdioServerConfig(name="bad-srv", command="echo")

        def factory(c: Any) -> _FakeSession:
            raise RuntimeError("factory boom")

        mgr = McpManager.start_from_configs([cfg], session_factory=factory)
        try:
            assert mgr.tools() == []
        finally:
            mgr.shutdown()

    def test_attr_helper(self):
        from terno_agent.mcp.manager import _attr

        assert _attr({"name": "foo"}, "name") == "foo"
        assert _attr({"name": "foo"}, "missing") is None

        class Obj:
            name = "bar"

        assert _attr(Obj(), "name") == "bar"
        assert _attr(Obj(), "missing") is None


# ====================================================================== #
# manager.py — _connect_and_list_all
# ====================================================================== #


class TestConnectAndListAll:
    @pytest.mark.asyncio
    async def test_all_succeed(self):
        from terno_agent.mcp.manager import _connect_and_list_all

        cfg1 = StdioServerConfig(name="s1", command="echo")
        cfg2 = StdioServerConfig(name="s2", command="echo")
        s1 = _FakeSession(cfg1, tools=[{"name": "t1"}])
        s2 = _FakeSession(cfg2, tools=[{"name": "t2"}])
        results = await _connect_and_list_all([(cfg1, s1), (cfg2, s2)])
        assert len(results) == 2
        for _, err, tools in results:
            assert err is None
            assert len(tools) == 1

    @pytest.mark.asyncio
    async def test_connect_failure(self):
        from terno_agent.mcp.manager import _connect_and_list_all

        cfg = StdioServerConfig(name="bad", command="echo")
        s = _FakeSession(cfg, fail_connect=True)
        results = await _connect_and_list_all([(cfg, s)])
        stage, err, tools = results[0]
        assert stage == "connect"
        assert err is not None
        assert tools == []

    @pytest.mark.asyncio
    async def test_connect_timeout(self):
        from terno_agent.mcp.manager import _connect_and_list_all

        cfg = StdioServerConfig(name="slow", command="echo")

        class SlowSession(_FakeSession):
            async def connect(self) -> None:
                await asyncio.sleep(100)

        s = SlowSession(cfg)
        with patch("terno_agent.mcp.manager.CONNECT_TIMEOUT_S", 0.01):
            results = await _connect_and_list_all([(cfg, s)])
        stage, err, _ = results[0]
        assert "timed out" in str(err)


# ====================================================================== #
# config.py — additional edge cases
# ====================================================================== #


class TestConfigEdgeCases:
    def test_load_from_dict_empty(self):
        assert load_mcp_config_from_dict({"mcpServers": {}}) == []

    def test_load_from_dict_no_servers_key(self):
        assert load_mcp_config_from_dict({}) == []

    def test_load_from_dict_not_dict_raises(self):
        with pytest.raises(ConfigError, match="top-level must be an object"):
            load_mcp_config_from_dict("string")

    def test_load_from_dict_servers_not_dict(self):
        with pytest.raises(ConfigError, match="must be an object"):
            load_mcp_config_from_dict({"mcpServers": "bad"})

    def test_server_name_empty(self):
        with pytest.raises(ConfigError, match="non-empty string"):
            load_mcp_config_from_dict({"mcpServers": {"": {"command": "echo"}}})

    def test_server_entry_not_dict(self):
        with pytest.raises(ConfigError, match="must be an object"):
            load_mcp_config_from_dict({"mcpServers": {"s": "not a dict"}})

    def test_multiple_transport_keys_error(self):
        with pytest.raises(ConfigError, match="exactly one"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo", "url": "http://x"}}}
            )

    def test_no_transport_keys_error(self):
        with pytest.raises(ConfigError, match="exactly one"):
            load_mcp_config_from_dict({"mcpServers": {"s": {"env": {}}}})

    def test_http_server_auto_transport_sse(self):
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"web": {"url": "http://localhost/sse"}}}
        )
        assert len(cfgs) == 1
        assert isinstance(cfgs[0], HttpServerConfig)
        assert cfgs[0].transport == "sse"

    def test_http_server_auto_transport_http(self):
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"web": {"url": "http://localhost/api"}}}
        )
        assert cfgs[0].transport == "http"

    def test_http_server_invalid_transport(self):
        with pytest.raises(ConfigError, match="transport"):
            load_mcp_config_from_dict(
                {"mcpServers": {"web": {"url": "http://x", "transport": "websocket"}}}
            )

    def test_http_server_bad_url(self):
        with pytest.raises(ConfigError, match="non-empty string"):
            load_mcp_config_from_dict(
                {"mcpServers": {"web": {"url": ""}}}
            )

    def test_stdio_server_bad_command(self):
        with pytest.raises(ConfigError, match="non-empty string"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": ""}}}
            )

    def test_stdio_runner_not_dict(self):
        with pytest.raises(ConfigError, match="must be an object"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": "not a dict"}}}
            )

    def test_runner_invalid_type(self):
        with pytest.raises(ConfigError, match="runner.type"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {"type": "invalid", "package": "p"}}}}
            )

    def test_runner_command_requires_command(self):
        with pytest.raises(ConfigError, match="requires 'command'"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {"type": "command"}}}}
            )

    def test_runner_uvx_requires_package(self):
        with pytest.raises(ConfigError, match="requires 'package'"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {"type": "uvx"}}}}
            )

    def test_runner_npx_requires_package(self):
        with pytest.raises(ConfigError, match="requires 'package'"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {"type": "npx"}}}}
            )

    def test_runner_docker_requires_image(self):
        with pytest.raises(ConfigError, match="requires 'image'"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {"type": "docker"}}}}
            )

    def test_runner_auto_requires_package_or_image(self):
        with pytest.raises(ConfigError, match="requires 'package' or 'image'"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {"type": "auto"}}}}
            )

    def test_runner_invalid_package_type(self):
        with pytest.raises(ConfigError, match="package_type"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {"type": "auto", "package": "p",
                                                  "package_type": "ruby"}}}}
            )

    def test_runner_valid(self):
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"s": {"runner": {"type": "uvx", "package": "mypkg",
                                              "args": ["--port", "3000"]}}}}
        )
        assert len(cfgs) == 1
        cfg = cfgs[0]
        assert isinstance(cfg, StdioServerConfig)
        assert cfg.runner is not None
        assert cfg.runner.type == "uvx"
        assert cfg.runner.package == "mypkg"
        assert cfg.runner.args == ("--port", "3000")

    def test_env_interpolation(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MY_VAR", "secret123")
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"s": {"command": "echo", "env": {"TOKEN": "${MY_VAR}"}}}}
        )
        assert cfgs[0].env["TOKEN"] == "secret123"

    def test_env_interpolation_missing_var(self):
        var_name = "DEFINITELY_NOT_SET_XYZ_12345"
        os.environ.pop(var_name, None)
        with pytest.raises(ConfigError, match=var_name):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo",
                                       "env": {"TOKEN": f"${{{var_name}}}"}}}}
            )

    def test_cached_tools_parsing(self):
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"s": {"command": "echo", "cachedTools": [
                {"name": "t1", "description": "desc1",
                 "inputSchema": {"type": "object"}},
                {"name": "", "description": "bad"},
                {"notname": "x"},
                42,
            ]}}}
        )
        assert len(cfgs[0].cached_tools) == 1
        assert cfgs[0].cached_tools[0]["name"] == "t1"

    def test_cached_tools_not_list(self):
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"s": {"command": "echo", "cachedTools": "not a list"}}}
        )
        assert cfgs[0].cached_tools == ()

    def test_timeout_s_valid(self):
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"s": {"command": "echo", "timeout_s": 60}}}
        )
        assert cfgs[0].timeout_s == 60

    def test_timeout_s_invalid(self):
        with pytest.raises(ConfigError, match="positive integer"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo", "timeout_s": -1}}}
            )

    def test_timeout_s_bool(self):
        with pytest.raises(ConfigError, match="positive integer"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo", "timeout_s": True}}}
            )

    def test_env_not_dict(self):
        with pytest.raises(ConfigError, match="must be an object"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo", "env": "bad"}}}
            )

    def test_env_non_string_value(self):
        with pytest.raises(ConfigError, match="must be a string"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo", "env": {"K": 123}}}}
            )

    def test_args_not_list(self):
        with pytest.raises(ConfigError, match="must be a list"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo", "args": "bad"}}}
            )

    def test_args_non_string_item(self):
        with pytest.raises(ConfigError, match="must be a string"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"command": "echo", "args": [123]}}}
            )

    def test_headers_interpolation(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("AUTH_TOKEN", "bearer_xyz")
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"web": {"url": "http://x",
                                     "headers": {"Authorization": "${AUTH_TOKEN}"}}}}
        )
        assert cfgs[0].headers["Authorization"] == "bearer_xyz"

    def test_docker_mounts(self):
        cfgs = load_mcp_config_from_dict(
            {"mcpServers": {"s": {"runner": {
                "type": "docker", "image": "myimg",
                "docker": {
                    "mounts": [{"source": "/host", "target": "/cnt", "readonly": True}],
                    "env_passthrough": ["HOME"],
                },
            }}}}
        )
        runner = cfgs[0].runner
        assert runner.docker.mounts[0].source == "/host"
        assert runner.docker.mounts[0].readonly is True
        assert runner.docker.env_passthrough == ("HOME",)

    def test_docker_mounts_not_list(self):
        with pytest.raises(ConfigError, match="must be a list"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {
                    "type": "docker", "image": "img",
                    "docker": {"mounts": "bad"},
                }}}}
            )

    def test_docker_mount_not_dict(self):
        with pytest.raises(ConfigError, match="must be an object"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {
                    "type": "docker", "image": "img",
                    "docker": {"mounts": ["not a dict"]},
                }}}}
            )

    def test_docker_mount_bad_source_target(self):
        with pytest.raises(ConfigError, match="source.*target"):
            load_mcp_config_from_dict(
                {"mcpServers": {"s": {"runner": {
                    "type": "docker", "image": "img",
                    "docker": {"mounts": [{"source": 1, "target": 2}]},
                }}}}
            )


class TestLoadMcpConfig:
    def test_no_file_returns_empty(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TERNO_MCP_CONFIG", raising=False)
        cfgs = load_mcp_config()
        assert cfgs == []

    def test_from_env_var(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.chdir(tmp_path)
        cfg_file = tmp_path / "custom.json"
        cfg_file.write_text(json.dumps(
            {"mcpServers": {"s": {"command": "echo"}}}
        ))
        monkeypatch.setenv("TERNO_MCP_CONFIG", str(cfg_file))
        cfgs = load_mcp_config()
        assert len(cfgs) == 1
        assert cfgs[0].name == "s"

    def test_from_project_default(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TERNO_MCP_CONFIG", raising=False)
        mcp_dir = tmp_path / ".terno"
        mcp_dir.mkdir()
        (mcp_dir / "mcp.json").write_text(json.dumps(
            {"mcpServers": {"local": {"command": "cat"}}}
        ))
        cfgs = load_mcp_config()
        assert len(cfgs) == 1
        assert cfgs[0].name == "local"

    def test_explicit_path_merges_with_default(self, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TERNO_MCP_CONFIG", raising=False)
        mcp_dir = tmp_path / ".terno"
        mcp_dir.mkdir()
        (mcp_dir / "mcp.json").write_text(json.dumps(
            {"mcpServers": {"default-srv": {"command": "default"}}}
        ))
        explicit = tmp_path / "explicit.json"
        explicit.write_text(json.dumps(
            {"mcpServers": {"extra-srv": {"command": "extra"}}}
        ))
        cfgs = load_mcp_config(explicit)
        names = {c.name for c in cfgs}
        assert "default-srv" in names
        assert "extra-srv" in names

    def test_explicit_path_overrides_default(self, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TERNO_MCP_CONFIG", raising=False)
        mcp_dir = tmp_path / ".terno"
        mcp_dir.mkdir()
        (mcp_dir / "mcp.json").write_text(json.dumps(
            {"mcpServers": {"srv": {"command": "default_cmd"}}}
        ))
        explicit = tmp_path / "explicit.json"
        explicit.write_text(json.dumps(
            {"mcpServers": {"srv": {"command": "explicit_cmd"}}}
        ))
        cfgs = load_mcp_config(explicit)
        assert len(cfgs) == 1
        assert cfgs[0].command == "explicit_cmd"

    def test_bad_json_raises(self, tmp_path: Path):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{not valid json!!!")
        with pytest.raises(ConfigError, match="not valid JSON"):
            load_mcp_config(bad_file)

    def test_explicit_missing_file_ok(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("TERNO_MCP_CONFIG", raising=False)
        cfgs = load_mcp_config(tmp_path / "nonexistent.json")
        assert cfgs == []
