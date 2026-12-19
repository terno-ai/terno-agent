"""Tests for cli.py — argument parsing, command dispatch, and helpers."""

from __future__ import annotations

import argparse
import json
from io import StringIO
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from terno_agent.cli import (
    AgentRenderer,
    CliPrompter,
    _build_parser,
    _diff_line_style,
    _format_call_body,
    _format_edit_diff,
    _format_result_body,
    _format_write_body,
    _lang_for_path,
    _make_memory_notifier,
    _parse_cli_kv,
    _parse_selection,
    _shutdown_mcp,
    _truncate,
    main,
)
from terno_agent.core.events import (
    IterationStart,
    TaskListUpdate,
    TextDelta,
    ToolCallEvent,
    ToolResultEvent,
    TurnEnd,
)
from terno_agent.core.exceptions import TernoError, ToolError
from terno_agent.memory.extractor import ExtractionResult
from terno_agent.tools.ask_user import Answer, Question


# ------------------------------------------------------------------ #
# Argument parser
# ------------------------------------------------------------------ #

class TestBuildParser:
    def test_parser_has_subcommands(self):
        p = _build_parser()
        args = p.parse_args(["ask", "hello"])
        assert args.command == "ask"
        assert args.task == ["hello"]

    def test_chat_subcommand(self):
        p = _build_parser()
        args = p.parse_args(["chat"])
        assert args.command == "chat"

    def test_config_subcommand(self):
        p = _build_parser()
        args = p.parse_args(["config"])
        assert args.command == "config"

    def test_deep_research_subcommand(self):
        p = _build_parser()
        args = p.parse_args(["deep_research"])
        assert args.command == "deep_research"

    def test_knowledge_alias(self):
        p = _build_parser()
        args = p.parse_args(["knowledge"])
        assert args.command == "knowledge"

    def test_no_command(self):
        p = _build_parser()
        args = p.parse_args([])
        assert args.command is None

    def test_quiet_flag(self):
        p = _build_parser()
        args = p.parse_args(["-q", "ask", "hello"])
        assert args.quiet is True

    def test_no_memory_flag(self):
        p = _build_parser()
        args = p.parse_args(["--no-memory", "ask", "hello"])
        assert args.no_memory is True

    def test_sandbox_flag(self):
        p = _build_parser()
        args = p.parse_args(["--sandbox", "docker", "ask", "hello"])
        assert args.sandbox == "docker"

    def test_sandbox_option(self):
        p = _build_parser()
        args = p.parse_args(["--sandbox-option", "image=python:3", "ask", "hello"])
        assert args.sandbox_option == ["image=python:3"]

    def test_multiple_sandbox_options(self):
        p = _build_parser()
        args = p.parse_args(
            ["--sandbox-option", "a=1", "--sandbox-option", "b=2", "ask", "hi"]
        )
        assert args.sandbox_option == ["a=1", "b=2"]


# ------------------------------------------------------------------ #
# main() dispatch
# ------------------------------------------------------------------ #

class TestMain:
    def test_no_command_prints_help(self):
        assert main([]) == 0

    @patch("terno_agent.cli._cmd_config", return_value=0)
    def test_dispatches_config(self, mock_cmd):
        assert main(["config"]) == 0
        mock_cmd.assert_called_once()

    @patch("terno_agent.cli._cmd_ask", return_value=0)
    def test_dispatches_ask(self, mock_cmd):
        assert main(["ask", "hello"]) == 0
        mock_cmd.assert_called_once()

    @patch("terno_agent.cli._cmd_ask", side_effect=TernoError("boom"))
    def test_terno_error_returns_2(self, mock_cmd):
        assert main(["ask", "hello"]) == 2

    @patch("terno_agent.cli._cmd_ask", side_effect=KeyboardInterrupt)
    def test_keyboard_interrupt_returns_130(self, mock_cmd):
        assert main(["ask", "hello"]) == 130


# ------------------------------------------------------------------ #
# _parse_cli_kv
# ------------------------------------------------------------------ #

class TestParseCliKv:
    def test_basic_kv(self):
        assert _parse_cli_kv(["a=1", "b=2"]) == {"a": "1", "b": "2"}

    def test_empty_list(self):
        assert _parse_cli_kv([]) == {}

    def test_missing_equals_raises(self):
        with pytest.raises(TernoError, match="must be 'key=value'"):
            _parse_cli_kv(["nope"])

    def test_empty_key_raises(self):
        with pytest.raises(TernoError, match="has empty key"):
            _parse_cli_kv(["=val"])

    def test_value_with_equals(self):
        result = _parse_cli_kv(["url=http://host?a=b"])
        assert result == {"url": "http://host?a=b"}


# ------------------------------------------------------------------ #
# _shutdown_mcp
# ------------------------------------------------------------------ #

class TestShutdownMcp:
    def test_no_sandbox_no_manager(self):
        agent = MagicMock(spec=[])
        _shutdown_mcp(agent)

    def test_calls_sandbox_close(self):
        sandbox = MagicMock()
        agent = MagicMock(sandbox=sandbox, spec=["sandbox"])
        _shutdown_mcp(agent)
        sandbox.close.assert_called_once()

    def test_calls_manager_shutdown(self):
        manager = MagicMock()
        agent = MagicMock(sandbox=None, mcp_manager=manager, spec=["sandbox", "mcp_manager"])
        _shutdown_mcp(agent)
        manager.shutdown.assert_called_once()

    def test_sandbox_close_exception_swallowed(self):
        sandbox = MagicMock()
        sandbox.close.side_effect = RuntimeError("boom")
        agent = MagicMock(sandbox=sandbox, spec=["sandbox"])
        _shutdown_mcp(agent)  # should not raise


# ------------------------------------------------------------------ #
# _make_memory_notifier
# ------------------------------------------------------------------ #

class TestMemoryNotifier:
    def test_changed_prints(self):
        from rich.console import Console
        console = Console(file=StringIO())
        notify = _make_memory_notifier(console)
        result = ExtractionResult(saved=1)
        assert result.changed
        notify(result)
        output = console.file.getvalue()
        assert "memory updated" in output

    def test_not_changed_silent(self):
        from rich.console import Console
        console = Console(file=StringIO())
        notify = _make_memory_notifier(console)
        result = ExtractionResult()
        assert not result.changed
        notify(result)
        output = console.file.getvalue()
        assert output == ""


# ------------------------------------------------------------------ #
# _truncate
# ------------------------------------------------------------------ #

class TestTruncate:
    def test_no_truncation(self):
        assert _truncate("hello", 10) == "hello"

    def test_truncation_applied(self):
        result = _truncate("hello world", 5)
        assert result.startswith("hello")
        assert "truncated" in result
        assert "6 chars" in result

    def test_exact_limit(self):
        assert _truncate("abcde", 5) == "abcde"


# ------------------------------------------------------------------ #
# _lang_for_path
# ------------------------------------------------------------------ #

class TestLangForPath:
    @pytest.mark.parametrize("path,expected", [
        ("foo.py", "python"),
        ("bar.js", "javascript"),
        ("baz.ts", "typescript"),
        ("qux.tsx", "tsx"),
        ("quux.jsx", "jsx"),
        ("README.md", "markdown"),
        ("script.sh", "bash"),
        ("data.json", "json"),
        ("config.yaml", "yaml"),
        ("config.yml", "yaml"),
        ("settings.toml", "toml"),
        ("query.sql", "sql"),
        ("unknown.xyz", "text"),
        ("UPPER.PY", "python"),
    ])
    def test_extension_mapping(self, path, expected):
        assert _lang_for_path(path) == expected


# ------------------------------------------------------------------ #
# _diff_line_style
# ------------------------------------------------------------------ #

class TestDiffLineStyle:
    @pytest.mark.parametrize("line,style", [
        ("--- a/foo.py", "bold"),
        ("+++ b/foo.py", "bold"),
        ("@@ -1,3 +1,3 @@", "cyan"),
        ("+added", "green"),
        ("-removed", "red"),
        (" context", ""),
    ])
    def test_styles(self, line, style):
        assert _diff_line_style(line) == style


# ------------------------------------------------------------------ #
# _format_result_body
# ------------------------------------------------------------------ #

class TestFormatResultBody:
    def test_empty_body(self):
        from rich.text import Text
        result = _format_result_body("   ")
        assert isinstance(result, Text)
        assert "empty" in str(result)

    def test_json_body(self):
        from rich.syntax import Syntax
        body = json.dumps({"key": "value"})
        result = _format_result_body(body)
        assert isinstance(result, Syntax)

    def test_non_json_body(self):
        from rich.text import Text
        result = _format_result_body("not json at all {")
        assert isinstance(result, Text)


# ------------------------------------------------------------------ #
# _format_call_body
# ------------------------------------------------------------------ #

class TestFormatCallBody:
    def test_bash_command(self):
        from rich.syntax import Syntax
        result = _format_call_body("bash", {"command": "ls -la"})
        assert isinstance(result, Syntax)

    def test_spawn_agent(self):
        from rich.text import Text
        result = _format_call_body("spawn_agent", {"prompt": "do stuff", "task": "task desc"})
        assert isinstance(result, Text)

    def test_spawn_agent_no_task(self):
        from rich.text import Text
        result = _format_call_body("spawn_agent", {"prompt": "do stuff"})
        assert isinstance(result, Text)

    def test_write_file_new(self, tmp_path):
        result = _format_call_body("write_file", {
            "path": str(tmp_path / "new.py"),
            "content": "print('hello')",
        })
        from rich.syntax import Syntax
        assert isinstance(result, Syntax)

    def test_edit_file(self):
        from rich.text import Text
        result = _format_call_body("edit_file", {
            "path": "foo.py",
            "old_string": "old",
            "new_string": "new",
        })
        assert isinstance(result, Text)

    def test_generic_tool(self):
        from rich.syntax import Syntax
        result = _format_call_body("read_file", {"path": "/tmp/foo"})
        assert isinstance(result, Syntax)


# ------------------------------------------------------------------ #
# _format_edit_diff
# ------------------------------------------------------------------ #

class TestFormatEditDiff:
    def test_no_difference(self):
        from rich.text import Text
        result = _format_edit_diff(path="foo.py", old="same", new="same", replace_all=False)
        assert isinstance(result, Text)
        assert "no textual difference" in str(result)

    def test_with_difference(self):
        result = _format_edit_diff(path="foo.py", old="old", new="new", replace_all=False)
        assert isinstance(result, object)

    def test_replace_all_marker(self):
        result = _format_edit_diff(path="foo.py", old="old", new="new", replace_all=True)
        plain = str(result)
        assert "replace_all" in plain

    def test_truncation_long_diff(self):
        old_lines = "\n".join(f"line {i}" for i in range(300))
        new_lines = "\n".join(f"changed {i}" for i in range(300))
        result = _format_edit_diff(path="big.py", old=old_lines, new=new_lines, replace_all=False)
        plain = str(result)
        assert "truncated" in plain

    def test_empty_path(self):
        result = _format_edit_diff(path="", old="a", new="b", replace_all=False)
        plain = str(result)
        assert "unspecified" in plain


# ------------------------------------------------------------------ #
# _format_write_body
# ------------------------------------------------------------------ #

class TestFormatWriteBody:
    def test_new_file(self, tmp_path):
        from rich.syntax import Syntax
        result = _format_write_body(
            path=str(tmp_path / "new.py"), content="print('hi')", overwrite=False
        )
        assert isinstance(result, Syntax)

    def test_existing_file_shows_diff(self, tmp_path):
        f = tmp_path / "exist.py"
        f.write_text("old content")
        result = _format_write_body(path=str(f), content="new content", overwrite=True)
        from rich.text import Text
        assert isinstance(result, Text)

    def test_empty_path(self):
        result = _format_write_body(path="", content="stuff", overwrite=False)
        from rich.syntax import Syntax
        assert isinstance(result, Syntax)


# ------------------------------------------------------------------ #
# _parse_selection
# ------------------------------------------------------------------ #

class TestParseSelection:
    def _console(self):
        from rich.console import Console
        return Console(file=StringIO())

    def test_valid_single(self):
        assert _parse_selection("1", 3, False, self._console()) == [1]

    def test_valid_multi(self):
        assert _parse_selection("1,3", 3, True, self._console()) == [1, 3]

    def test_empty_input(self):
        assert _parse_selection("", 3, False, self._console()) is None

    def test_non_numeric(self):
        assert _parse_selection("abc", 3, False, self._console()) is None

    def test_out_of_range(self):
        assert _parse_selection("5", 3, False, self._console()) is None

    def test_zero_index(self):
        assert _parse_selection("0", 3, False, self._console()) is None

    def test_single_select_multiple_values(self):
        assert _parse_selection("1,2", 3, False, self._console()) is None

    def test_dedup(self):
        assert _parse_selection("1,1,2", 3, True, self._console()) == [1, 2]


# ------------------------------------------------------------------ #
# AgentRenderer
# ------------------------------------------------------------------ #

class TestAgentRenderer:
    def _make(self):
        from rich.console import Console
        console = Console(file=StringIO(), force_terminal=True)
        return AgentRenderer(console), console

    def test_iteration_start_ignored(self):
        renderer, console = self._make()
        renderer(IterationStart(agent="main", iteration=1))
        assert console.file.getvalue() == ""

    def test_text_delta_streams(self):
        renderer, console = self._make()
        renderer(TextDelta(agent="main", text="hello"))
        renderer.finalize()
        output = console.file.getvalue()
        assert "hello" in output

    def test_text_delta_empty_skipped(self):
        renderer, console = self._make()
        renderer(TextDelta(agent="main", text=""))
        assert not renderer._stream_open

    def test_agent_switch_closes_stream(self):
        renderer, console = self._make()
        renderer(TextDelta(agent="main", text="a"))
        renderer(TextDelta(agent="sub", text="b"))
        renderer.finalize()
        output = console.file.getvalue()
        assert "a" in output
        assert "b" in output

    def test_turn_end_closes_stream(self):
        from terno_agent.core.messages import AssistantMessage
        renderer, console = self._make()
        renderer(TextDelta(agent="main", text="hi"))
        renderer(TurnEnd(agent="main", message=AssistantMessage(content="hi")))
        assert not renderer._stream_open

    def test_tool_call_panel(self):
        renderer, console = self._make()
        call = MagicMock()
        call.name = "bash"
        call.arguments = {"command": "ls"}
        renderer(ToolCallEvent(agent="main", call=call))
        output = console.file.getvalue()
        assert "ls" in output

    def test_tool_call_ask_user(self):
        renderer, console = self._make()
        call = MagicMock()
        call.name = "ask_user"
        call.arguments = {"questions": [1, 2]}
        renderer(ToolCallEvent(agent="main", call=call))
        output = console.file.getvalue()
        assert "2 question" in output

    def test_tool_result_ok(self):
        renderer, console = self._make()
        result = MagicMock()
        result.content = '{"ok": true}'
        result.is_error = False
        renderer(ToolResultEvent(agent="main", result=result))
        output = console.file.getvalue()
        # checkmark
        assert "✓" in output

    def test_tool_result_error(self):
        renderer, console = self._make()
        result = MagicMock()
        result.content = "something went wrong"
        result.is_error = True
        renderer(ToolResultEvent(agent="main", result=result))
        output = console.file.getvalue()
        assert "✗" in output

    def test_task_list_update(self):
        renderer, console = self._make()
        tasks = [
            {"status": "completed", "subject": "Done task"},
            {"status": "in_progress", "subject": "Active", "active_form": "Working on it"},
            {"status": "pending", "subject": "Todo"},
        ]
        renderer(TaskListUpdate(agent="main", tasks=tasks))
        output = console.file.getvalue()
        assert "Done task" in output
        assert "Working on it" in output
        assert "Todo" in output
        assert "todo" in output  # panel title

    def test_task_list_empty(self):
        renderer, console = self._make()
        renderer(TaskListUpdate(agent="main", tasks=[]))
        assert console.file.getvalue() == ""

    def test_reset(self):
        renderer, _ = self._make()
        renderer._current_agent = "main"
        renderer.reset()
        assert renderer._current_agent is None


# ------------------------------------------------------------------ #
# _cmd_config
# ------------------------------------------------------------------ #

class TestCmdConfig:
    @patch("terno_agent.cli.Config.from_env")
    def test_prints_config(self, mock_from_env):
        mock_cfg = MagicMock()
        mock_cfg.display.return_value = "config output"
        mock_from_env.return_value = mock_cfg
        from terno_agent.cli import _cmd_config
        args = argparse.Namespace()
        assert _cmd_config(args) == 0
        mock_cfg.display.assert_called_once()


# ------------------------------------------------------------------ #
# _cmd_deep_research
# ------------------------------------------------------------------ #

class TestCmdDeepResearch:
    @patch("terno_agent.cli._run_deep_research")
    def test_dispatches(self, mock_run):
        from terno_agent.cli import _cmd_deep_research
        args = argparse.Namespace()
        assert _cmd_deep_research(args) == 0
        mock_run.assert_called_once()


# ------------------------------------------------------------------ #
# _build_agent
# ------------------------------------------------------------------ #

class TestBuildAgent:
    @patch("terno_agent.cli.TernoAgent.from_env")
    @patch("terno_agent.cli.Config.from_env")
    def test_no_overrides_calls_from_env(self, mock_config, mock_from_env):
        from terno_agent.cli import _build_agent
        mock_config.return_value = MagicMock(
            sandbox_options={}, memory_enabled=True
        )
        mock_from_env.return_value = MagicMock()
        args = argparse.Namespace(
            no_memory=False, sandbox=None, sandbox_option=[], quiet=False
        )
        _build_agent(args)
        mock_from_env.assert_called_once()

    @patch("terno_agent.cli.TernoAgent.from_config")
    @patch("terno_agent.cli.Config.from_env")
    def test_no_memory_overrides_config(self, mock_config, mock_from_config):
        from terno_agent.cli import _build_agent
        cfg = MagicMock(sandbox_options={}, memory_enabled=True)
        mock_config.return_value = cfg
        mock_from_config.return_value = MagicMock()
        args = argparse.Namespace(
            no_memory=True, sandbox=None, sandbox_option=[], quiet=False
        )
        _build_agent(args)
        assert cfg.memory_enabled is False
        mock_from_config.assert_called_once()

    @patch("terno_agent.cli.TernoAgent.from_config")
    @patch("terno_agent.cli.Config.from_env")
    def test_sandbox_override(self, mock_config, mock_from_config):
        from terno_agent.cli import _build_agent
        cfg = MagicMock(sandbox_options={}, memory_enabled=True)
        mock_config.return_value = cfg
        mock_from_config.return_value = MagicMock()
        args = argparse.Namespace(
            no_memory=False, sandbox="docker", sandbox_option=[], quiet=False
        )
        _build_agent(args)
        assert cfg.sandbox == "docker"

    @patch("terno_agent.cli.TernoAgent.from_config")
    @patch("terno_agent.cli.Config.from_env")
    def test_sandbox_import_string(self, mock_config, mock_from_config):
        from terno_agent.cli import _build_agent
        cfg = MagicMock(sandbox_options={}, memory_enabled=True)
        mock_config.return_value = cfg
        mock_from_config.return_value = MagicMock()
        args = argparse.Namespace(
            no_memory=False, sandbox="my.pkg:MySandbox",
            sandbox_option=[], quiet=False,
        )
        _build_agent(args)
        assert cfg.sandbox == "my.pkg:MySandbox"

    @patch("terno_agent.cli.TernoAgent.from_config")
    @patch("terno_agent.cli.Config.from_env")
    def test_sandbox_options_merged(self, mock_config, mock_from_config):
        from terno_agent.cli import _build_agent
        cfg = MagicMock(sandbox_options={"existing": "val"}, memory_enabled=True)
        mock_config.return_value = cfg
        mock_from_config.return_value = MagicMock()
        args = argparse.Namespace(
            no_memory=False, sandbox=None,
            sandbox_option=["new=opt"], quiet=False,
        )
        _build_agent(args)
        assert cfg.sandbox_options == {"existing": "val", "new": "opt"}


# ------------------------------------------------------------------ #
# CliPrompter
# ------------------------------------------------------------------ #

class TestCliPrompter:
    def test_non_tty_raises(self, monkeypatch):
        from rich.console import Console
        monkeypatch.setattr("sys.stdin", StringIO())
        prompter = CliPrompter(Console(file=StringIO()))
        q = Question(question="What?", options=[], multi_select=False)
        with pytest.raises(ToolError, match="stdin is not a TTY"):
            prompter([q])


# ------------------------------------------------------------------ #
# CliPermissionPrompter
# ------------------------------------------------------------------ #

class TestCliPermissionPrompter:
    def test_non_tty_allows(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        monkeypatch.setattr("sys.stdin", StringIO())
        prompter = CliPermissionPrompter(Console(file=StringIO()))
        req = PermissionRequest(tool_name="bash", arguments={"command": "ls"})
        decision = prompter(req)
        assert decision.kind == "allow_once"

    def test_allow_once_tty(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "1")
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPermissionPrompter(console)
        req = PermissionRequest(tool_name="bash", arguments={"command": "ls"})
        decision = prompter(req)
        assert decision.kind == "allow_once"

    def test_allow_always_tty(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "2")
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPermissionPrompter(console)
        req = PermissionRequest(tool_name="bash", arguments={"command": "ls"})
        decision = prompter(req)
        assert decision.kind == "allow_always"

    def test_deny_tty(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        inputs = iter(["3", "Don't do that"])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPermissionPrompter(console)
        req = PermissionRequest(tool_name="bash", arguments={"command": "rm -rf /"})
        decision = prompter(req)
        assert decision.kind == "deny"
        assert decision.feedback == "Don't do that"

    def test_deny_eof_on_reason(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        def _input(prompt=""):
            if "feedback" in prompt:
                raise EOFError
            return "3"
        monkeypatch.setattr("builtins.input", _input)
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPermissionPrompter(console)
        req = PermissionRequest(tool_name="bash", arguments={"command": "ls"})
        decision = prompter(req)
        assert decision.kind == "deny"
        assert decision.feedback == "Denied by user."

    def test_read_choice_invalid_then_valid(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        inputs = iter(["x", "99", "1"])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPermissionPrompter(console)
        req = PermissionRequest(tool_name="bash", arguments={"command": "ls"})
        decision = prompter(req)
        assert decision.kind == "allow_once"

    def test_read_choice_eof_defaults_deny(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        def _input(prompt=""):
            raise EOFError
        monkeypatch.setattr("builtins.input", _input)
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPermissionPrompter(console)
        req = PermissionRequest(tool_name="bash", arguments={"command": "ls"})
        decision = prompter(req)
        assert decision.kind == "deny"

    def test_renderer_finalized_on_tty(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "1")
        console = Console(file=StringIO(), force_terminal=True)
        renderer = MagicMock()
        prompter = CliPermissionPrompter(console, renderer=renderer)
        req = PermissionRequest(tool_name="bash", arguments={"command": "ls"})
        prompter(req)
        renderer.finalize.assert_called()

    def test_render_request_non_serializable_args(self, monkeypatch):
        from rich.console import Console
        from terno_agent.cli import CliPermissionPrompter
        from terno_agent.core.permissions import PermissionRequest
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "1")
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPermissionPrompter(console)
        req = PermissionRequest(tool_name="bash", arguments={"cmd": object()})
        decision = prompter(req)
        assert decision.kind == "allow_once"


# ------------------------------------------------------------------ #
# _run_deep_research
# ------------------------------------------------------------------ #

class TestRunDeepResearch:
    @patch("terno_agent.cli.asyncio.run")
    def test_success(self, mock_asyncio_run):
        from terno_agent.cli import _run_deep_research
        from rich.console import Console
        console = Console(file=StringIO())
        _run_deep_research(console)
        mock_asyncio_run.assert_called_once()

    @patch("terno_agent.cli.asyncio.run", side_effect=TernoError("no database"))
    def test_terno_error_printed(self, mock_run):
        from terno_agent.cli import _run_deep_research
        from rich.console import Console
        console = Console(file=StringIO(), force_terminal=True)
        _run_deep_research(console)
        output = console.file.getvalue()
        assert "deep research failed" in output
        assert "no database" in output


# ------------------------------------------------------------------ #
# _read_existing
# ------------------------------------------------------------------ #

class TestReadExisting:
    def test_existing_file(self, tmp_path):
        from terno_agent.cli import _read_existing
        f = tmp_path / "test.txt"
        f.write_text("hello")
        assert _read_existing(str(f)) == "hello"

    def test_nonexistent_file(self, tmp_path):
        from terno_agent.cli import _read_existing
        assert _read_existing(str(tmp_path / "nope.txt")) is None

    def test_directory_returns_none(self, tmp_path):
        from terno_agent.cli import _read_existing
        assert _read_existing(str(tmp_path)) is None

    def test_oserror_returns_none(self):
        from terno_agent.cli import _read_existing
        with patch("pathlib.Path.expanduser", side_effect=OSError("bad")):
            assert _read_existing("/some/bad/path") is None


# ------------------------------------------------------------------ #
# _cmd_ask
# ------------------------------------------------------------------ #

class TestCmdAsk:
    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._build_agent")
    def test_success_quiet(self, mock_build, mock_run, mock_shutdown):
        from terno_agent.cli import _cmd_ask
        from terno_agent.agents.base import AgentRun
        run = AgentRun(answer="result text")
        mock_run.return_value = (run, None)
        mock_build.return_value = MagicMock()
        args = argparse.Namespace(task=["hello", "world"], quiet=True)
        assert _cmd_ask(args) == 0
        mock_shutdown.assert_called_once()

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._build_agent")
    def test_success_verbose(self, mock_build, mock_run, mock_shutdown):
        from terno_agent.cli import _cmd_ask
        from terno_agent.agents.base import AgentRun
        run = AgentRun(answer="result text")
        mock_run.return_value = (run, None)
        mock_build.return_value = MagicMock()
        args = argparse.Namespace(task=["hello"], quiet=False)
        assert _cmd_ask(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._build_agent")
    def test_terno_error(self, mock_build, mock_run, mock_shutdown):
        from terno_agent.cli import _cmd_ask
        mock_run.return_value = (None, TernoError("bad"))
        mock_build.return_value = MagicMock()
        args = argparse.Namespace(task=["hello"], quiet=False)
        assert _cmd_ask(args) == 2

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._build_agent")
    def test_other_exception_raised(self, mock_build, mock_run, mock_shutdown):
        from terno_agent.cli import _cmd_ask
        mock_run.return_value = (None, ValueError("unexpected"))
        mock_build.return_value = MagicMock()
        args = argparse.Namespace(task=["hello"], quiet=False)
        with pytest.raises(ValueError, match="unexpected"):
            _cmd_ask(args)
        mock_shutdown.assert_called_once()


# ------------------------------------------------------------------ #
# _run_turn_with_cancel
# ------------------------------------------------------------------ #

class TestRunTurnWithCancel:
    @patch("terno_agent.cli.signal.signal")
    def test_success(self, mock_signal):
        from terno_agent.cli import _run_turn_with_cancel
        from terno_agent.agents.base import AgentRun
        from rich.console import Console
        agent = MagicMock()
        agent.run.return_value = AgentRun(answer="hi")
        console = Console(file=StringIO())
        result, exc = _run_turn_with_cancel(agent, "hello", console)
        assert result is not None
        assert result.answer == "hi"
        assert exc is None
        agent.reset_cancel.assert_called_once()

    @patch("terno_agent.cli.signal.signal")
    def test_exception_in_worker(self, mock_signal):
        from terno_agent.cli import _run_turn_with_cancel
        from rich.console import Console
        agent = MagicMock()
        agent.run.side_effect = RuntimeError("boom")
        console = Console(file=StringIO())
        result, exc = _run_turn_with_cancel(agent, "hello", console)
        assert result is None
        assert isinstance(exc, RuntimeError)
        agent.reset_cancel.assert_called_once()


# ------------------------------------------------------------------ #
# CliPrompter (TTY mode)
# ------------------------------------------------------------------ #

class TestCliPrompterTTY:
    def test_single_select_option(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "1")
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPrompter(console)
        q = Question(
            question="Pick one?",
            options=[QuestionOption(label="A", description="Option A"), QuestionOption(label="B")],
            multi_select=False,
        )
        answers = prompter([q])
        assert len(answers) == 1
        assert answers[0].selected == ["A"]
        assert answers[0].other_text is None

    def test_other_option(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        inputs = iter(["3", "custom text"])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPrompter(console)
        q = Question(
            question="Pick?",
            options=[QuestionOption(label="A"), QuestionOption(label="B")],
            multi_select=False,
        )
        answers = prompter([q])
        assert len(answers) == 1
        assert answers[0].other_text == "custom text"
        assert answers[0].selected == []

    def test_other_empty_reprompts(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        inputs = iter(["2", "", "1"])  # pick Other, empty, then pick option 1
        monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPrompter(console)
        q = Question(
            question="Pick?",
            options=[QuestionOption(label="A")],
            multi_select=False,
        )
        answers = prompter([q])
        assert answers[0].selected == ["A"]

    def test_multi_select(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "1,2")
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPrompter(console)
        q = Question(
            question="Pick many?",
            options=[QuestionOption(label="A"), QuestionOption(label="B")],
            multi_select=True,
        )
        answers = prompter([q])
        assert answers[0].selected == ["A", "B"]

    def test_eof_on_select_raises(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=EOFError))
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPrompter(console)
        q = Question(
            question="Pick?",
            options=[QuestionOption(label="A")],
            multi_select=False,
        )
        with pytest.raises(ToolError, match="stdin closed"):
            prompter([q])

    def test_eof_on_other_input_raises(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        call_count = {"n": 0}
        def _input(prompt=""):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return "2"  # pick Other
            raise EOFError
        monkeypatch.setattr("builtins.input", _input)
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPrompter(console)
        q = Question(
            question="Pick?",
            options=[QuestionOption(label="A")],
            multi_select=False,
        )
        with pytest.raises(ToolError, match="stdin closed"):
            prompter([q])

    def test_renderer_finalized(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "1")
        console = Console(file=StringIO(), force_terminal=True)
        renderer = MagicMock()
        prompter = CliPrompter(console, renderer=renderer)
        q = Question(
            question="Pick?",
            options=[QuestionOption(label="A")],
            multi_select=False,
        )
        prompter([q])
        renderer.finalize.assert_called()

    def test_multiple_questions(self, monkeypatch):
        from rich.console import Console
        from terno_agent.tools.ask_user import QuestionOption
        tty = MagicMock()
        tty.isatty.return_value = True
        monkeypatch.setattr("sys.stdin", tty)
        monkeypatch.setattr("builtins.input", lambda prompt="": "1")
        console = Console(file=StringIO(), force_terminal=True)
        prompter = CliPrompter(console)
        q1 = Question(question="Q1?", options=[QuestionOption(label="A")], multi_select=False)
        q2 = Question(question="Q2?", options=[QuestionOption(label="B")], multi_select=False)
        answers = prompter([q1, q2])
        assert len(answers) == 2
        assert answers[0].selected == ["A"]
        assert answers[1].selected == ["B"]


# ------------------------------------------------------------------ #
# _cmd_chat
# ------------------------------------------------------------------ #

class TestCmdChat:
    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_exit_on_eof(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=EOFError))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0
        mock_shutdown.assert_called_once()

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_exit_command(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_quit_command(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["quit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_colon_q_command(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=[":q"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_empty_line_skipped(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_clear_command(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        agent = MagicMock()
        mock_build.return_value = agent
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["/clear", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0
        agent.clear_history.assert_called_once()

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_reset_command(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        agent = MagicMock()
        mock_build.return_value = agent
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["/reset", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0
        agent.clear_history.assert_called_once()

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_usage_command(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        agent = MagicMock()
        agent.usage.total_input_tokens = 100
        agent.usage.total_output_tokens = 50
        agent.usage.llm_calls = 2
        agent.usage.last_input_tokens = 30
        agent.usage.last_output_tokens = 20
        mock_build.return_value = agent
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["/usage", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_tokens_command(self, mock_build, mock_shutdown, monkeypatch):
        from terno_agent.cli import _cmd_chat
        agent = MagicMock()
        agent.usage.total_input_tokens = 100
        agent.usage.total_output_tokens = 50
        agent.usage.llm_calls = 2
        agent.usage.last_input_tokens = 30
        agent.usage.last_output_tokens = 20
        mock_build.return_value = agent
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["/tokens", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._run_deep_research")
    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_deep_research_command(self, mock_build, mock_shutdown, mock_research, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["/deep_research", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0
        mock_research.assert_called_once()

    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_run_turn_error_terno(self, mock_build, mock_shutdown, mock_run, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        mock_run.return_value = (None, TernoError("bad"))
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hello", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_run_turn_error_other(self, mock_build, mock_shutdown, mock_run, monkeypatch):
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        mock_run.return_value = (None, ValueError("bad"))
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hello", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_run_turn_cancelled(self, mock_build, mock_shutdown, mock_run, monkeypatch):
        from terno_agent.cli import _cmd_chat
        from terno_agent.agents.base import AgentRun
        mock_build.return_value = MagicMock()
        run = AgentRun(answer="", cancelled=True)
        mock_run.return_value = (run, None)
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hello", "exit"]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._run_turn_with_cancel")
    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_quiet_mode_prints_answer(self, mock_build, mock_shutdown, mock_run, monkeypatch):
        from terno_agent.cli import _cmd_chat
        from terno_agent.agents.base import AgentRun
        mock_build.return_value = MagicMock()
        run = AgentRun(answer="the answer")
        mock_run.return_value = (run, None)
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=["hello", "exit"]))
        args = argparse.Namespace(quiet=True, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_double_ctrlc_exits(self, mock_build, mock_shutdown, monkeypatch):
        import time
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        call_count = {"n": 0}
        def _input(prompt=""):
            call_count["n"] += 1
            if call_count["n"] <= 2:
                raise KeyboardInterrupt
            return "exit"
        monkeypatch.setattr("builtins.input", _input)
        monkeypatch.setattr("time.monotonic", MagicMock(side_effect=[1.0, 1.5]))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0

    @patch("terno_agent.cli._shutdown_mcp")
    @patch("terno_agent.cli._build_agent")
    def test_single_ctrlc_continues(self, mock_build, mock_shutdown, monkeypatch):
        import time
        from terno_agent.cli import _cmd_chat
        mock_build.return_value = MagicMock()
        call_count = {"n": 0}
        def _input(prompt=""):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise KeyboardInterrupt
            return "exit"
        monkeypatch.setattr("builtins.input", _input)
        monkeypatch.setattr("time.monotonic", MagicMock(return_value=0.0))
        args = argparse.Namespace(quiet=False, no_memory=False, sandbox=None, sandbox_option=[])
        assert _cmd_chat(args) == 0


# ------------------------------------------------------------------ #
# _cmd_login
# ------------------------------------------------------------------ #

class TestCmdLogin:
    def test_parser_has_login_subcommand(self):
        p = _build_parser()
        args = p.parse_args(["login"])
        assert args.command == "login"

    def test_parser_login_api_key_flag(self):
        p = _build_parser()
        args = p.parse_args(["login", "--api-key"])
        assert args.api_key is True

    @patch("terno_agent.cli._login_with_api_key", return_value=0)
    def test_api_key_flag_calls_login_with_api_key(self, mock_login):
        from terno_agent.cli import _cmd_login
        args = argparse.Namespace(api_key=True)
        assert _cmd_login(args) == 0
        mock_login.assert_called_once()

    @patch("shutil.which", return_value=None)
    @patch("terno_agent.cli._login_with_api_key", return_value=0)
    def test_no_ant_falls_back_to_api_key(self, mock_login, mock_which):
        from terno_agent.cli import _cmd_login
        args = argparse.Namespace(api_key=False)
        assert _cmd_login(args) == 0
        mock_login.assert_called_once()

    @patch("subprocess.run")
    @patch("shutil.which", return_value="/usr/bin/ant")
    def test_ant_success(self, mock_which, mock_run):
        from terno_agent.cli import _cmd_login
        mock_run.return_value = MagicMock(returncode=0)
        args = argparse.Namespace(api_key=False)
        assert _cmd_login(args) == 0
        mock_run.assert_called_once_with(
            ["/usr/bin/ant", "auth", "login", "--no-browser"], check=False
        )

    @patch("terno_agent.cli._login_with_api_key", return_value=0)
    @patch("subprocess.run")
    @patch("shutil.which", return_value="/usr/bin/ant")
    def test_ant_failure_falls_back(self, mock_which, mock_run, mock_login):
        from terno_agent.cli import _cmd_login
        mock_run.return_value = MagicMock(returncode=1)
        args = argparse.Namespace(api_key=False)
        assert _cmd_login(args) == 0
        mock_login.assert_called_once()


class TestLoginWithApiKey:
    def test_saves_key_to_settings(self, tmp_path, monkeypatch):
        from pathlib import Path as _Path
        from terno_agent.cli import _login_with_api_key
        from rich.console import Console

        settings_dir = tmp_path / ".terno"
        settings_dir.mkdir()
        settings_file = settings_dir / "settings.json"
        settings_file.write_text(
            json.dumps({
                "provider": "anthropic",
                "apiKeyHelper": "echo old",
                "env": {"ANTHROPIC_VERTEX_BASE_URL": "old"},
            }),
            encoding="utf-8",
        )

        original_expanduser = _Path.expanduser

        def fake_expanduser(self):
            if str(self) == "~/.terno":
                return settings_dir
            return original_expanduser(self)

        monkeypatch.setattr(_Path, "expanduser", fake_expanduser)
        monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-test-key")

        mock_client = MagicMock()
        mock_anthropic = MagicMock(return_value=mock_client)

        with patch.dict("sys.modules", {}):
            with patch("builtins.__import__", wraps=__import__):
                console = Console(file=StringIO())
                with patch("anthropic.Anthropic", mock_anthropic, create=True):
                    result = _login_with_api_key(console)

        assert result == 0
        saved = json.loads(settings_file.read_text(encoding="utf-8"))
        assert saved["apiKey"] == "sk-test-key"
        assert "apiKeyHelper" not in saved
        assert "env" not in saved

    def test_cancelled_on_eof(self, monkeypatch):
        from terno_agent.cli import _login_with_api_key
        from rich.console import Console

        monkeypatch.setattr("getpass.getpass", MagicMock(side_effect=EOFError))
        console = Console(file=StringIO())
        assert _login_with_api_key(console) == 1

    def test_empty_key_returns_1(self, monkeypatch):
        from terno_agent.cli import _login_with_api_key
        from rich.console import Console

        monkeypatch.setattr("getpass.getpass", lambda prompt="": "")
        console = Console(file=StringIO())
        assert _login_with_api_key(console) == 1


# ------------------------------------------------------------------ #
# _cmd_auth_status
# ------------------------------------------------------------------ #

class TestCmdAuthStatus:
    def test_parser_has_auth_status(self):
        p = _build_parser()
        args = p.parse_args(["auth-status"])
        assert args.command == "auth-status"

    def test_no_credentials(self, monkeypatch, tmp_path):
        from pathlib import Path as _Path
        from terno_agent.cli import _cmd_auth_status

        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.setattr("shutil.which", lambda name: None)
        original_expanduser = _Path.expanduser
        def fake_expanduser(self):
            if ".config" in str(self) or ".terno" in str(self):
                return tmp_path / self.name
            return original_expanduser(self)
        monkeypatch.setattr(_Path, "expanduser", fake_expanduser)

        args = argparse.Namespace()
        assert _cmd_auth_status(args) == 0

    def test_with_api_key(self, monkeypatch, tmp_path):
        from pathlib import Path as _Path
        from terno_agent.cli import _cmd_auth_status

        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.setattr("shutil.which", lambda name: None)
        original_expanduser = _Path.expanduser
        def fake_expanduser(self):
            if ".config" in str(self) or ".terno" in str(self):
                return tmp_path / self.name
            return original_expanduser(self)
        monkeypatch.setattr(_Path, "expanduser", fake_expanduser)

        args = argparse.Namespace()
        assert _cmd_auth_status(args) == 0
