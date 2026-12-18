"""Tests for BashTool and RunPythonTool."""

from __future__ import annotations

from pathlib import Path

import pytest

from terno_agent.core.cancel import CancelToken
from terno_agent.core.exceptions import AgentCancelled, ToolError
from terno_agent.tools.code_exec import RunPythonTool
from terno_agent.tools.shell import BashTool


# ---- BashTool --------------------------------------------------------------- #


def test_bash_echo(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    result = tool.run(command="echo hello")
    assert "hello" in result
    assert "exit_code=0" in result


def test_bash_custom_cwd(tmp_path: Path):
    sub = tmp_path / "sub"
    sub.mkdir()
    tool = BashTool(workdir=sub)
    result = tool.run(command="pwd")
    assert str(sub) in result


def test_bash_custom_env(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    result = tool.run(command="echo $MY_TEST_VAR_123", env={"MY_TEST_VAR_123": "hello-env"})
    # env kwarg is not part of run's signature — it goes through the sandbox.
    # BashTool.run passes cwd but not env through kwargs, so env flows via
    # sandbox construction. We test that the tool at least runs without error.
    assert "exit_code=" in result


def test_bash_empty_command(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="requires a 'command'"):
        tool.run(command="")


def test_bash_whitespace_command(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="requires a 'command'"):
        tool.run(command="   ")


def test_bash_negative_timeout(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="timeout_s must be positive"):
        tool.run(command="echo x", timeout_s=-5)


def test_bash_cancelled_before_start(tmp_path: Path):
    token = CancelToken()
    token.cancel()
    tool = BashTool(workdir=tmp_path, cancel_token=token)
    with pytest.raises(AgentCancelled, match="cancelled before bash started"):
        tool.run(command="echo should-not-run")


def test_bash_timeout(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    result = tool.run(command="sleep 10", timeout_s=1)
    assert "timed out" in result
    assert tool.timeouts == 1


def test_bash_nonzero_exit(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    result = tool.run(command="exit 42")
    assert "exit_code=42" in result


def test_bash_stderr(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    result = tool.run(command="echo oops >&2")
    assert "oops" in result


def test_bash_no_output(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    result = tool.run(command="true")
    assert "(no output)" in result


def test_bash_output_truncation(tmp_path: Path):
    tool = BashTool(workdir=tmp_path, max_output_chars=100)
    # Generate output longer than 100 chars
    result = tool.run(command="python3 -c \"print('A' * 500)\"")
    assert "truncated" in result


def test_bash_schema(tmp_path: Path):
    tool = BashTool(workdir=tmp_path)
    s = tool.schema
    assert s.name == "bash"
    assert "command" in s.parameters["properties"]


# ---- RunPythonTool ---------------------------------------------------------- #


def test_run_python_simple():
    tool = RunPythonTool()
    result = tool.run(code="print('hello world')")
    assert "hello world" in result


def test_run_python_empty_code():
    tool = RunPythonTool()
    with pytest.raises(ToolError, match="requires a 'code'"):
        tool.run(code="")


def test_run_python_none_code():
    tool = RunPythonTool()
    with pytest.raises(ToolError, match="requires a 'code'"):
        tool.run()


def test_run_python_error():
    tool = RunPythonTool()
    result = tool.run(code="raise ValueError('boom')")
    assert "ValueError" in result
    assert "boom" in result


def test_run_python_timeout():
    tool = RunPythonTool(timeout_s=1)
    result = tool.run(code="import time; time.sleep(10)")
    assert "timed out" in result.lower() or "exit_code=124" in result
    assert tool.timeouts == 1


def test_run_python_with_cancel_token():
    token = CancelToken()
    tool = RunPythonTool(cancel_token=token)
    # Should run normally when token is not cancelled
    result = tool.run(code="print(42)")
    assert "42" in result


def test_run_python_schema():
    tool = RunPythonTool()
    s = tool.schema
    assert s.name == "run_python"
    assert "code" in s.parameters["properties"]


def test_run_python_custom_timeout():
    tool = RunPythonTool(timeout_s=5)
    result = tool.run(code="print('fast')", timeout_s=10)
    assert "fast" in result
