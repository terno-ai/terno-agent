"""Tests for the persistent Python REPL tool."""

from __future__ import annotations

import pytest

from terno_agent.core.cancel import CancelToken
from terno_agent.core.exceptions import AgentCancelled, ToolError
from terno_agent.tools.python_repl import PythonReplTool, _format


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_schema():
    tool = PythonReplTool()
    s = tool.schema
    assert s.name == "python_repl"
    assert "code" in s.parameters["properties"]
    assert "restart" in s.parameters["properties"]
    assert "timeout_s" in s.parameters["properties"]


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------


def test_variable_persists_across_calls(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="x = 42")
        result = tool.run(code="print(x)")
        assert "42" in result
    finally:
        tool.close()


def test_import_persists(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="import math")
        result = tool.run(code="print(math.pi)")
        assert "3.14" in result
    finally:
        tool.close()


def test_function_definition_persists(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="def greet(name): return f'Hello, {name}!'")
        result = tool.run(code="print(greet('World'))")
        assert "Hello, World!" in result
    finally:
        tool.close()


def test_data_accumulation(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="data = []")
        tool.run(code="data.append(1)")
        tool.run(code="data.append(2)")
        result = tool.run(code="print(data)")
        assert "[1, 2]" in result
    finally:
        tool.close()


# ---------------------------------------------------------------------------
# Basic execution
# ---------------------------------------------------------------------------


def test_simple_print(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        result = tool.run(code="print('hello')")
        assert "hello" in result
        assert "exit_code=0" in result
    finally:
        tool.close()


def test_error_output(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        result = tool.run(code="1/0")
        assert "ZeroDivisionError" in result
        assert "exit_code=1" in result
    finally:
        tool.close()


def test_error_does_not_kill_session(tmp_path):
    """An error in one call shouldn't break subsequent calls."""
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="1/0")
        result = tool.run(code="print('still alive')")
        assert "still alive" in result
        assert "exit_code=0" in result
    finally:
        tool.close()


def test_no_output(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        result = tool.run(code="x = 1 + 1")
        assert "exit_code=0" in result
    finally:
        tool.close()


def test_multiline_code(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        code = "for i in range(3):\n    print(i)"
        result = tool.run(code=code)
        assert "0" in result
        assert "1" in result
        assert "2" in result
    finally:
        tool.close()


# ---------------------------------------------------------------------------
# Restart
# ---------------------------------------------------------------------------


def test_restart_clears_state(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="x = 42")
        result = tool.run(code="print(x)", restart=True)
        assert "NameError" in result
    finally:
        tool.close()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_empty_code_raises(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="requires"):
        tool.run(code="")


def test_negative_timeout_raises(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="positive"):
        tool.run(code="print(1)", timeout_s=-1)


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


def test_cancel_token_before_start(tmp_path):
    token = CancelToken()
    token.cancel()
    tool = PythonReplTool(workdir=tmp_path, cancel_token=token)
    with pytest.raises(AgentCancelled):
        tool.run(code="print(1)")


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


def test_timeout_kills_and_recovers(tmp_path):
    tool = PythonReplTool(workdir=tmp_path, timeout_s=2)
    try:
        result = tool.run(code="import time; time.sleep(10)", timeout_s=1)
        assert "timed out" in result.lower()
        # REPL should restart and work after timeout
        result2 = tool.run(code="print('recovered')")
        assert "recovered" in result2
    finally:
        tool.close()


# ---------------------------------------------------------------------------
# Close
# ---------------------------------------------------------------------------


def test_close_idempotent(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    tool.run(code="print(1)")
    tool.close()
    tool.close()  # should not raise


def test_close_before_any_run(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    tool.close()  # no-op


# ---------------------------------------------------------------------------
# _format helper
# ---------------------------------------------------------------------------


def test_format_success():
    result = {"stdout": "hello\n", "stderr": "", "exit_code": 0, "timed_out": False}
    out = _format(result, 1000)
    assert "exit_code=0" in out
    assert "hello" in out


def test_format_error():
    result = {"stdout": "", "stderr": "boom", "exit_code": 1, "timed_out": False}
    out = _format(result, 1000)
    assert "exit_code=1" in out
    assert "boom" in out


def test_format_truncation():
    result = {"stdout": "x" * 200, "stderr": "", "exit_code": 0, "timed_out": False}
    out = _format(result, 50)
    assert "truncated" in out


def test_format_no_output():
    result = {"stdout": "", "stderr": "", "exit_code": 0, "timed_out": False}
    out = _format(result, 1000)
    assert "no output" in out


def test_format_timed_out():
    result = {"stdout": "", "stderr": "timeout", "exit_code": 1, "timed_out": True}
    out = _format(result, 1000)
    assert "timed_out=True" in out


# ---------------------------------------------------------------------------
# Named sessions
# ---------------------------------------------------------------------------


def test_named_sessions_independent(tmp_path):
    """Different sessions maintain independent state."""
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="x = 'alpha'", session="a")
        tool.run(code="x = 'beta'", session="b")
        result_a = tool.run(code="print(x)", session="a")
        result_b = tool.run(code="print(x)", session="b")
        assert "alpha" in result_a
        assert "beta" in result_b
    finally:
        tool.close()


def test_named_session_label_in_output(tmp_path):
    """Non-default sessions show session name in output."""
    tool = PythonReplTool(workdir=tmp_path)
    try:
        result = tool.run(code="print('hi')", session="data")
        assert "[session=data]" in result
    finally:
        tool.close()


def test_default_session_no_label(tmp_path):
    """Default session does not show session label."""
    tool = PythonReplTool(workdir=tmp_path)
    try:
        result = tool.run(code="print('hi')")
        assert "[session=" not in result
    finally:
        tool.close()


def test_parallel_sessions(tmp_path):
    """Sessions can run in parallel threads."""
    import concurrent.futures
    tool = PythonReplTool(workdir=tmp_path)
    try:
        def work(name, value):
            tool.run(code=f"x = {value}", session=name)
            result = tool.run(code="print(x)", session=name)
            return result

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(work, f"s{i}", i * 10): i
                for i in range(3)
            }
            results = {}
            for f in concurrent.futures.as_completed(futures):
                i = futures[f]
                results[i] = f.result()

        assert "0" in results[0]
        assert "10" in results[1]
        assert "20" in results[2]
    finally:
        tool.close()


def test_restart_named_session(tmp_path):
    """Restarting one session doesn't affect others."""
    tool = PythonReplTool(workdir=tmp_path)
    try:
        tool.run(code="x = 1", session="keep")
        tool.run(code="x = 2", session="reset")
        tool.run(code="print('gone')", session="reset", restart=True)
        result_keep = tool.run(code="print(x)", session="keep")
        assert "1" in result_keep
    finally:
        tool.close()


def test_list_sessions(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    try:
        assert tool.list_sessions() == []
        tool.run(code="x=1", session="a")
        tool.run(code="x=2", session="b")
        active = tool.list_sessions()
        assert "a" in active
        assert "b" in active
    finally:
        tool.close()


def test_close_all_sessions(tmp_path):
    tool = PythonReplTool(workdir=tmp_path)
    tool.run(code="x=1", session="s1")
    tool.run(code="x=2", session="s2")
    assert len(tool.list_sessions()) == 2
    tool.close()
    assert len(tool.list_sessions()) == 0


def test_schema_has_session_param():
    tool = PythonReplTool()
    s = tool.schema
    assert "session" in s.parameters["properties"]
