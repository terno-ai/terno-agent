"""Tests for terno_agent.tools.monitor — MonitorTool."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from terno_agent.core.cancel import CancelToken
from terno_agent.core.exceptions import AgentCancelled, ToolError
from terno_agent.tools.monitor import (
    MonitorTool,
    _append_line,
    _compile_regex,
    _format_output,
    _OutputReader,
    _terminate_group,
    _MAX_OUTPUT_BYTES,
)


# ---------------------------------------------------------------------------
# schema property (line 57)
# ---------------------------------------------------------------------------

def test_schema_name_and_required():
    tool = MonitorTool(workdir=Path("/tmp"))
    s = tool.schema
    assert s.name == "monitor"
    assert "command" in s.parameters["required"]
    assert "until_regex" in s.parameters["properties"]
    assert "timeout_s" in s.parameters["properties"]
    assert "max_lines" in s.parameters["properties"]


# ---------------------------------------------------------------------------
# run() — validation (lines 110-114, 118-119, 123-124)
# ---------------------------------------------------------------------------

def test_empty_command_raises():
    tool = MonitorTool(workdir=Path("/tmp"))
    with pytest.raises(ToolError, match="requires a 'command'"):
        tool.run(command="")


def test_whitespace_only_command_raises():
    tool = MonitorTool(workdir=Path("/tmp"))
    with pytest.raises(ToolError, match="requires a 'command'"):
        tool.run(command="   ")


def test_negative_timeout_raises():
    tool = MonitorTool(workdir=Path("/tmp"))
    with pytest.raises(ToolError, match="timeout_s must be positive"):
        tool.run(command="echo hi", timeout_s=-1)


def test_zero_timeout_uses_default(tmp_path):
    """timeout_s=0 is falsy, so the `or` picks the default timeout."""
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    result = tool.run(command="echo hi", timeout_s=0)
    assert "status=exited" in result


def test_negative_max_lines_raises():
    tool = MonitorTool(workdir=Path("/tmp"))
    with pytest.raises(ToolError, match="max_lines must be positive"):
        tool.run(command="echo hi", max_lines=-5)


def test_zero_max_lines_uses_default(tmp_path):
    """max_lines=0 is falsy, so the `or` picks _DEFAULT_MAX_LINES."""
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    result = tool.run(command="echo hi", max_lines=0)
    assert "status=exited" in result


def test_cancelled_before_start():
    token = CancelToken()
    token.cancel()
    tool = MonitorTool(workdir=Path("/tmp"), cancel_token=token)
    with pytest.raises(AgentCancelled, match="cancelled before monitor"):
        tool.run(command="echo hi")


def test_spawn_oserror_raises_tool_error(tmp_path):
    tool = MonitorTool(workdir=tmp_path)
    with patch("terno_agent.tools.monitor._spawn", side_effect=OSError("no shell")):
        with pytest.raises(ToolError, match="Failed to launch shell"):
            tool.run(command="echo hi")


# ---------------------------------------------------------------------------
# run() — happy paths (lines 139-140, 163, 166, 168, 179, 182)
# ---------------------------------------------------------------------------

def test_run_exited_simple(tmp_path):
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    result = tool.run(command="echo hello world")
    assert "status=exited" in result
    assert "exit_code=0" in result
    assert "hello world" in result


def test_run_matched(tmp_path):
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    result = tool.run(
        command="printf 'line1\nready\nline3\n'",
        until_regex="ready",
    )
    assert "status=matched" in result
    assert "matched_line='ready'" in result


def test_run_timeout(tmp_path):
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=1)
    result = tool.run(command="sleep 30", timeout_s=1)
    assert "status=timeout" in result


def test_run_cancel_during_monitoring(tmp_path):
    token = CancelToken()
    tool = MonitorTool(workdir=tmp_path, cancel_token=token, default_timeout_s=10)

    def _cancel_later():
        time.sleep(0.3)
        token.cancel()

    import threading
    t = threading.Thread(target=_cancel_later, daemon=True)
    t.start()
    with pytest.raises(AgentCancelled, match="monitor cancelled"):
        tool.run(command="sleep 30")
    t.join(timeout=2)


def test_run_exited_multiline_no_trailing_newline(tmp_path):
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    result = tool.run(command="printf 'a\nb\nc'")
    assert "status=exited" in result
    assert "a" in result
    assert "b" in result
    assert "c" in result


def test_run_max_lines_caps_output(tmp_path):
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    cmd = "for i in $(seq 1 20); do echo line$i; done"
    result = tool.run(command=cmd, max_lines=5)
    assert "status=exited" in result
    lines = result.split("\n")
    output_lines = [l for l in lines[1:] if l.startswith("line")]
    assert len(output_lines) <= 5
    assert "line20" in result


def test_run_nonzero_exit(tmp_path):
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    result = tool.run(command="exit 42")
    assert "status=exited" in result
    assert "exit_code=42" in result


def test_run_stderr_captured(tmp_path):
    tool = MonitorTool(workdir=tmp_path, default_timeout_s=5)
    result = tool.run(command="echo err_msg >&2")
    assert "err_msg" in result


# ---------------------------------------------------------------------------
# _compile_regex (lines around 192-198)
# ---------------------------------------------------------------------------

def test_compile_regex_none():
    assert _compile_regex(None) is None


def test_compile_regex_empty():
    assert _compile_regex("") is None


def test_compile_regex_valid():
    pat = _compile_regex(r"foo\d+")
    assert pat is not None
    assert pat.search("foo42")


def test_compile_regex_invalid():
    with pytest.raises(ToolError, match="invalid until_regex"):
        _compile_regex("[invalid")


# ---------------------------------------------------------------------------
# _append_line (lines 201-204)
# ---------------------------------------------------------------------------

def test_append_line_under_max():
    buf: list[str] = ["a", "b"]
    _append_line(buf, "c", 5)
    assert buf == ["a", "b", "c"]


def test_append_line_exceeds_max():
    buf: list[str] = ["a", "b", "c"]
    _append_line(buf, "d", 3)
    assert buf == ["b", "c", "d"]


def test_append_line_max_one():
    buf: list[str] = ["old"]
    _append_line(buf, "new", 1)
    assert buf == ["new"]


# ---------------------------------------------------------------------------
# _format_output (lines 352-374, including 368-369 truncation)
# ---------------------------------------------------------------------------

def test_format_output_exited():
    result = _format_output(outcome="exited", exit_code=0, matched_line=None, lines=["hi"])
    assert "status=exited" in result
    assert "exit_code=0" in result
    assert "hi" in result


def test_format_output_matched():
    result = _format_output(outcome="matched", exit_code=None, matched_line="ready", lines=["ready"])
    assert "status=matched" in result
    assert "matched_line='ready'" in result


def test_format_output_timeout():
    result = _format_output(outcome="timeout", exit_code=None, matched_line=None, lines=[])
    assert "status=timeout" in result
    assert "(no output)" in result


def test_format_output_no_lines():
    result = _format_output(outcome="exited", exit_code=0, matched_line=None, lines=[])
    assert "(no output)" in result


def test_format_output_truncation():
    big_line = "x" * (_MAX_OUTPUT_BYTES + 1000)
    result = _format_output(outcome="exited", exit_code=0, matched_line=None, lines=[big_line])
    assert "truncated" in result


# ---------------------------------------------------------------------------
# _terminate_group (lines 301-325 on POSIX)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
def test_terminate_group_normal(tmp_path):
    proc = subprocess.Popen(
        ["sleep", "60"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    _terminate_group(proc)
    assert proc.poll() is not None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
def test_terminate_group_already_dead(tmp_path):
    proc = subprocess.Popen(
        ["true"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    proc.wait()
    _terminate_group(proc)
    assert proc.poll() is not None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
def test_terminate_group_sigterm_timeout_then_sigkill():
    """When SIGTERM doesn't kill the process and wait() raises TimeoutExpired,
    _terminate_group should proceed to SIGKILL."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 99999
    mock_proc.poll.return_value = None

    mock_proc.wait.side_effect = subprocess.TimeoutExpired("sleep", 0.5)

    with patch("os.getpgid", return_value=99999), \
         patch("os.killpg") as mock_killpg:
        _terminate_group(mock_proc)
        calls = [c.args for c in mock_killpg.call_args_list]
        assert (99999, signal.SIGTERM) in calls
        assert (99999, signal.SIGKILL) in calls


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
def test_terminate_group_getpgid_fails():
    """When os.getpgid raises OSError, pgid is None, so killpg is never called."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 99999
    mock_proc.poll.return_value = None
    mock_proc.wait.side_effect = subprocess.TimeoutExpired("sleep", 0.5)

    with patch("os.getpgid", side_effect=OSError("no such process")), \
         patch("os.killpg") as mock_killpg:
        _terminate_group(mock_proc)
        mock_killpg.assert_not_called()


# ---------------------------------------------------------------------------
# _OutputReader on POSIX (lines 252, 272-275, 290-293)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
def test_output_reader_posix_read_chunk_and_drain(tmp_path):
    proc = subprocess.Popen(
        ["printf", "hello\\nworld\\n"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    reader = _OutputReader(proc.stdout)
    proc.wait()
    time.sleep(0.1)
    chunks = []
    for _ in range(50):
        c = reader.read_chunk()
        if c:
            chunks.append(c)
        else:
            remaining = reader.drain()
            if remaining:
                chunks.append(remaining)
            break
        time.sleep(0.02)
    combined = "".join(chunks)
    assert "hello" in combined
    assert "world" in combined


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
def test_output_reader_posix_read_chunk_returns_none_when_empty(tmp_path):
    """read_chunk returns None when nothing available (BlockingIOError)."""
    proc = subprocess.Popen(
        ["sleep", "10"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    reader = _OutputReader(proc.stdout)
    result = reader.read_chunk()
    assert result is None or result == ""
    proc.kill()
    proc.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
def test_output_reader_posix_drain_oserror():
    """drain() catches OSError and returns empty string."""
    mock_stream = MagicMock()
    mock_stream.fileno.return_value = 999

    with patch("terno_agent.tools.monitor._set_nonblocking"):
        reader = _OutputReader(mock_stream)

    mock_stream.read.side_effect = OSError("bad fd")
    assert reader.drain() == ""


# ---------------------------------------------------------------------------
# _OutputReader on Windows simulation (lines 248-250, 258-264, 268-271,
# 280-289)
# ---------------------------------------------------------------------------

def test_output_reader_windows_read_chunk_and_drain():
    """Test Windows path of _OutputReader by forcing _IS_WINDOWS=True."""
    import io
    stream = io.StringIO("line1\nline2\n")

    with patch("terno_agent.tools.monitor._IS_WINDOWS", True):
        reader = _OutputReader(stream)
        time.sleep(0.2)

        chunks = []
        for _ in range(20):
            c = reader.read_chunk()
            if c is None:
                break
            chunks.append(c)
            time.sleep(0.02)

        remaining = reader.drain()
        combined = "".join(chunks) + remaining
        assert "line1" in combined
        assert "line2" in combined


def test_output_reader_windows_read_chunk_empty():
    """read_chunk returns None when queue is empty (Windows path)."""
    import io
    stream = io.StringIO("")

    with patch("terno_agent.tools.monitor._IS_WINDOWS", True):
        reader = _OutputReader(stream)
        time.sleep(0.1)
        result = reader.read_chunk()
        assert result is None


def test_output_reader_windows_pump_oserror():
    """_pump catches OSError and puts None sentinel."""
    mock_stream = MagicMock()
    mock_stream.readline.side_effect = OSError("broken pipe")

    with patch("terno_agent.tools.monitor._IS_WINDOWS", True):
        reader = _OutputReader(mock_stream)
        time.sleep(0.2)
        result = reader.drain()
        assert result == ""


# ---------------------------------------------------------------------------
# _terminate_group_windows simulation (lines 332-349)
# ---------------------------------------------------------------------------

_FAKE_CTRL_BREAK = 1  # stand-in for signal.CTRL_BREAK_EVENT on non-Windows


def test_terminate_group_windows_graceful_exit():
    """Windows path: proc exits after CTRL_BREAK_EVENT."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 12345
    mock_proc.poll.return_value = None
    mock_proc.wait.return_value = 0

    with patch("terno_agent.tools.monitor._IS_WINDOWS", True), \
         patch.object(signal, "CTRL_BREAK_EVENT", _FAKE_CTRL_BREAK, create=True):
        _terminate_group(mock_proc)
    mock_proc.send_signal.assert_called_once_with(_FAKE_CTRL_BREAK)


def test_terminate_group_windows_taskkill_fallback():
    """Windows path: CTRL_BREAK_EVENT fails to stop process, taskkill used."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 12345
    mock_proc.poll.return_value = None
    mock_proc.wait.side_effect = subprocess.TimeoutExpired("cmd", 0.5)

    with patch("terno_agent.tools.monitor._IS_WINDOWS", True), \
         patch.object(signal, "CTRL_BREAK_EVENT", _FAKE_CTRL_BREAK, create=True), \
         patch("subprocess.run") as mock_run:
        _terminate_group(mock_proc)
    mock_run.assert_called_once()
    args = mock_run.call_args
    assert "taskkill" in args[0][0]


def test_terminate_group_windows_send_signal_oserror():
    """Windows path: send_signal raises OSError — handled gracefully."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 12345
    mock_proc.poll.return_value = None
    mock_proc.send_signal.side_effect = OSError("no such process")
    mock_proc.wait.side_effect = subprocess.TimeoutExpired("cmd", 0.5)

    with patch("terno_agent.tools.monitor._IS_WINDOWS", True), \
         patch.object(signal, "CTRL_BREAK_EVENT", _FAKE_CTRL_BREAK, create=True), \
         patch("subprocess.run"):
        _terminate_group(mock_proc)
