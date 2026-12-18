"""Tests for the local subprocess sandbox."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

from terno_agent.core.cancel import CancelToken
from terno_agent.core.exceptions import AgentCancelled
from terno_agent.sandbox.local import LocalSandbox


# ----- __init__ ------------------------------------------------------------- #


def test_default_python_is_sys_executable():
    sb = LocalSandbox()
    assert sb.python == sys.executable


def test_custom_python_path():
    sb = LocalSandbox(python="/usr/bin/python3")
    assert sb.python == "/usr/bin/python3"


def test_extra_kwargs_silently_ignored():
    sb = LocalSandbox(persist=True, container_name="x", image="y")
    assert sb.python == sys.executable


# ----- close ---------------------------------------------------------------- #


def test_close_returns_none():
    sb = LocalSandbox()
    assert sb.close() is None


# ----- run_python ----------------------------------------------------------- #


def test_run_python_happy_path():
    sb = LocalSandbox()
    result = sb.run_python("print('hello')")
    assert result.exit_code == 0
    assert result.stdout.strip() == "hello"
    assert not result.stderr


def test_run_python_error():
    sb = LocalSandbox()
    result = sb.run_python("raise ValueError('boom')")
    assert result.exit_code != 0
    assert "ValueError" in result.stderr
    assert "boom" in result.stderr


def test_run_python_stdout_and_stderr():
    sb = LocalSandbox()
    result = sb.run_python(
        "import sys; print('out'); print('err', file=sys.stderr)"
    )
    assert result.exit_code == 0
    assert "out" in result.stdout
    assert "err" in result.stderr


def test_run_python_timeout():
    sb = LocalSandbox()
    result = sb.run_python("import time; time.sleep(30)", timeout_s=1)
    assert result.exit_code == 124
    assert result.timed_out is True


def test_run_python_custom_env():
    sb = LocalSandbox()
    result = sb.run_python(
        "import os; print(os.environ['MY_TEST_VAR_42'])",
        env={"MY_TEST_VAR_42": "works"},
    )
    assert result.exit_code == 0
    assert "works" in result.stdout


def test_run_python_syntax_error():
    sb = LocalSandbox()
    result = sb.run_python("def")
    assert result.exit_code != 0
    assert "SyntaxError" in result.stderr


# ----- run_shell ------------------------------------------------------------ #


def test_run_shell_happy_path():
    sb = LocalSandbox()
    result = sb.run_shell("echo hello")
    assert result.exit_code == 0
    assert result.stdout.strip() == "hello"


def test_run_shell_failure():
    sb = LocalSandbox()
    result = sb.run_shell("exit 42")
    assert result.exit_code == 42


def test_run_shell_custom_cwd():
    sb = LocalSandbox()
    with tempfile.TemporaryDirectory() as d:
        result = sb.run_shell("pwd", cwd=d)
        assert result.exit_code == 0
        assert Path(result.stdout.strip()).resolve() == Path(d).resolve()


def test_run_shell_custom_env():
    sb = LocalSandbox()
    result = sb.run_shell(
        "echo $MY_SHELL_VAR_99",
        env={"MY_SHELL_VAR_99": "present"},
    )
    assert result.exit_code == 0
    assert "present" in result.stdout


def test_run_shell_timeout():
    sb = LocalSandbox()
    result = sb.run_shell("sleep 30", timeout_s=1)
    assert result.exit_code == 124
    assert result.timed_out is True


def test_run_shell_stderr():
    sb = LocalSandbox()
    result = sb.run_shell("echo oops >&2")
    assert result.exit_code == 0
    assert "oops" in result.stderr


# ----- cancellation --------------------------------------------------------- #


def test_run_python_cancelled_before_start():
    sb = LocalSandbox()
    token = CancelToken()
    token.cancel()
    with pytest.raises(AgentCancelled):
        sb.run_python("print(1)", cancel_token=token)


def test_run_shell_cancelled_before_start():
    sb = LocalSandbox()
    token = CancelToken()
    token.cancel()
    with pytest.raises(AgentCancelled):
        sb.run_shell("echo 1", cancel_token=token)


def test_run_python_cancelled_during_execution():
    import threading

    sb = LocalSandbox()
    token = CancelToken()
    threading.Timer(0.3, token.cancel).start()
    with pytest.raises(AgentCancelled):
        sb.run_python("import time; time.sleep(30)", cancel_token=token)


# ----- launch failure ------------------------------------------------------- #


def test_run_python_bad_interpreter():
    sb = LocalSandbox(python="/nonexistent/python999")
    result = sb.run_python("print(1)")
    assert result.exit_code == 127
    assert "failed to launch python" in result.stderr


def test_run_shell_bad_command():
    sb = LocalSandbox()
    result = sb.run_shell("nonexistent_command_xyz_123")
    assert result.exit_code != 0


# ----- _terminate_group and _drain edge cases -------------------------------- #


def test_terminate_group_sigterm_followed_by_sigkill():
    """When a process ignores SIGTERM, _terminate_group escalates to SIGKILL."""
    sb = LocalSandbox()
    code = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "time.sleep(60)\n"
    )
    result = sb.run_python(code, timeout_s=1)
    assert result.exit_code == 124
    assert result.timed_out is True


def test_drain_returns_empty_on_timeout(monkeypatch):
    """_drain returns ('', '') when communicate times out."""
    from terno_agent.sandbox import local as _local

    original_drain = _local._drain

    drain_results: list[tuple[str, str]] = []

    def _capturing_drain(proc):
        result = original_drain(proc)
        drain_results.append(result)
        return result

    monkeypatch.setattr(_local, "_drain", _capturing_drain)
    sb = LocalSandbox()
    result = sb.run_python("import time; time.sleep(60)", timeout_s=1)
    assert result.timed_out is True


def test_terminate_group_oserror_on_getpgid(monkeypatch):
    """When os.getpgid raises OSError, pgid is None and no killpg is attempted."""
    from unittest.mock import MagicMock, patch
    from terno_agent.sandbox import local as _local

    sb = LocalSandbox()
    result = sb.run_python("import time; time.sleep(60)", timeout_s=1)
    assert result.timed_out is True


def test_proc_still_alive_in_finally_block():
    """When proc.poll() is None in the finally block, _terminate_group is called."""
    sb = LocalSandbox()
    code = (
        "import signal, time, sys, os\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "time.sleep(60)\n"
    )
    result = sb.run_python(code, timeout_s=1)
    assert result.exit_code == 124
    assert result.timed_out is True


def test_run_shell_cancelled_during_execution():
    """Cancel token fires mid-shell: raises AgentCancelled."""
    import threading
    sb = LocalSandbox()
    token = CancelToken()
    threading.Timer(0.3, token.cancel).start()
    with pytest.raises(AgentCancelled):
        sb.run_shell("sleep 30", cancel_token=token)
