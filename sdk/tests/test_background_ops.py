"""Tests for background/_sandbox_ops.py — task lifecycle, helpers, and log."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.background import _sandbox_ops as ops


# ----- _write_atomic / _read_int / _read_pid -------------------------------- #


def test_write_atomic_creates_file(tmp_path):
    p = str(tmp_path / "out.txt")
    ops._write_atomic(p, "hello")
    assert Path(p).read_text() == "hello"
    assert not Path(p + ".tmp").exists()


def test_read_int_missing():
    assert ops._read_int("/nonexistent/file") is None


def test_read_int_valid(tmp_path):
    p = tmp_path / "num"
    p.write_text("42")
    assert ops._read_int(str(p)) == 42


def test_read_int_invalid(tmp_path):
    p = tmp_path / "bad"
    p.write_text("abc")
    assert ops._read_int(str(p)) is None


def test_read_pid_valid(tmp_path):
    p = tmp_path / "pid"
    p.write_text("1234")
    assert ops._read_pid(str(tmp_path)) == 1234


def test_read_pid_too_low(tmp_path):
    p = tmp_path / "pid"
    p.write_text("1")
    assert ops._read_pid(str(tmp_path)) is None


def test_read_pid_missing(tmp_path):
    assert ops._read_pid(str(tmp_path)) is None


# ----- _ended_at ------------------------------------------------------------- #


def test_ended_at_returns_mtime(tmp_path):
    p = tmp_path / "marker"
    p.write_text("1")
    result = ops._ended_at(str(tmp_path), "marker")
    assert isinstance(result, float)
    assert result > 0


def test_ended_at_missing():
    assert ops._ended_at("/nonexistent", "nope") is None


# ----- _command --------------------------------------------------------------- #


def test_command_python(tmp_path):
    argv = ops._command(str(tmp_path), "python", "print(1)")
    assert argv[0] == sys.executable
    assert argv[-1].endswith("script.py")
    assert Path(argv[-1]).read_text() == "print(1)"


def test_command_shell(tmp_path):
    argv = ops._command(str(tmp_path), "shell", "echo hi")
    if os.name == "nt":
        assert "cmd" in str(argv)
    else:
        assert argv == ["/bin/sh", "-c", "echo hi"]


def test_command_unknown_kind(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        ops._command(str(tmp_path), "ruby", "puts 1")


# ----- _keep_tail ------------------------------------------------------------- #


def test_keep_tail_trims(tmp_path):
    p = tmp_path / "log"
    p.write_bytes(b"A" * 100 + b"B" * 50)
    ops._keep_tail(str(p), 50)
    content = p.read_bytes()
    assert len(content) == 50
    assert content == b"B" * 50
    assert (tmp_path / "log.trimmed").exists()


# ----- _was_trimmed ---------------------------------------------------------- #


def test_was_trimmed_false(tmp_path):
    assert ops._was_trimmed(str(tmp_path)) is False


def test_was_trimmed_true(tmp_path):
    (tmp_path / "output.log.trimmed").touch()
    assert ops._was_trimmed(str(tmp_path)) is True


# ----- _prepare_root --------------------------------------------------------- #


def test_prepare_root_creates_dir(tmp_path):
    root = str(tmp_path / "bg")
    result = ops._prepare_root(root)
    assert os.path.isdir(result)
    assert result == root


def test_prepare_root_default_name(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setattr("tempfile.gettempdir", lambda: td)
        result = ops._prepare_root("")
        assert ops.DEFAULT_ROOT_NAME in result
        assert os.path.isdir(result)


# ----- _own_source ------------------------------------------------------------ #


def test_own_source_reads_file():
    source = ops._own_source()
    assert "MARKER" in source
    assert "dispatch" in source


def test_own_source_from_global(monkeypatch):
    monkeypatch.setitem(ops.__dict__, "__terno_source__", "fake source")
    assert ops._own_source() == "fake source"


# ----- prepare ---------------------------------------------------------------- #


def test_prepare_creates_task_dir(tmp_path):
    root = str(tmp_path / "bg")
    os.makedirs(root)
    result = ops.prepare(root=root, name="task1")
    handle = result["handle"]
    assert os.path.isdir(handle)
    assert os.path.exists(os.path.join(handle, ops.PREPARED_FILE))


# ----- dispatch --------------------------------------------------------------- #


def test_dispatch_prints_marker(tmp_path, capsys):
    root = str(tmp_path / "bg")
    os.makedirs(root)
    ops.dispatch("prepare", json.dumps({"root": root, "name": "d1"}))
    captured = capsys.readouterr()
    assert captured.out.startswith(ops.MARKER)
    reply = json.loads(captured.out[len(ops.MARKER):])
    assert "handle" in reply


# ----- poll ------------------------------------------------------------------ #


def test_poll_timed_out(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.TIMED_OUT_FILE)).write_text("1")
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert result["timed_out"] is True


def test_poll_stopped_no_pid(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.STOPPED_FILE)).write_text("1")
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert result["stopped"] is True


def test_poll_no_pid_no_prepared(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert "missing" in result.get("error", "")


def test_poll_no_pid_prepared_recently(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.PREPARED_FILE)).write_text("1")
    result = ops.poll(handle=task_dir)
    assert result["running"] is True


def test_poll_no_pid_prepared_expired(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    prep = os.path.join(task_dir, ops.PREPARED_FILE)
    Path(prep).write_text("1")
    old_time = time.time() - ops.START_GRACE_S - 100
    os.utime(prep, (old_time, old_time))
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert "not finish starting" in result.get("error", "")


def test_poll_finished_with_exit_code(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.EXIT_FILE)).write_text("0")
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert result["exit_code"] == 0


def test_poll_finished_no_exit_code_dead_process(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.PID_FILE)).write_text("999999")
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: False)
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert "without an exit code" in result.get("error", "")


def test_poll_running_alive_process(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.PID_FILE)).write_text("12345")
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: True)
    result = ops.poll(handle=task_dir)
    assert result["running"] is True


def test_poll_stopped_with_exit_code(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.PID_FILE)).write_text("12345")
    Path(os.path.join(task_dir, ops.STOPPED_FILE)).write_text("1")
    Path(os.path.join(task_dir, ops.EXIT_FILE)).write_text("1")
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: False)
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert result["stopped"] is True
    assert result["exit_code"] == 1


# ----- poll_many ------------------------------------------------------------- #


def test_poll_many_multiple(tmp_path):
    d1 = str(tmp_path / "t1")
    d2 = str(tmp_path / "t2")
    os.makedirs(d1)
    os.makedirs(d2)
    Path(os.path.join(d1, ops.EXIT_FILE)).write_text("0")
    Path(os.path.join(d2, ops.TIMED_OUT_FILE)).write_text("1")
    result = ops.poll_many(handles=[d1, d2])
    states = result["states"]
    assert d1 in states
    assert d2 in states
    assert states[d1]["exit_code"] == 0
    assert states[d2]["timed_out"] is True


def test_poll_many_oserror_skipped(tmp_path, monkeypatch):
    d1 = str(tmp_path / "t1")
    d2 = str(tmp_path / "t2")
    os.makedirs(d1)
    os.makedirs(d2)
    Path(os.path.join(d1, ops.EXIT_FILE)).write_text("0")
    original_poll = ops.poll

    def _flaky_poll(*, handle):
        if handle == d2:
            raise OSError("disk error")
        return original_poll(handle=handle)

    monkeypatch.setattr(ops, "poll", _flaky_poll)
    result = ops.poll_many(handles=[d1, d2])
    states = result["states"]
    assert d1 in states
    assert d2 not in states


# ----- read_output ----------------------------------------------------------- #


def test_read_output_no_log(tmp_path):
    result = ops.read_output(handle=str(tmp_path), max_chars=100)
    assert result["output"] == ""
    assert result["truncated"] is False


def test_read_output_small_log(tmp_path):
    (tmp_path / ops.LOG_FILE).write_text("hello world")
    result = ops.read_output(handle=str(tmp_path), max_chars=100)
    assert result["output"] == "hello world"
    assert result["truncated"] is False


def test_read_output_truncated_by_max_chars(tmp_path):
    (tmp_path / ops.LOG_FILE).write_text("A" * 200)
    result = ops.read_output(handle=str(tmp_path), max_chars=50)
    assert len(result["output"]) == 50
    assert result["truncated"] is True


def test_read_output_trimmed_flag(tmp_path):
    (tmp_path / ops.LOG_FILE).write_text("data")
    (tmp_path / (ops.LOG_FILE + ".trimmed")).touch()
    result = ops.read_output(handle=str(tmp_path), max_chars=100)
    assert result["truncated"] is True


# ----- stop ------------------------------------------------------------------ #


def test_stop_already_exited(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.EXIT_FILE)).write_text("0")
    result = ops.stop(handle=task_dir)
    assert result == {}


def test_stop_no_pid_marks_stopped(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    result = ops.stop(handle=task_dir)
    assert result == {}
    assert os.path.exists(os.path.join(task_dir, ops.STOPPED_FILE))


def test_stop_dead_wrapper(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.PID_FILE)).write_text("999999")
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: False)
    result = ops.stop(handle=task_dir)
    assert result == {}


# ----- start ----------------------------------------------------------------- #


def test_start_already_stopped(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.STOPPED_FILE)).write_text("1")
    result = ops.start(
        handle=task_dir, kind="shell", payload="echo hi",
        cwd=str(tmp_path), max_log_bytes=4096, max_runtime_s=10,
    )
    assert result["started"] is False


# ----- _Log ------------------------------------------------------------------ #


def test_log_note(tmp_path):
    log = ops._Log(str(tmp_path / "log"), max_bytes=10000)
    log.note("hello")
    content = (tmp_path / "log").read_text()
    assert "hello\n" in content


def test_log_copy_from(tmp_path):
    import io
    log = ops._Log(str(tmp_path / "log"), max_bytes=10000)
    stream = io.BytesIO(b"chunk1chunk2")
    stream.read1 = lambda n: stream.read(n)
    log.copy_from(stream)
    content = (tmp_path / "log").read_bytes()
    assert b"chunk1chunk2" in content


def test_log_exceeds_max_triggers_keep_tail(tmp_path):
    log = ops._Log(str(tmp_path / "log"), max_bytes=50)
    log.note("A" * 100)
    assert (tmp_path / "log").exists()


def test_log_write_error_marks_failed(tmp_path):
    log_path = str(tmp_path / "nodir" / "log")
    log = ops._Log(log_path, max_bytes=10000)
    log._write(b"data")
    assert log.failed is True


def test_log_write_skips_after_failed(tmp_path):
    log = ops._Log(str(tmp_path / "log"), max_bytes=10000)
    log.failed = True
    log._write(b"data")
    assert not (tmp_path / "log").exists()


# ----- _prune ---------------------------------------------------------------- #


def test_prune_removes_old_finished(tmp_path):
    task_dir = tmp_path / "old_task"
    task_dir.mkdir()
    (task_dir / ops.EXIT_FILE).write_text("0")
    old_time = time.time() - ops.RETENTION_S - 100
    os.utime(str(task_dir), (old_time, old_time))
    ops._prune(str(tmp_path))
    assert not task_dir.exists()


def test_prune_keeps_recent(tmp_path):
    task_dir = tmp_path / "new_task"
    task_dir.mkdir()
    (task_dir / ops.EXIT_FILE).write_text("0")
    ops._prune(str(tmp_path))
    assert task_dir.exists()


# ----- _wrapper_alive -------------------------------------------------------- #


def test_wrapper_alive_dead_process():
    assert ops._wrapper_alive(999999, "/nonexistent") is False


# ----- _proc_info ------------------------------------------------------------- #


def test_proc_info_self():
    info = ops._proc_info(os.getpid())
    if os.path.isdir("/proc"):
        assert info is not None
        state, group, cmdline = info
        assert isinstance(state, str)
        assert isinstance(group, int)
    else:
        assert info is None


def test_proc_info_nonexistent():
    assert ops._proc_info(999999) is None


# ----- _group_members -------------------------------------------------------- #


def test_group_members_current_group():
    group = os.getpgrp()
    members = ops._group_members(group, exclude=-1)
    if os.path.isdir("/proc"):
        assert isinstance(members, list)
        assert os.getpid() in members
    else:
        assert members is None


def test_group_members_exclude_self():
    group = os.getpgrp()
    members = ops._group_members(group, exclude=os.getpid())
    if os.path.isdir("/proc"):
        assert isinstance(members, list)
        assert os.getpid() not in members


# ----- _group_alive / _kill_group -------------------------------------------- #


def test_group_alive_nonexistent():
    assert ops._group_alive(999999) is False


# ----- _read_spec ------------------------------------------------------------- #


def test_read_spec(tmp_path):
    spec = {"argv": ["echo"], "cwd": "/tmp", "max_log_bytes": 1000, "deadline": 0}
    (tmp_path / ops.SPEC_FILE).write_text(json.dumps(spec))
    result = ops._read_spec(str(tmp_path))
    assert result == spec


# ----- _read_exit_code -------------------------------------------------------- #


def test_read_exit_code_present(tmp_path):
    (tmp_path / ops.EXIT_FILE).write_text("42")
    assert ops._read_exit_code(str(tmp_path)) == 42


def test_read_exit_code_missing(tmp_path):
    assert ops._read_exit_code(str(tmp_path)) is None


# ----- start (actual Popen path) -------------------------------------------- #


def test_start_launches_wrapper(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    mock_popen = MagicMock()
    mock_popen.pid = 42
    monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: mock_popen)
    result = ops.start(
        handle=task_dir, kind="shell", payload="echo hi",
        cwd=str(tmp_path), max_log_bytes=4096, max_runtime_s=10,
    )
    assert result["started"] is True
    assert Path(os.path.join(task_dir, ops.PID_FILE)).read_text() == "42"
    assert Path(os.path.join(task_dir, ops.SPEC_FILE)).exists()
    assert Path(os.path.join(task_dir, ops.MODULE_FILE)).exists()


def test_start_uses_cwd_or_getcwd(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    mock_popen = MagicMock()
    mock_popen.pid = 99
    monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: mock_popen)
    result = ops.start(
        handle=task_dir, kind="shell", payload="echo hi",
        cwd="", max_log_bytes=4096, max_runtime_s=10,
    )
    assert result["started"] is True
    spec = json.loads(Path(os.path.join(task_dir, ops.SPEC_FILE)).read_text())
    assert spec["cwd"] == os.getcwd()


# ----- stop (alive wrapper path) -------------------------------------------- #


def test_stop_alive_wrapper_calls_kill_group(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.PID_FILE)).write_text("12345")
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: True)
    killed = []
    monkeypatch.setattr(ops, "_kill_group", lambda pid, grace: killed.append(pid))
    monkeypatch.setattr(ops, "_IS_WINDOWS", False)
    result = ops.stop(handle=task_dir)
    assert result == {}
    assert 12345 in killed
    assert os.path.exists(os.path.join(task_dir, ops.STOPPED_FILE))


def test_stop_no_dir(tmp_path):
    task_dir = str(tmp_path / "nonexistent_task")
    result = ops.stop(handle=task_dir)
    assert result == {}
    assert not os.path.exists(os.path.join(task_dir, ops.STOPPED_FILE))


# ----- wrap ----------------------------------------------------------------- #


def test_wrap_writes_exit_code(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    spec = {"argv": [sys.executable, "-c", "pass"], "cwd": str(tmp_path),
            "max_log_bytes": 4096, "deadline": time.time() + 10}
    Path(os.path.join(task_dir, ops.SPEC_FILE)).write_text(json.dumps(spec))
    monkeypatch.setattr(ops, "_end_leftovers", lambda **kw: 0)
    ops.wrap(task_dir)
    exit_code = int(Path(os.path.join(task_dir, ops.EXIT_FILE)).read_text())
    assert exit_code == 0


def test_wrap_writes_exit_code_on_exception(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    def _boom(td):
        raise RuntimeError("boom")
    monkeypatch.setattr(ops, "_run_work", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        ops.wrap(task_dir)
    exit_code = int(Path(os.path.join(task_dir, ops.EXIT_FILE)).read_text())
    assert exit_code == 1


# ----- _run_work ------------------------------------------------------------- #


def test_run_work_stopped_before_start(tmp_path):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    spec = {"argv": ["echo"], "cwd": str(tmp_path),
            "max_log_bytes": 4096, "deadline": time.time() + 10}
    Path(os.path.join(task_dir, ops.SPEC_FILE)).write_text(json.dumps(spec))
    Path(os.path.join(task_dir, ops.STOPPED_FILE)).write_text("1")
    result = ops._run_work(task_dir)
    assert result == 1
    log_content = Path(os.path.join(task_dir, ops.LOG_FILE)).read_text()
    assert "stopped before" in log_content


def test_run_work_missing_cwd(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    missing_dir = str(tmp_path / "gone")
    spec = {"argv": [sys.executable, "-c", "pass"], "cwd": missing_dir,
            "max_log_bytes": 4096, "deadline": time.time() + 10}
    Path(os.path.join(task_dir, ops.SPEC_FILE)).write_text(json.dumps(spec))
    monkeypatch.setattr(ops, "_end_leftovers", lambda **kw: 0)
    result = ops._run_work(task_dir)
    assert result == 0
    log_content = Path(os.path.join(task_dir, ops.LOG_FILE)).read_text()
    assert "is gone" in log_content


def test_run_work_popen_failure(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    spec = {"argv": ["/nonexistent/binary"], "cwd": str(tmp_path),
            "max_log_bytes": 4096, "deadline": time.time() + 10}
    Path(os.path.join(task_dir, ops.SPEC_FILE)).write_text(json.dumps(spec))
    result = ops._run_work(task_dir)
    assert result == 127
    log_content = Path(os.path.join(task_dir, ops.LOG_FILE)).read_text()
    assert "could not start" in log_content


def test_run_work_timeout_kills_child(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    spec = {"argv": [sys.executable, "-c", "import time; time.sleep(60)"],
            "cwd": str(tmp_path), "max_log_bytes": 4096,
            "deadline": time.time() - 1}  # already past deadline
    Path(os.path.join(task_dir, ops.SPEC_FILE)).write_text(json.dumps(spec))
    stopped = []
    monkeypatch.setattr(ops, "_stop_work", lambda child: (child.kill(), stopped.append(True)))
    monkeypatch.setattr(ops, "_end_leftovers", lambda **kw: 0)
    ops._run_work(task_dir)
    assert os.path.exists(os.path.join(task_dir, ops.TIMED_OUT_FILE))
    assert stopped


def test_run_work_leftovers_noted(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    spec = {"argv": [sys.executable, "-c", "pass"], "cwd": str(tmp_path),
            "max_log_bytes": 4096, "deadline": time.time() + 10}
    Path(os.path.join(task_dir, ops.SPEC_FILE)).write_text(json.dumps(spec))
    monkeypatch.setattr(ops, "_end_leftovers", lambda **kw: 3)
    result = ops._run_work(task_dir)
    assert result == 0
    log_content = Path(os.path.join(task_dir, ops.LOG_FILE)).read_text()
    assert "stopped 3 process(es)" in log_content


# ----- _end_leftovers ------------------------------------------------------- #


def test_end_leftovers_windows(monkeypatch):
    monkeypatch.setattr(ops, "_IS_WINDOWS", True)
    assert ops._end_leftovers() == 0


def test_end_leftovers_no_proc(monkeypatch):
    monkeypatch.setattr(ops, "_IS_WINDOWS", False)
    monkeypatch.setattr(ops, "_group_members", lambda g, exclude: None)
    monkeypatch.setattr("os.killpg", lambda g, s: None)
    result = ops._end_leftovers()
    assert result == 0


def test_end_leftovers_with_members(monkeypatch):
    monkeypatch.setattr(ops, "_IS_WINDOWS", False)
    call_count = [0]
    def fake_members(g, exclude):
        call_count[0] += 1
        if call_count[0] <= 1:
            return [9999]
        return []
    monkeypatch.setattr(ops, "_group_members", fake_members)
    monkeypatch.setattr("os.kill", lambda pid, sig: None)
    result = ops._end_leftovers(grace_s=0.01)
    assert result == 1


# ----- _default_sigterm ------------------------------------------------------ #


def test_default_sigterm():
    old = signal.getsignal(signal.SIGTERM)
    try:
        ops._default_sigterm()
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, old)


# ----- _stop_work ----------------------------------------------------------- #


def test_stop_work_posix(monkeypatch):
    child = MagicMock()
    child.pid = 123
    monkeypatch.setattr(ops, "_IS_WINDOWS", False)
    monkeypatch.setattr("os.getpgrp", lambda: 42)
    monkeypatch.setattr("os.killpg", lambda g, s: None)
    child.wait.return_value = 0
    ops._stop_work(child)
    child.wait.assert_called_once()


def test_stop_work_timeout_escalates(monkeypatch):
    child = MagicMock()
    child.pid = 123
    monkeypatch.setattr(ops, "_IS_WINDOWS", False)
    monkeypatch.setattr("os.getpgrp", lambda: 42)
    sigs_sent = []
    monkeypatch.setattr("os.killpg", lambda g, s: sigs_sent.append(s))
    child.wait.side_effect = subprocess.TimeoutExpired(cmd="test", timeout=2)
    ops._stop_work(child)
    assert signal.SIGTERM in sigs_sent
    assert signal.SIGKILL in sigs_sent


# ----- _kill_group ---------------------------------------------------------- #


def test_kill_group_stops_on_oserror(monkeypatch):
    monkeypatch.setattr("os.killpg", MagicMock(side_effect=OSError("no such group")))
    ops._kill_group(999999, grace_s=0.01)


def test_kill_group_stops_when_dead(monkeypatch):
    sigs = []
    monkeypatch.setattr("os.killpg", lambda g, s: sigs.append(s))
    monkeypatch.setattr(ops, "_group_alive", lambda g: False)
    ops._kill_group(42, grace_s=0.01)
    assert signal.SIGTERM in sigs
    assert signal.SIGKILL not in sigs


# ----- _group_alive --------------------------------------------------------- #


def test_group_alive_with_members(monkeypatch):
    monkeypatch.setattr(ops, "_group_members", lambda g, exclude: [100, 200])
    assert ops._group_alive(42) is True


def test_group_alive_empty_members(monkeypatch):
    monkeypatch.setattr(ops, "_group_members", lambda g, exclude: [])
    assert ops._group_alive(42) is False


def test_group_alive_no_proc_permission_error(monkeypatch):
    monkeypatch.setattr(ops, "_group_members", lambda g, exclude: None)
    monkeypatch.setattr("os.killpg", MagicMock(side_effect=PermissionError))
    assert ops._group_alive(42) is True


def test_group_alive_no_proc_lookup_error(monkeypatch):
    monkeypatch.setattr(ops, "_group_members", lambda g, exclude: None)
    monkeypatch.setattr("os.killpg", MagicMock(side_effect=ProcessLookupError))
    assert ops._group_alive(42) is False


def test_group_alive_no_proc_alive(monkeypatch):
    monkeypatch.setattr(ops, "_group_members", lambda g, exclude: None)
    monkeypatch.setattr("os.killpg", lambda g, s: None)
    assert ops._group_alive(42) is True


# ----- _group_members (no /proc) -------------------------------------------- #


def test_group_members_no_proc(monkeypatch):
    monkeypatch.setattr("os.path.isdir", lambda p: False if p == "/proc" else True)
    result = ops._group_members(42, exclude=-1)
    assert result is None


# ----- _wrapper_alive edge cases -------------------------------------------- #


def test_wrapper_alive_proc_info_none_means_alive(monkeypatch):
    monkeypatch.setattr("os.kill", lambda pid, sig: None)
    monkeypatch.setattr(ops, "_proc_info", lambda pid: None)
    assert ops._wrapper_alive(12345, "/some/task") is True


def test_wrapper_alive_zombie(monkeypatch):
    monkeypatch.setattr("os.kill", lambda pid, sig: None)
    monkeypatch.setattr(ops, "_proc_info", lambda pid: ("Z", 42, "/some/task"))
    assert ops._wrapper_alive(12345, "/some/task") is False


def test_wrapper_alive_pid_reused(monkeypatch):
    monkeypatch.setattr("os.kill", lambda pid, sig: None)
    monkeypatch.setattr(ops, "_proc_info", lambda pid: ("S", 42, "/different/dir"))
    assert ops._wrapper_alive(12345, "/some/task") is False


def test_wrapper_alive_matching_cmdline(monkeypatch):
    monkeypatch.setattr("os.kill", lambda pid, sig: None)
    monkeypatch.setattr(ops, "_proc_info", lambda pid: ("S", 42, "python /some/task/_sandbox_ops.py wrap /some/task"))
    assert ops._wrapper_alive(12345, "/some/task") is True


# ----- _keep_tail PermissionError ------------------------------------------- #


def test_keep_tail_permission_error_on_replace(tmp_path, monkeypatch):
    p = tmp_path / "log"
    p.write_bytes(b"A" * 100 + b"B" * 50)
    original_replace = os.replace
    def fake_replace(src, dst):
        if "log" in str(src) and not str(src).endswith(".trimmed"):
            raise PermissionError("file locked")
        return original_replace(src, dst)
    monkeypatch.setattr("os.replace", fake_replace)
    ops._keep_tail(str(p), 50)
    # The .tmp should have been cleaned up
    assert not (tmp_path / "log.tmp").exists()
    # The .trimmed marker should NOT exist (early return)
    assert not (tmp_path / "log.trimmed").exists()


# ----- _prepare_root (uid mismatch) ----------------------------------------- #


def test_prepare_root_wrong_owner(tmp_path, monkeypatch):
    root = str(tmp_path / "bg")
    os.makedirs(root)
    real_stat = os.stat
    class FakeStat:
        def __init__(self, real):
            self.__dict__.update({k: getattr(real, k) for k in dir(real) if k.startswith("st_")})
            self.st_uid = os.getuid() + 1  # different owner
    def fake_stat(p, **kwargs):
        result = real_stat(p, **kwargs)
        if os.path.abspath(str(p)) == os.path.abspath(root):
            return FakeStat(result)
        return result
    monkeypatch.setattr("os.stat", fake_stat)
    with pytest.raises(PermissionError, match="another user"):
        ops._prepare_root(root)


# ----- _prune edge cases ---------------------------------------------------- #


def test_prune_oserror_on_getmtime(tmp_path, monkeypatch):
    task_dir = tmp_path / "broken_task"
    task_dir.mkdir()
    original_getmtime = os.path.getmtime
    def fake_getmtime(path):
        if "broken_task" in str(path):
            raise OSError("disk error")
        return original_getmtime(path)
    monkeypatch.setattr("os.path.getmtime", fake_getmtime)
    ops._prune(str(tmp_path))
    # The task should still exist (OSError causes continue)
    assert task_dir.exists()


def test_prune_alive_wrapper_kept(tmp_path, monkeypatch):
    task_dir = tmp_path / "alive_task"
    task_dir.mkdir()
    (task_dir / ops.PID_FILE).write_text("12345")
    old_time = time.time() - ops.RETENTION_S - 100
    os.utime(str(task_dir), (old_time, old_time))
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: True)
    ops._prune(str(tmp_path))
    assert task_dir.exists()


def test_prune_dead_wrapper_removed(tmp_path, monkeypatch):
    task_dir = tmp_path / "dead_task"
    task_dir.mkdir()
    (task_dir / ops.PID_FILE).write_text("12345")
    old_time = time.time() - ops.RETENTION_S - 100
    os.utime(str(task_dir), (old_time, old_time))
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: False)
    ops._prune(str(tmp_path))
    assert not task_dir.exists()


# ----- _Log advanced edge cases --------------------------------------------- #


def test_log_write_error_notes_then_skips(tmp_path):
    log_path = str(tmp_path / "log")
    log = ops._Log(log_path, max_bytes=10000)
    # First write succeeds
    log._write(b"first")
    assert not log.failed
    # Corrupt the path so next write fails
    log.path = str(tmp_path / "nodir" / "log")
    log._write(b"second")
    assert log.failed is True
    # Third write is skipped entirely
    log.path = str(tmp_path / "log")
    log._write(b"third")
    content = (tmp_path / "log").read_bytes()
    assert b"first" in content
    assert b"third" not in content  # skipped because failed=True


def test_log_copy_from_multiple_chunks(tmp_path):
    import io
    log = ops._Log(str(tmp_path / "log"), max_bytes=10000)
    data = b"chunk1" + b"chunk2" + b"chunk3"
    pos = [0]
    def read1(n):
        if pos[0] >= len(data):
            return b""
        end = min(pos[0] + 6, len(data))
        chunk = data[pos[0]:end]
        pos[0] = end
        return chunk
    stream = MagicMock()
    stream.read1 = read1
    log.copy_from(stream)
    content = (tmp_path / "log").read_bytes()
    assert b"chunk1" in content
    assert b"chunk3" in content


# ----- _proc_info edge cases ------------------------------------------------ #


def test_proc_info_returns_tuple_for_self():
    info = ops._proc_info(os.getpid())
    if os.path.isdir("/proc"):
        assert info is not None
        state, group, cmdline = info
        assert state in ("S", "R", "D", "T", "t", "Z", "X", "I")
        assert group == os.getpgrp()
        assert "python" in cmdline.lower()
    else:
        assert info is None


# ----- dispatch -------------------------------------------------------------- #


def test_dispatch_start(tmp_path, capsys, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.STOPPED_FILE)).write_text("1")
    ops.dispatch("start", json.dumps({
        "handle": task_dir, "kind": "shell", "payload": "echo hi",
        "cwd": str(tmp_path), "max_log_bytes": 4096, "max_runtime_s": 10,
    }))
    captured = capsys.readouterr()
    assert captured.out.startswith(ops.MARKER)
    reply = json.loads(captured.out[len(ops.MARKER):])
    assert reply["started"] is False


def test_dispatch_poll(tmp_path, capsys):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.EXIT_FILE)).write_text("0")
    ops.dispatch("poll", json.dumps({"handle": task_dir}))
    captured = capsys.readouterr()
    reply = json.loads(captured.out[len(ops.MARKER):])
    assert reply["exit_code"] == 0


def test_dispatch_read_output(tmp_path, capsys):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    ops.dispatch("read_output", json.dumps({"handle": task_dir, "max_chars": 100}))
    captured = capsys.readouterr()
    reply = json.loads(captured.out[len(ops.MARKER):])
    assert reply["output"] == ""


def test_dispatch_stop(tmp_path, capsys):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    ops.dispatch("stop", json.dumps({"handle": task_dir}))
    captured = capsys.readouterr()
    reply = json.loads(captured.out[len(ops.MARKER):])
    assert reply == {}


# ----- poll edge: stopped after pid written with exit code ------------------- #


def test_poll_stopped_no_exit_code_dead(tmp_path, monkeypatch):
    task_dir = str(tmp_path / "task")
    os.makedirs(task_dir)
    Path(os.path.join(task_dir, ops.PID_FILE)).write_text("12345")
    Path(os.path.join(task_dir, ops.STOPPED_FILE)).write_text("1")
    monkeypatch.setattr(ops, "_wrapper_alive", lambda pid, td: False)
    result = ops.poll(handle=task_dir)
    assert result["running"] is False
    assert result["stopped"] is True
    assert "exit_code" not in result
