"""Persistent Python REPL tool.

Unlike ``run_python`` which starts a fresh process for every call, this
tool maintains long-lived Python subprocesses where variables, imports,
and loaded data persist across calls — ideal for data analysis, iterative
development, and multi-step computation.

Multiple named sessions can run in parallel (e.g. ``session="data"`` and
``session="viz"``). Each session is an independent Python process with
its own state.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import textwrap
import threading
import json
from pathlib import Path
from typing import Any

from terno_agent.core.cancel import CancelToken
from terno_agent.core.exceptions import AgentCancelled, ToolError
from terno_agent.core.tool import ToolSchema

_SENTINEL = "__TERNO_REPL_DONE__"
_MAX_OUTPUT = 64_000
_DEFAULT_SESSION = "default"

_REPL_BOOTSTRAP = textwrap.dedent("""\
    import sys, json, traceback, io

    _SENTINEL = {sentinel!r}

    while True:
        try:
            raw = sys.stdin.readline()
            if not raw:
                break
            payload = json.loads(raw)
            code = payload["code"]

            _stdout_buf = io.StringIO()
            _stderr_buf = io.StringIO()
            _old_stdout, _old_stderr = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = _stdout_buf, _stderr_buf

            try:
                compiled = compile(code, "<repl>", "exec")
                exec(compiled, globals())
                _exit = 0
            except SystemExit as e:
                _exit = e.code if isinstance(e.code, int) else 1
            except Exception:
                traceback.print_exc(file=_stderr_buf)
                _exit = 1
            finally:
                sys.stdout, sys.stderr = _old_stdout, _old_stderr

            result = json.dumps({{
                "stdout": _stdout_buf.getvalue(),
                "stderr": _stderr_buf.getvalue(),
                "exit_code": _exit,
            }})
            print(result, flush=True)
            print(_SENTINEL, flush=True)
        except Exception as e:
            print(json.dumps({{"stdout": "", "stderr": str(e), "exit_code": 1}}), flush=True)
            print(_SENTINEL, flush=True)
""")


class _Session:
    """A single REPL subprocess."""

    __slots__ = ("proc", "lock")

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()


class PythonReplTool:
    """A persistent Python REPL with named sessions for parallel work."""

    # Different sessions are independent — safe to call in parallel.
    parallel_safe = True

    def __init__(
        self,
        *,
        workdir: Path | None = None,
        python: str | None = None,
        timeout_s: int = 30,
        cancel_token: CancelToken | None = None,
        max_output_chars: int = _MAX_OUTPUT,
        env: dict[str, str] | None = None,
    ) -> None:
        self.workdir = workdir or Path.cwd()
        self.python = python or sys.executable
        self.timeout_s = timeout_s
        self.cancel_token = cancel_token
        self.max_output_chars = max_output_chars
        self.env = env
        self._sessions: dict[str, _Session] = {}
        self._sessions_lock = threading.Lock()

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="python_repl",
            description=(
                "Execute Python code in a persistent REPL session. Unlike "
                "run_python, variables, imports, and loaded data survive "
                "across calls — use this for iterative work: load a "
                "DataFrame once, then query it in subsequent calls. "
                "Multiple named sessions can run in parallel for "
                "independent workstreams (e.g. session='data' and "
                "session='viz'). Print values you want to see."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute in the persistent session.",
                    },
                    "session": {
                        "type": "string",
                        "description": (
                            "Session name. Each name gets its own independent "
                            "Python process with separate state. Defaults to "
                            "'default'. Use different names to run independent "
                            "work in parallel."
                        ),
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": f"Wall-clock timeout in seconds (default {self.timeout_s}).",
                    },
                    "restart": {
                        "type": "boolean",
                        "description": "Set to true to restart this session, clearing its state.",
                    },
                },
                "required": ["code"],
            },
        )

    def _get_session(self, name: str) -> _Session:
        with self._sessions_lock:
            if name not in self._sessions:
                self._sessions[name] = _Session()
            return self._sessions[name]

    def _start(self, session: _Session) -> subprocess.Popen:
        """Launch the REPL subprocess if not already running."""
        if session.proc is not None and session.proc.poll() is None:
            return session.proc
        merged_env = {**os.environ, **(self.env or {})}
        bootstrap = _REPL_BOOTSTRAP.format(sentinel=_SENTINEL)
        session.proc = subprocess.Popen(
            [self.python, "-u", "-c", bootstrap],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.workdir),
            env=merged_env,
            text=True,
        )
        return session.proc

    def _read_until_sentinel(
        self, session: _Session, proc: subprocess.Popen, timeout: float
    ) -> dict[str, Any]:
        """Read stdout lines until the sentinel, with a timeout."""
        lines: list[str] = []
        result_q: queue.Queue[str | None] = queue.Queue()

        def _reader():
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    stripped = line.rstrip("\n")
                    if stripped == _SENTINEL:
                        break
                    lines.append(stripped)
                result_q.put("done")
            except Exception:
                result_q.put(None)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()

        try:
            status = result_q.get(timeout=timeout)
        except queue.Empty:
            proc.kill()
            session.proc = None
            return {
                "stdout": "\n".join(lines),
                "stderr": f"[timed out after {timeout}s — session killed and will restart]",
                "exit_code": 1,
                "timed_out": True,
            }

        if not lines:
            return {"stdout": "", "stderr": "", "exit_code": 0, "timed_out": False}

        try:
            result = json.loads(lines[-1])
            result["timed_out"] = False
            return result
        except (json.JSONDecodeError, IndexError):
            return {
                "stdout": "\n".join(lines),
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
            }

    def run(self, **kwargs: Any) -> str:
        code = kwargs.get("code", "")
        if not code:
            raise ToolError("python_repl requires a 'code' argument.")

        if self.cancel_token and self.cancel_token.is_cancelled:
            raise AgentCancelled("cancelled before python_repl started")

        session_name = kwargs.get("session") or _DEFAULT_SESSION
        restart = kwargs.get("restart", False)
        if restart:
            self._close_session(session_name)

        timeout = int(kwargs.get("timeout_s") or self.timeout_s)
        if timeout <= 0:
            raise ToolError("timeout_s must be positive.")

        session = self._get_session(session_name)
        with session.lock:
            proc = self._start(session)
            assert proc.stdin is not None

            payload = json.dumps({"code": code}) + "\n"
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                session.proc = None
                proc = self._start(session)
                assert proc.stdin is not None
                proc.stdin.write(payload)
                proc.stdin.flush()

            result = self._read_until_sentinel(session, proc, timeout)

        prefix = f"[session={session_name}] " if session_name != _DEFAULT_SESSION else ""
        return prefix + _format(result, self.max_output_chars)

    def _close_session(self, name: str) -> None:
        with self._sessions_lock:
            session = self._sessions.get(name)
            if session is None:
                return
        with session.lock:
            if session.proc is not None:
                try:
                    session.proc.kill()
                    session.proc.wait(timeout=5)
                except Exception:
                    pass
                session.proc = None

    def close(self) -> None:
        """Shut down all REPL sessions."""
        with self._sessions_lock:
            names = list(self._sessions.keys())
        for name in names:
            self._close_session(name)

    def list_sessions(self) -> list[str]:
        """Return names of active sessions."""
        with self._sessions_lock:
            return [
                name for name, s in self._sessions.items()
                if s.proc is not None and s.proc.poll() is None
            ]


def _format(result: dict[str, Any], max_chars: int) -> str:
    parts = [f"exit_code={result.get('exit_code', 0)}"]
    if result.get("timed_out"):
        parts.append("timed_out=True")
    stdout = result.get("stdout", "")
    stderr = result.get("stderr", "")
    if stdout:
        if len(stdout) > max_chars:
            stdout = stdout[:max_chars] + f"\n... [truncated {len(stdout) - max_chars} chars]"
        parts.append(f"--- stdout ---\n{stdout}")
    if stderr:
        if len(stderr) > max_chars:
            stderr = stderr[:max_chars] + f"\n... [truncated {len(stderr) - max_chars} chars]"
        parts.append(f"--- stderr ---\n{stderr}")
    if not stdout and not stderr:
        parts.append("(no output)")
    return "\n".join(parts)


__all__ = ["PythonReplTool"]
