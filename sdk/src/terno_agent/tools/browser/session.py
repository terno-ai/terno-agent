"""Browser sessions: where a `BrowserEngine` runs and how tools reach it.

`LocalBrowserSession` runs the engine on the host, on one dedicated thread,
because Playwright's sync API must stay on the thread that started it. Tools
call ``session.call("navigate", url=...)`` from whatever thread the agent
uses; the call is queued to the browser thread and waited on.

The browser starts on the first call, not when the agent is built, so a
session that never browses never launches Chromium. ``close()`` shuts it
down and is also registered with ``atexit`` as a safety net.
"""

from __future__ import annotations

import atexit
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from terno_agent.config import BrowserConfig
from terno_agent.core.cancel import CancelToken
from terno_agent.core.exceptions import ToolError
from terno_agent.tools.browser.drivers import driver_for
from terno_agent.tools.browser.engine import BrowserEngine, BrowserLostError
from terno_agent.tools.browser.limits import BrowserLimits
from terno_agent.tools.browser.safety import SecretScrubber
from terno_agent.tools.browser.takeover import TakeoverController

logger = logging.getLogger(__name__)

# Extra time on top of the navigation timeout before a call is given up on.
_CALL_GRACE_S = 15.0
_POLL_S = 0.2
_CLOSE_TIMEOUT_S = 15.0
_INSTALL_HINT = (
    "Install the browser with `uv sync --extra browser` and "
    "`uv run playwright install chromium`."
)
_STOP = object()


class BrowserSession(Protocol):
    """What the tools need from a session, wherever the browser runs."""

    workdir: Path

    @property
    def started(self) -> bool: ...

    def call(self, command: str, /, **kwargs: Any) -> Any: ...

    def take_notes(self) -> list[str]: ...

    def close(self) -> None: ...

    def reset(self) -> None: ...


class LocalBrowserSession:
    def __init__(
        self,
        config: BrowserConfig,
        *,
        workdir: Path,
        cancel_token: CancelToken | None = None,
    ) -> None:
        self.config = config
        self.workdir = workdir
        self.cancel_token = cancel_token
        self.limits = BrowserLimits.from_config(config)
        self.secrets = SecretScrubber()
        self._held_open = False
        self._hold_ended: float | None = None
        self._takeover: TakeoverController | None = None
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._closed = False
        # Set when the browser closed itself (idle, or lost): the next call
        # starts a new one instead of failing.
        self._restartable = False

    @property
    def started(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def call(self, command: str, /, **kwargs: Any) -> Any:
        """Run ``engine.<command>(**kwargs)`` on the browser thread."""
        if self.cancel_token is not None:
            self.cancel_token.check()
        self.limits.before(command, kwargs)
        result = self._wait(command, self._submit(command, kwargs))
        self.limits.after(command, result)
        return result

    def _submit(self, command: str, kwargs: dict[str, Any]) -> Future:
        future: Future = Future()
        while True:
            self._ensure_started()
            with self._lock:
                # Not handed to a browser that is closing itself (idle/lost).
                if not self._restartable:
                    self._queue.put((command, kwargs, future))
                    return future

    def takeover(
        self, host: Callable[[TakeoverController], str | None]
    ) -> tuple[str | None, dict[str, str]]:
        """Let the user drive the browser while ``host`` runs (on this thread).
        Returns its answer and where the browser ended up."""
        if not self.started:
            raise ToolError("Open the page first; the browser is not running.")
        self.limits.before("takeover", {})
        control = self._takeover = TakeoverController(self.secrets.remember)
        started = time.monotonic()
        with self.held_open():
            future = self._submit("takeover", {"control": control})
            # However it ends (lost browser, error), the host must notice.
            future.add_done_callback(lambda _future: control.end())
            control.wait_ready(self.config.navigation_timeout_s)  # the host shows the address
            try:
                answer = host(control)
            finally:
                control.end()
                self.limits.exclude(time.monotonic() - started)
            page = self._wait("takeover", future)
        self.limits.after("takeover", page)
        return answer, page

    def take_notes(self) -> list[str]:
        """Dialogs, new tabs and downloads since the last call."""
        if not self.started:
            return []
        return self.call("take_notes")

    @contextmanager
    def held_open(self) -> Iterator[None]:
        """No idle close meanwhile (the user is answering a card); idle time
        counts from the end."""
        self._held_open = True
        try:
            yield
        finally:
            self._hold_ended = time.monotonic()
            self._held_open = False

    def _recently_held(self, idle: float) -> bool:
        return self._held_open or (
            self._hold_ended is not None and time.monotonic() - self._hold_ended < idle
        )

    def close(self) -> None:
        """Shut Chromium down. Safe to call more than once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            if self._takeover is not None:
                self._takeover.end()
        atexit.unregister(self.close)
        if thread is None:
            return
        self._queue.put(_STOP)
        thread.join(_CLOSE_TIMEOUT_S)
        if thread.is_alive():
            logger.warning("Browser thread did not stop within %ss.", _CLOSE_TIMEOUT_S)

    def reset(self) -> None:
        """Close the browser so the next call starts a fresh one (``/clear``)."""
        self.close()
        with self._lock:
            self._closed = False
            self._thread = None
            self._queue = queue.Queue()
            self.limits.reset()
            self.secrets = SecretScrubber()

    # ----- internals ---------------------------------------------------- #

    def _ensure_started(self) -> None:
        with self._lock:
            ending = self._thread if self._restartable else None
        if ending is not None:
            ending.join(_CLOSE_TIMEOUT_S)  # let it finish closing first
        with self._lock:
            if self._closed:
                raise ToolError("The browser session is closed.")
            if self._thread is not None and not self._thread.is_alive() and self._restartable:
                self._thread, self._restartable = None, False
                self._queue = queue.Queue()
            if self._thread is not None:
                if not self._thread.is_alive():
                    raise ToolError("The browser stopped unexpectedly; start a new session.")
                return
            self.limits.starting()
            ready: Future = Future()
            self._thread = threading.Thread(
                target=self._run, args=(ready,), name="terno-browser", daemon=True
            )
            self._thread.start()
        atexit.register(self.close)
        try:
            self._wait("start", ready)
        except BaseException:
            # Leave no dead thread behind, so the next call can retry.
            with self._lock:
                self._thread = None
            atexit.unregister(self.close)
            raise

    def _run(self, ready: Future) -> None:
        engine = BrowserEngine(
            downloads_dir=str(self._resolve(self.config.downloads_dir)),
            headless=self.config.headless,
            viewport=(self.config.viewport_width, self.config.viewport_height),
            navigation_timeout_s=self.config.navigation_timeout_s,
            user_data_dir=(
                str(self._resolve(self.config.user_data_dir))
                if self.config.user_data_dir
                else ""
            ),
            allow_localhost=self.config.allow_localhost,
            allowed_domains=self.config.allowed_domains,
            blocked_domains=self.config.blocked_domains,
            channel=self.config.channel,
            driver=driver_for(self.config),
            passwords=SecretScrubber(),
        )
        try:
            engine.start()
        except Exception as exc:
            engine.close()
            self.limits.stopped()
            ready.set_exception(exc)
            return
        ready.set_result(None)
        try:
            self._serve(engine)
        finally:
            for error in engine.close():
                logger.warning("Error while closing the browser: %s", error)
            self.limits.stopped()

    def _serve(self, engine: BrowserEngine) -> None:
        idle = self.config.idle_timeout_s or None
        while True:
            try:
                item = self._queue.get(timeout=idle)
            except queue.Empty:
                with self._lock:
                    if self._recently_held(idle) or not self._queue.empty():
                        continue  # a call is coming, or arrived just now
                    self._restartable = True
                logger.info("Closing the browser after %ss without a call.", idle)
                return
            if item is _STOP:
                return
            command, kwargs, future = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(getattr(engine, command)(**kwargs))
            except Exception as exc:
                if engine.connection_lost():
                    with self._lock:
                        self._restartable = True
                    # Release first (on_stop frees the host's browser slot),
                    # then report: the caller may start again straight away.
                    engine.close()
                    self.limits.stopped()
                    future.set_exception(BrowserLostError(str(exc)))
                    self._fail_queued()
                    return
                future.set_exception(exc)

    def _fail_queued(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is not _STOP and item[2].set_running_or_notify_cancel():
                item[2].set_exception(BrowserLostError("lost"))

    def _wait(self, command: str, future: Future) -> Any:
        deadline = time.monotonic() + self.config.navigation_timeout_s + _CALL_GRACE_S
        while True:
            try:
                return future.result(timeout=_POLL_S)
            except FutureTimeout:
                pass
            except BrowserLostError as exc:
                raise ToolError(
                    "The browser service restarted and this browser was lost. "
                    "Navigate again; a new browser starts on the next call."
                ) from exc
            except Exception as exc:
                raise _tool_error(command, exc) from exc
            if self.cancel_token is not None:
                # Raises AgentCancelled; the browser thread finishes the
                # command on its own and stays usable.
                self.cancel_token.check()
            if time.monotonic() > deadline:
                future.cancel()
                raise ToolError(f"Browser {command} timed out.")

    def _resolve(self, raw: str) -> Path:
        path = Path(raw).expanduser()
        return path if path.is_absolute() else self.workdir / path


def _tool_error(command: str, exc: Exception) -> ToolError:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    if command == "start" and (
        isinstance(exc, ImportError) or "Executable doesn't exist" in str(exc)
    ):
        return ToolError(f"Could not start the browser: {message} {_INSTALL_HINT}")
    return ToolError(f"Browser {command} failed: {message}")
