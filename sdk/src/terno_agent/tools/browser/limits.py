"""Per-session caps on the browser (pages opened, time used) and a page log.

Both browser sessions run every command through :class:`BrowserLimits`:
``before`` refuses a command once a cap is reached, with an error that tells
the model to wrap up; ``after`` notes each page the browser lands on and passes
its URL to ``BrowserConfig.on_page`` (a host's audit log). Caps of 0 mean none.
``starting`` runs ``BrowserConfig.on_start`` once, before the browser first
launches in a session (a host's rate limit or resource setup); a ``ToolError``
it raises stops the launch and reaches the model.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from terno_agent.core.exceptions import ToolError

logger = logging.getLogger(__name__)

# Commands that only read the current page: still allowed once the page cap
# is reached, so the model can finish reading what it has open.
_READ_ONLY = {
    "snapshot", "get_text", "find", "describe", "screenshot", "console_entries",
    "network_entries", "scroll", "wait", "status", "take_notes",
}
# Housekeeping: never limited, never counted.
_FREE = {"take_notes", "status", "close"}


class BrowserLimits:
    def __init__(
        self,
        *,
        max_pages: int = 0,
        max_seconds: float = 0,
        on_page: Callable[[str], None] | None = None,
        on_start: Callable[[], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_pages = max(0, int(max_pages or 0))
        self.max_seconds = max(0.0, float(max_seconds or 0))
        self.on_page = on_page
        self.on_start = on_start
        self.on_stop = on_stop
        self._clock = clock
        self.reset()

    @classmethod
    def from_config(cls, config: Any) -> BrowserLimits:
        return cls(
            max_pages=getattr(config, "max_pages", 0),
            max_seconds=getattr(config, "max_session_s", 0),
            on_page=getattr(config, "on_page", None),
            on_start=getattr(config, "on_start", None),
            on_stop=getattr(config, "on_stop", None),
        )

    def reset(self) -> None:
        if getattr(self, "_start_announced", False):
            self.stopped()
        self.new_turn()
        self._last_url: str | None = None
        self._start_announced = False

    def new_turn(self) -> None:
        """Restart the page and time caps (the agent calls it when a turn ends,
        so a browser kept open across turns gets fresh caps each turn)."""
        self.pages = 0
        self._started_at: float | None = None

    def exclude(self, seconds: float) -> None:
        """Time that doesn't count towards the cap (the user had the browser)."""
        if self._started_at is not None:
            self._started_at += seconds

    def starting(self) -> None:
        """Call before launching the browser; runs ``on_start`` once per session."""
        if self._start_announced or self.on_start is None:
            return
        try:
            self.on_start()
        except ToolError:
            raise
        except Exception as exc:
            logger.exception("Browser on_start callback failed")
            raise ToolError("The browser could not start; tell the user.") from exc
        self._start_announced = True

    def stopped(self) -> None:
        """Call once the browser has closed; runs ``on_stop`` if ``on_start``
        ran, so the next launch runs ``on_start`` again."""
        if not self._start_announced:
            return
        self._start_announced = False
        if self.on_stop is None:
            return
        try:
            self.on_stop()
        except Exception:  # a host's cleanup must not break the browser
            logger.exception("Browser on_stop callback failed")

    def check(self, command: str, kwargs: dict[str, Any]) -> None:
        """Raise the ToolError ``before`` would, without counting anything
        (used to refuse a capped call before asking for approval)."""
        self._refuse(command, kwargs, self._clock())

    def before(self, command: str, kwargs: dict[str, Any]) -> None:
        if command in _FREE:
            return
        now = self._clock()
        if self._started_at is None:
            self._started_at = now
        self._refuse(command, kwargs, now)

    def _refuse(self, command: str, kwargs: dict[str, Any], now: float) -> None:
        if command in _FREE:
            return
        if (self.max_seconds and self._started_at is not None
                and now - self._started_at > self.max_seconds):
            raise ToolError(
                f"The browser time limit ({_minutes(self.max_seconds)}) is used up, so the "
                "browser can't be used any more here. Tell the user what you found so far."
            )
        if self.max_pages and self.pages >= self.max_pages and not _reads_only(command, kwargs):
            raise ToolError(
                f"The browser has opened its limit of {self.max_pages} pages, so it can only "
                "read the page that is open now. Tell the user what you found so far."
            )

    def after(self, command: str, result: Any) -> None:
        if command in _FREE:
            return
        url = _landed_url(command, result)
        if not url or url == self._last_url or url == "about:blank":
            return
        self._last_url = url
        self.pages += 1
        if self.on_page is None:
            return
        try:
            self.on_page(url)
        except Exception:  # the host's log must not break the browser
            logger.exception("Browser on_page callback failed")


def _reads_only(command: str, kwargs: dict[str, Any]) -> bool:
    if command == "tabs":
        return kwargs.get("action", "list") == "list"
    return command in _READ_ONLY


def _landed_url(command: str, result: Any) -> str | None:
    """The URL a command left the browser on, when it says so."""
    if not isinstance(result, dict):
        return None
    if command == "tabs":
        active = [t for t in result.get("tabs", ()) if isinstance(t, dict) and t.get("active")]
        return active[0].get("url") if active else None
    url = result.get("url")
    return url if isinstance(url, str) else None


def _minutes(seconds: float) -> str:
    if seconds < 120:
        return f"{int(seconds)} seconds"
    return f"{round(seconds / 60)} minutes"
