"""The user drives the browser for a while (``browser_request_takeover``).

Playwright only delivers events while its own thread is inside a Playwright
call, so a takeover is one long command on the browser thread
(:func:`run_takeover`): it pumps events, applies the user's input and publishes
frames until the host is done. The host's callback runs on the agent's thread
and holds a :class:`TakeoverController`, whose methods never block on the
browser and never raise for what the page does.

Nothing the user sees or types is kept: page text, console, network and notes
from the takeover are dropped, and what goes into a password or code field is
remembered only as digests, so later results hide it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .page_script import FINISH_TAKEOVER_SCRIPT, FOCUSED_FIELD_SCRIPT

if TYPE_CHECKING:
    from .engine import BrowserEngine

logger = logging.getLogger(__name__)

FRAME_MAX_WIDTH = 1280
FRAME_MAX_HEIGHT = 1280
FRAME_QUALITY = 60
FRAME_INTERVAL_S = 0.125  # at most 8 frames a second
_STATE_INTERVAL_S = 0.5
_PUMP_MS = 20
_MAX_QUEUED = 500
_MAX_TEXT = 4096
_BUTTONS = {"left", "right"}
# Ctrl shortcuts are Cmd ones when the browser runs on a Mac.
_MODIFIERS = {"Alt": "Alt", "Control": "ControlOrMeta", "Shift": "Shift"}


class TakeoverController:
    """What the host's callback gets: watch the page, act on it, change tabs."""

    def __init__(self, remember: Callable[[Iterable[str]], None] = lambda _values: None) -> None:
        self._remember = remember
        self._lock = threading.Lock()
        self._inputs: deque[dict[str, Any]] = deque()
        self._frame: dict[str, Any] | None = None
        self._state: dict[str, Any] = {"url": "", "title": "", "pages": []}
        self._streaming = False
        self._ready = threading.Event()  # the first state is there, or it ended
        self._ended = threading.Event()

    # ----- for the host (any thread) ------------------------------------- #

    @property
    def active(self) -> bool:
        """False once the browser is gone; nothing works after that."""
        return not self._ended.is_set()

    def start_screencast(self) -> None:
        self._streaming = True

    def stop_screencast(self) -> None:
        self._streaming = False

    def frame(self) -> dict[str, Any] | None:
        """The newest frame not returned before, or ``None``. ``data`` is a
        base64 JPEG; ``width`` x ``height`` is the page's own size, in which
        mouse coordinates are given. Frames nobody asked for are dropped."""
        with self._lock:
            frame, self._frame = self._frame, None
        return frame

    def state(self) -> dict[str, Any]:
        """``url`` and ``title`` of the page shown, and all open ``pages``
        (``id``, ``url``, ``title``, ``active``), popups included."""
        with self._lock:
            return self._state

    def dispatch(self, event: dict[str, Any]) -> None:
        """Queue one input event:

        - ``{"type": "mouse", "action": "move"|"down"|"up", "x", "y",
          "button": "left"|"right", "clicks": 1}``
        - ``{"type": "wheel", "x", "y", "dx", "dy"}``
        - ``{"type": "key", "key": "Enter", "modifiers": ["Control"]}`` (one
          press; names as in the DOM's ``KeyboardEvent.key``)
        - ``{"type": "text", "text"}`` (paste, or an input method)
        """
        with self._lock:
            last = self._inputs[-1] if self._inputs else None
            if _is_move(event) and last is not None and _is_move(last):
                self._inputs[-1] = event  # only where the mouse ends up matters
            elif len(self._inputs) < _MAX_QUEUED:
                self._inputs.append(event)

    def switch_page(self, page_id: int) -> None:
        self.dispatch({"type": "switch", "page_id": page_id})

    # ----- for the session and the browser thread ------------------------- #

    def wait_ready(self, timeout: float) -> None:
        self._ready.wait(timeout)

    def end(self) -> None:
        self._ended.set()
        self._ready.set()

    def _take_inputs(self) -> list[dict[str, Any]]:
        with self._lock:
            events = list(self._inputs)
            self._inputs.clear()
        return events

    def _publish(self, *, frame: dict | None = None, state: dict | None = None) -> None:
        with self._lock:
            if frame is not None:
                self._frame = frame
            if state is not None:
                self._state = state
                self._ready.set()


def run_takeover(engine: BrowserEngine, control: TakeoverController) -> dict[str, str]:
    """Serve ``control`` until it ends; returns where the browser is then."""
    before = list(engine.console), list(engine.network)
    view = _View(engine, control)
    try:
        while control.active:
            view.tick()
        view.tick()  # what was sent before "Done"
    finally:
        control.end()
        view.close()
        # The model never sees what happened meanwhile (URLs can carry tokens).
        for log, entries in zip((engine.console, engine.network), before, strict=True):
            log.clear()
            log.extend(entries)
        engine._notes.clear()
    page = engine._require_page()
    try:
        page.wait_for_load_state("domcontentloaded", timeout=5000)
    except Exception:
        pass  # still loading
    engine._leave_if_blocked(page)
    engine._notes.clear()
    parts = urlsplit(page.url)
    web = parts.scheme in ("http", "https")
    origin = f"{parts.scheme}://{parts.netloc}" if web else ""
    return {"url": f"{origin}{parts.path}" if web else page.url, "origin": origin,
            "title": page.title()}


class _View:
    """The page being shown: its screencast, the user's input, its tabs."""

    def __init__(self, engine: BrowserEngine, control: TakeoverController) -> None:
        self.engine = engine
        self.control = control
        self.shown: Any = None  # the page the CDP session belongs to
        self.cdp: Any = None
        self.casting = False
        self.latest: dict[str, Any] | None = None
        self.to_ack: list[int] = []
        self.checked_url = ""
        self.ids: dict[Any, int] = {}
        self.opened: list[Any] = []
        self.next_frame = self.next_state = 0.0
        # What is being typed into one field, if it is a secret one.
        self.typing: dict[str, Any] | None = None
        engine._context.on("page", self._on_page)

    def tick(self) -> None:
        try:
            self._follow()
            self.apply_inputs()
            self._cast()
            self._report()
            self.shown.wait_for_timeout(_PUMP_MS)
        except Exception as exc:
            if self.engine.connection_lost():
                raise
            # A page that closed or crashed mid-call; the next tick picks another.
            logger.debug("Takeover tick failed: %s", type(exc).__name__)
            self._detach()
            time.sleep(_PUMP_MS / 1000)

    def close(self) -> None:
        try:
            self._finish_typing()
            for page in self.engine._context.pages:
                self._evaluate(FINISH_TAKEOVER_SCRIPT, page)
            self.engine._context.remove_listener("page", self._on_page)
        except Exception as exc:
            logger.debug("Takeover cleanup failed: %s", type(exc).__name__)
        self._detach()

    # ----- which page ----------------------------------------------------- #

    def _on_page(self, page: Any) -> None:
        self.opened.append(page)

    def _follow(self) -> None:
        """Show a popup as it opens, and what is left when one closes."""
        while self.opened:
            page = self.opened.pop()
            if not page.is_closed():
                self.opened.clear()
                self._finish_typing()
                self.engine.page = page
        page = self.engine._require_page()
        if page is not self.shown:
            self._detach()
            self.cdp = page.context.new_cdp_session(page)
            self.cdp.on("Page.screencastFrame", self._on_frame)
            self.shown = page
            self.next_state = 0.0
            page.bring_to_front()
        if page.url != self.checked_url:
            self.next_state = 0.0
            if self.engine._leave_if_blocked(page):  # a redirect to a blocked address
                self._finish_typing()
            self.checked_url = page.url

    def _detach(self) -> None:
        cdp, self.cdp, self.shown, self.casting = self.cdp, None, None, False
        self.latest = None
        self.control.frame()  # a picture of the page left behind
        self.to_ack.clear()
        if cdp is not None:
            try:
                cdp.detach()
            except Exception:
                pass  # gone with its page

    def _page_id(self, page: Any) -> int:
        return self.ids.setdefault(page, len(self.ids) + 1)

    def _report(self) -> None:
        now = time.monotonic()
        if now < self.next_state:
            return
        self.next_state = now + _STATE_INTERVAL_S
        # Titles come from the browser, not the page: a busy page can't block this.
        title = self.cdp.send("Target.getTargetInfo")["targetInfo"]["title"]
        host = urlsplit(self.shown.url).netloc
        if host and title.startswith(host):
            title = ""  # an untitled page's address, which can carry tokens
        known = {p["id"]: p["title"] for p in self.control.state()["pages"]}
        pages = []
        for page in self.engine._context.pages:
            page_id, active = self._page_id(page), page is self.shown
            pages.append({"id": page_id, "url": page.url, "active": active,
                          "title": title if active else known.get(page_id, "")})
        self.control._publish(state={
            "url": self.shown.url, "title": title, "pages": pages})

    # ----- frames --------------------------------------------------------- #

    def _on_frame(self, params: dict[str, Any]) -> None:
        if self.shown is None:
            return
        self.to_ack.append(params["sessionId"])
        meta = params["metadata"]
        self.latest = {
            "page_id": self._page_id(self.shown), "data": params["data"],
            "width": round(meta["deviceWidth"]), "height": round(meta["deviceHeight"]),
        }

    def _cast(self) -> None:
        if self.control._streaming != self.casting:
            self.casting = self.control._streaming
            if self.casting:
                self.cdp.send("Page.startScreencast", {
                    "format": "jpeg", "quality": FRAME_QUALITY,
                    "maxWidth": FRAME_MAX_WIDTH, "maxHeight": FRAME_MAX_HEIGHT})
            else:
                self.cdp.send("Page.stopScreencast")
        # Acknowledged at once: Chromium skips a change made while it waits, so
        # holding back would leave an old picture up. Slowing down happens here.
        while self.to_ack:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": self.to_ack.pop()})
        now = time.monotonic()
        if self.latest is not None and now >= self.next_frame:
            self.next_frame = now + FRAME_INTERVAL_S
            self.control._publish(frame=self.latest)
            self.latest = None

    # ----- input ---------------------------------------------------------- #

    def apply_inputs(self) -> None:
        for event in self.control._take_inputs():
            try:
                self._apply(event)
            except Exception as exc:
                # Not the message: Playwright quotes the key that was pressed.
                logger.debug("Takeover input failed: %s", type(exc).__name__)

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "switch":
            for page, page_id in self.ids.items():
                if page_id == event.get("page_id") and not page.is_closed():
                    self._finish_typing()
                    self.engine.page = page
                    self._follow()
            return
        page = self.shown
        if page is None or page.is_closed():
            return
        if kind == "mouse":
            page.mouse.move(float(event["x"]), float(event["y"]))
            if event.get("action") in ("down", "up"):
                button = event.get("button")
                options = {"button": button if button in _BUTTONS else "left",
                           "click_count": max(1, min(int(event.get("clicks") or 1), 3))}
                if event["action"] == "down":
                    self._finish_typing()
                    page.mouse.down(**options)
                else:
                    page.mouse.up(**options)
        elif kind == "wheel":
            page.mouse.move(float(event["x"]), float(event["y"]))
            page.mouse.wheel(float(event.get("dx") or 0), float(event.get("dy") or 0))
        elif kind == "text":
            self._type(str(event["text"])[:_MAX_TEXT])
        elif kind == "key":
            key = str(event["key"])
            modifiers = [_MODIFIERS[m] for m in event.get("modifiers") or () if m in _MODIFIERS]
            if len(key) == 1 and not modifiers:
                self._type(key)
                return
            if key == "Backspace" and not modifiers and self.typing:
                self.typing["text"] = self.typing["text"][:-1]
            else:
                self._finish_typing()
            page.keyboard.press("+".join([*modifiers, key]))

    def _type(self, text: str) -> None:
        if self.typing is None:
            self.typing = {"text": "", **self._focused_field()}
        if self.typing["secret"]:
            self.typing["text"] += text
        keyboard = self.shown.keyboard
        if len(text) == 1:
            try:
                keyboard.press(text)
                return
            except Exception:
                pass  # not on Playwright's (US) keyboard
        keyboard.insert_text(text)

    # ----- secrets -------------------------------------------------------- #

    def _focused_field(self) -> dict[str, Any]:
        """Whether a password or code field has the focus, and its value. A frame
        of another site can't be asked, so it counts as one."""
        field = self._evaluate(FOCUSED_FIELD_SCRIPT, self.shown)
        return field if isinstance(field, dict) else {"secret": True, "password": False}

    def _finish_typing(self) -> None:
        """The user leaves the field or sends it: remember what a secret one
        holds, both as typed and as the page has it (after edits)."""
        typing, self.typing = self.typing, None
        if not typing or not typing["secret"]:
            return
        now = self._focused_field()
        values = {v for v in (typing["text"], now.get("value") or "") if v}
        self.control._remember(values)
        if self.engine.passwords is not None and (typing["password"] or now["password"]):
            self.engine.passwords.remember(values)  # never in a URL either

    def _evaluate(self, script: str, page: Any) -> Any:
        """Run ``script`` without waiting for the page to finish loading."""
        cdp = self.cdp if page is self.shown else None
        try:
            own = cdp or page.context.new_cdp_session(page)
            try:
                answer = own.send("Runtime.evaluate", {
                    "expression": script, "returnByValue": True, "timeout": 1000})
            finally:
                if cdp is None:
                    own.detach()
        except Exception:
            return None
        return answer.get("result", {}).get("value")


def _is_move(event: dict[str, Any]) -> bool:
    return event.get("type") == "mouse" and event.get("action") == "move"


__all__ = ["TakeoverController", "run_takeover"]
