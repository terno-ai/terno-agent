"""Playwright Chromium engine behind the browser tools.

One `BrowserEngine` owns one browser context for an agent session, on a
browser its driver opens (launched here, or from the shared browser service;
see `drivers.py`). Playwright's sync API is not thread-safe, so an engine must
be created, used and closed on a single thread; `session.py` provides that
thread. Playwright is imported lazily.

Page events that would otherwise block or get lost — JS dialogs, new tabs,
downloads — are handled here and turned into short notes. The caller drains
them with `take_notes()` after each command and shows them to the model.
"""

from __future__ import annotations

import json
import os
import re
from collections import deque
from typing import Any
from urllib.parse import urlsplit

from .drivers import BrowserDriver, LocalDriver
from .page_script import (
    FIELD_SCRIPT,
    LOGIN_FORM_SCRIPT,
    MARK_SECRET_SCRIPT,
    PAGE_SCRIPT,
    REF_ATTR,
)
from .takeover import TakeoverController, run_takeover
from .url_policy import UrlPolicy

CONSOLE_BUFFER = 200
NETWORK_BUFFER = 300
# Actions (click, fill, ...) fail fast; navigation gets the configured timeout.
ACTION_TIMEOUT_S = 10.0
# Size caps on what reaches the model (characters / entries).
SNAPSHOT_MAX_CHARS = 4000
TEXT_MAX_CHARS = 4000
EVAL_MAX_CHARS = 4000
FIND_LIMIT = 20
LOG_LIMIT = 20
# Screenshots: JPEG, at most this many pixels wide, page height capped.
SCREENSHOT_MAX_WIDTH = 1024
SCREENSHOT_QUALITY = 60
SCREENSHOT_MAX_HEIGHT = 8000
WAIT_MAX_MS = 10_000
_NOTE_TEXT_CHARS = 200
_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")
_REF = re.compile(r"^e\d+$")
_SCROLL = {"down": (0, 1), "up": (0, -1), "right": (1, 0), "left": (-1, 0)}
# Input types a sign-in value may go into. A password only ever goes into a
# password field, never into one that shows or publishes it.
_LOGIN_FIELD_TYPES = {
    "username": {"text", "email", "tel", "number"},
    "password": {"password"},
    "otp": {"text", "tel", "number", "password"},
}
LOGIN_IN_URL = (
    "This site's login form sends credentials in the URL; not filling it for safety."
)
# Bot checks (Cloudflare, CAPTCHAs): the model must stop, never try to pass them.
_CHALLENGE_TITLE = re.compile(
    r"just a moment|attention required|verify(ing)? you are (a )?human|are you a robot|"
    r"checking your browser|ddos-guard|human verification", re.I,
)
_CHALLENGE_STATUS = {403, 429, 503}
# Visible CAPTCHA iframes anywhere; with a 403/429/503, the usual challenge markup.
_CHALLENGE_SCRIPT = r"""(blockedStatus) => {
  const seen = (el) => el.offsetWidth > 1 && el.offsetHeight > 1;
  const captcha = new RegExp(["challenges\\.cloudflare\\.com", "hcaptcha\\.com",
    "recaptcha/(api2|enterprise)/(anchor|bframe)", "arkoselabs", "funcaptcha"].join("|"), "i");
  for (const f of document.querySelectorAll("iframe")) {
    const src = f.getAttribute("src") || "";
    if (captcha.test(src) && !/size=invisible/.test(src) && seen(f)) return true;
  }
  if (!blockedStatus) return false;
  return !!document.querySelector(
    "#challenge-form, #cf-challenge-running, #challenge-running, .cf-turnstile, "
    + ".g-recaptcha, .h-captcha, [data-sitekey], #px-captcha")
    || /captcha|verify you are human|cf-chl|unusual traffic/i.test(document.body?.innerText || "");
}"""


class BrowserCommandError(Exception):
    """A command the model can fix (stale ref, bad argument, ...)."""


class BrowserLostError(Exception):
    """The browser went away mid-session (the browser service restarted)."""


class BrowserEngine:
    def __init__(
        self,
        *,
        downloads_dir: str,
        headless: bool = True,
        viewport: tuple[int, int] = (1280, 800),
        navigation_timeout_s: float = 30.0,
        user_data_dir: str = "",
        allow_localhost: bool = False,
        allowed_domains: tuple[str, ...] = (),
        blocked_domains: tuple[str, ...] = (),
        launch_args: tuple[str, ...] = (),
        channel: str = "",
        driver: BrowserDriver | None = None,
        passwords: Any = None,
    ) -> None:
        # A SecretScrubber (safety.py) that knows the passwords typed in here.
        self.passwords = passwords
        self._login_in_url = False
        self.driver = driver or LocalDriver()
        self.lost = False
        self.launch_args = list(launch_args)
        self.channel = channel
        self.policy = UrlPolicy(
            allow_localhost=allow_localhost,
            allowed_domains=tuple(allowed_domains),
            blocked_domains=tuple(blocked_domains),
        )
        self._blocked_noted: set[str] = set()
        self.downloads_dir = downloads_dir
        self.headless = headless
        self.viewport = viewport
        self.navigation_timeout_s = navigation_timeout_s
        self.user_data_dir = user_data_dir
        self.console: deque[dict[str, Any]] = deque(maxlen=CONSOLE_BUFFER)
        self.network: deque[dict[str, Any]] = deque(maxlen=NETWORK_BUFFER)
        self.page: Any = None
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._notes: list[str] = []
        self._pending_downloads: list[Any] = []

    # ----- lifecycle ---------------------------------------------------- #

    def start(self) -> None:
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        context_options = {
            "viewport": {"width": self.viewport[0], "height": self.viewport[1]},
            "accept_downloads": True,
        }
        self._browser, self._context = self.driver.open(
            self._playwright, headless=self.headless, launch_args=self.launch_args,
            channel=self.channel, user_data_dir=self.user_data_dir,
            context_options=context_options,
        )
        if self._browser is not None:
            self._browser.on("disconnected", self._on_disconnected)
        # Every request from every page goes through the URL policy.
        self._context.route("**/*", self._on_route)
        self._context.set_default_navigation_timeout(self.navigation_timeout_s * 1000)
        self._context.set_default_timeout(
            min(ACTION_TIMEOUT_S, self.navigation_timeout_s) * 1000
        )
        self.page = self._context.pages[0] if self._context.pages else self._context.new_page()
        for page in self._context.pages:
            self._watch(page)
        # Registered after the first page exists, so only later tabs are noted.
        self._context.on("page", self._on_new_page)

    def close(self) -> list[str]:
        """Close everything; returns the errors met along the way (if any).
        Safe to call more than once."""
        errors: list[str] = []
        for name, closer in (
            ("context", self._context and self._context.close),
            ("browser", self._browser and self._browser.close),
            ("playwright", self._playwright and self._playwright.stop),
        ):
            if not closer:
                continue
            try:
                closer()
            except Exception as exc:  # report, keep closing the rest
                errors.append(f"{name}: {exc}")
        self._context = self._browser = self._playwright = self.page = None
        return errors

    # ----- commands ----------------------------------------------------- #

    def navigate(self, url: str) -> dict[str, Any]:
        page = self._require_page()
        if url == "back":
            response = page.go_back(wait_until="domcontentloaded")
        elif url == "forward":
            response = page.go_forward(wait_until="domcontentloaded")
        else:
            self._check_url(url)
            response = page.goto(url, wait_until="domcontentloaded")
        self._check_landed(page)
        status = response.status if response is not None else None
        self._note_bot_check(page, status)
        return {"url": page.url, "title": page.title(), "status": status}

    # ----- reading ------------------------------------------------------- #

    def snapshot(self, selector: str | None = None, max_depth: int | None = None) -> dict:
        page = self._prepared_page()
        result = page.evaluate(
            "([s, d, m]) => window.__terno.snapshot(s, d, m)",
            [selector, max_depth, SNAPSHOT_MAX_CHARS],
        )
        if result.get("error"):
            raise BrowserCommandError(result["error"])
        self._note_bot_check(page, None)
        return {"url": page.url, "title": page.title(), **result}

    def get_text(self) -> dict:
        page = self._prepared_page()
        result = page.evaluate("(m) => window.__terno.mainText(m)", TEXT_MAX_CHARS)
        return {"url": page.url, "title": page.title(), **result}

    def find(self, query: str) -> list[str]:
        if not query.strip():
            raise BrowserCommandError("find needs a non-empty query.")
        page = self._prepared_page()
        return page.evaluate("([q, n]) => window.__terno.find(q, n)", [query, FIND_LIMIT])

    def describe(self, ref: str | None = None, x: float | None = None,
                 y: float | None = None, focused: bool = False) -> dict | None:
        """Role, name and form submit labels of the element a ref, a point or
        the keyboard focus points at (used by the safety checks)."""
        if ref is not None:
            self._check_ref(ref)
        return self._prepared_page().evaluate(
            "([r, x, y, f]) => window.__terno.describe(r, x, y, f)", [ref, x, y, focused]
        )

    def screenshot(self, full_page: bool = False, ref: str | None = None) -> dict:
        """JPEG as base64, downscaled by Chromium itself (no image library)."""
        page = self._require_page()
        if ref:
            box = self._locate(ref).bounding_box()
            if box is None:
                raise BrowserCommandError(f"Element {ref} is not visible.")
            clip = {"x": box["x"], "y": box["y"], "width": box["width"], "height": box["height"]}
            beyond = False
        else:
            size = page.evaluate(
                "() => ({w: innerWidth, h: innerHeight, x: scrollX, y: scrollY,"
                " fullH: document.documentElement.scrollHeight})"
            )
            height = min(size["fullH"], SCREENSHOT_MAX_HEIGHT) if full_page else size["h"]
            top = 0 if full_page else size["y"]
            clip = {"x": size["x"], "y": top, "width": size["w"], "height": height}
            beyond = full_page
        clip["scale"] = min(1.0, SCREENSHOT_MAX_WIDTH / max(clip["width"], 1))
        cdp = page.context.new_cdp_session(page)
        try:
            shot = cdp.send(
                "Page.captureScreenshot",
                {
                    "format": "jpeg",
                    "quality": SCREENSHOT_QUALITY,
                    "clip": clip,
                    "captureBeyondViewport": beyond,
                },
            )
        finally:
            cdp.detach()
        return {
            "data": shot["data"],
            "width": round(clip["width"] * clip["scale"]),
            "height": round(clip["height"] * clip["scale"]),
        }

    def console_entries(self, pattern: str | None = None) -> list[dict]:
        return _recent(self.console, pattern, ("type", "text"))

    def network_entries(self, pattern: str | None = None) -> list[dict]:
        return _recent(self.network, pattern, ("method", "url", "status", "type"))

    # ----- acting -------------------------------------------------------- #

    def click(self, ref: str | None = None, x: float | None = None,
              y: float | None = None) -> dict:
        before = self._where()
        if ref:
            self._locate(ref).click()
        elif x is not None and y is not None:
            self._require_page().mouse.click(x, y)
        else:
            raise BrowserCommandError("click needs a ref, or both x and y.")
        return self._changes(before)

    def type(self, ref: str, text: str, submit: bool = False) -> dict:
        before = self._where()
        target = self._locate(ref)
        target.fill(text)
        if submit:
            target.press("Enter")
        return self._changes(before)

    def login_origin(self, refs: dict[str, str], submit_ref: str | None = None) -> str:
        """Check the sign-in fields (``refs``: field name -> ref) and return
        the origin of the page they are on."""
        origin = _origin(self._require_page().url)
        if not origin:
            raise BrowserCommandError("This page has no web address to sign in to.")
        self._login_elements(origin, refs, submit_ref)
        return origin

    def fill_login(self, origin: str, refs: dict[str, str], values: dict[str, str],
                   submit_ref: str | None = None) -> dict:
        """Type ``values`` into the fields if the page is still on ``origin``.
        Empties ``values``; no error or result ever contains them."""
        self._login_in_url = False
        try:
            before = self._where()
            # Handles belong to this document: after a navigation they fail
            # instead of finding a look-alike field on the new page.
            fields, submit = self._login_elements(origin, refs, submit_ref)
            if self.passwords is not None and "password" in values:
                self.passwords.remember([values["password"]])
            try:
                for name, element in fields.items():
                    element.evaluate(MARK_SECRET_SCRIPT)
                    self._check_login_field(name, element, origin)
                    element.fill(values[name])
                if submit is not None:
                    submit.click()
            except Exception:
                _empty(fields.values())
                # "from None": Playwright's message can quote what was typed.
                raise BrowserCommandError(
                    "could not fill in the sign-in form (the page changed or a field "
                    "can't be edited); take a new browser_snapshot."
                ) from None
        finally:
            values.clear()
        self._changes(before)
        if self._login_in_url:
            _empty(fields.values())
            raise BrowserCommandError(LOGIN_IN_URL)
        page = self._require_page()
        parts = urlsplit(page.url)
        return {"url": f"{_origin(page.url)}{parts.path}", "origin": _origin(page.url),
                "title": page.title()}

    def takeover(self, control: TakeoverController) -> dict:
        return run_takeover(self, control)

    def _login_elements(self, origin: str, refs: dict[str, str],
                        submit_ref: str | None) -> tuple[dict[str, Any], Any]:
        found = {name: self._locate(ref).element_handle() for name, ref in refs.items()}
        for name, element in found.items():
            self._check_login_field(name, element, origin)
        submit = self._locate(submit_ref).element_handle() if submit_ref else None
        for element in found.values():
            form = element.evaluate(LOGIN_FORM_SCRIPT, submit)
            if form["otherForm"]:
                raise BrowserCommandError("submit_ref is not a button of the sign-in form.")
            # No method at all usually means the page's own script sends the form;
            # if it doesn't, _on_route stops the password from leaving in a URL.
            if form["method"] == "get":
                raise BrowserCommandError(LOGIN_IN_URL)
        return found, submit

    @staticmethod
    def _check_login_field(name: str, element: Any, origin: str) -> None:
        try:
            info = element.evaluate(FIELD_SCRIPT)
        except Exception:
            info = {"origin": None}
        if info["origin"] != origin:
            raise BrowserCommandError(
                f"The page is no longer on {origin}, so nothing was typed; "
                "take a new browser_snapshot."
            )
        if info["tag"] != "INPUT" or info["type"] not in _LOGIN_FIELD_TYPES[name]:
            raise BrowserCommandError(f"The {name} ref is not a {name} field.")

    def press(self, key: str) -> dict:
        before = self._where()
        self._require_page().keyboard.press(key)
        return self._changes(before)

    def scroll(self, direction: str = "down", amount: int | None = None,
               ref: str | None = None) -> dict:
        page = self._require_page()
        if ref:
            self._locate(ref).scroll_into_view_if_needed()
        else:
            if direction not in _SCROLL:
                raise BrowserCommandError("direction must be up, down, left or right.")
            dx, dy = _SCROLL[direction]
            step = amount or int(self.viewport[1] * 0.8)
            page.mouse.move(self.viewport[0] / 2, self.viewport[1] / 2)
            page.mouse.wheel(dx * step, dy * step)
            page.wait_for_timeout(150)
        return page.evaluate(
            "() => ({x: Math.round(scrollX), y: Math.round(scrollY),"
            " maxY: document.documentElement.scrollHeight - innerHeight})"
        )

    def select(self, ref: str, value: str) -> dict:
        before = self._where()
        target = self._locate(ref)
        try:
            target.select_option(value=value, timeout=2000)
        except Exception:
            target.select_option(label=value)
        return self._changes(before)

    def hover(self, ref: str) -> dict:
        before = self._where()
        self._locate(ref).hover()
        return self._changes(before)

    def tabs(self, action: str = "list", tab_id: int | None = None,
             url: str | None = None) -> dict:
        pages = self._context.pages
        if action == "new":
            if url:
                self._check_url(url)
            self.page = self._context.new_page()
            if url:
                response = self.page.goto(url, wait_until="domcontentloaded")
                self._check_landed(self.page)
                self._note_bot_check(self.page, response.status if response else None)
        elif action in ("switch", "close"):
            index = self._tab_index(tab_id, pages)
            if action == "switch":
                self.page = pages[index]
                self.page.bring_to_front()
                self._note_bot_check(self.page, None)
            else:
                pages[index].close()
                remaining = self._context.pages
                if self.page.is_closed():
                    self.page = remaining[-1] if remaining else self._context.new_page()
        elif action != "list":
            raise BrowserCommandError("action must be list, new, switch or close.")
        # A tab this command opened itself is not news.
        self._notes = [n for n in self._notes if not n.startswith("A new tab opened")]
        return {
            "tabs": [
                {"id": i, "url": p.url, "title": p.title(), "active": p is self.page}
                for i, p in enumerate(self._context.pages)
            ]
        }

    def evaluate(self, js: str) -> str:
        value = self._require_page().evaluate(js)
        text = json.dumps(value, default=str, ensure_ascii=False)
        if len(text) > EVAL_MAX_CHARS:
            text = text[:EVAL_MAX_CHARS] + f"... [{len(text) - EVAL_MAX_CHARS} more chars]"
        return text

    def wait(self, kind: str, value: str = "") -> dict:
        page = self._require_page()
        if kind == "load":
            page.wait_for_load_state("load")
        elif kind == "selector":
            page.wait_for_selector(value, state="visible")
        elif kind == "text":
            page.get_by_text(value).first.wait_for(state="visible")
        elif kind == "ms":
            try:
                ms = int(value)
            except ValueError:
                raise BrowserCommandError("ms needs a whole number of milliseconds.") from None
            page.wait_for_timeout(max(0, min(ms, WAIT_MAX_MS)))
        else:
            raise BrowserCommandError("wait kind must be selector, text, load or ms.")
        return {"url": page.url, "title": page.title()}

    def status(self) -> dict[str, Any]:
        page = self._require_page()
        return {"url": page.url, "title": page.title(), "tabs": len(self._context.pages)}

    def take_notes(self) -> list[str]:
        """Notes since the last call. Downloads are saved here, outside the
        event handler, because saving blocks until the file is complete."""
        for download in self._pending_downloads:
            self._save_download(download)
        self._pending_downloads.clear()
        notes, self._notes = self._notes, []
        self._blocked_noted.clear()
        return notes

    # ----- events ------------------------------------------------------- #

    def _watch(self, page: Any) -> None:
        page.on("dialog", self._on_dialog)
        page.on("console", lambda message: self._on_console(page, message))
        page.on("pageerror", lambda error: self._on_page_error(page, error))
        page.on("response", self._on_response)
        page.on("requestfailed", self._on_request_failed)
        page.on("download", self._pending_downloads.append)

    def _on_new_page(self, page: Any) -> None:
        self._watch(page)
        self._notes.append(f"A new tab opened (now {len(self._context.pages)} tabs).")

    def _on_dialog(self, dialog: Any) -> None:
        # A dialog left open blocks the page. "beforeunload" is accepted so the
        # navigation that raised it can go ahead; every other kind is dismissed.
        message = _clip(dialog.message)
        if dialog.type == "beforeunload":
            dialog.accept()
            self._notes.append("Accepted a 'leave this page?' dialog.")
        else:
            dialog.dismiss()
            self._notes.append(f"Dismissed a {dialog.type} dialog: {message!r}")

    def _on_console(self, page: Any, message: Any) -> None:
        self.console.append({"type": message.type, "text": message.text, "url": page.url})

    def _on_page_error(self, page: Any, error: Any) -> None:
        self.console.append({"type": "pageerror", "text": str(error), "url": page.url})

    def _on_response(self, response: Any) -> None:
        request = response.request
        self.network.append(
            {
                "method": request.method,
                "url": response.url,
                "status": response.status,
                "type": request.resource_type,
            }
        )

    def _on_request_failed(self, request: Any) -> None:
        self.network.append(
            {
                "method": request.method,
                "url": request.url,
                "status": f"failed: {request.failure}",
                "type": request.resource_type,
            }
        )

    # ----- helpers ------------------------------------------------------ #

    def _save_download(self, download: Any) -> None:
        name = _UNSAFE_FILENAME.sub("_", download.suggested_filename) or "download"
        os.makedirs(self.downloads_dir, exist_ok=True)
        path = _unique_path(os.path.join(self.downloads_dir, name))
        try:
            download.save_as(path)
        except Exception as exc:
            self._notes.append(f"A download ({name}) failed: {exc}")
            return
        self._notes.append(f"Downloaded {name} to {path}.")

    def _check_url(self, url: str) -> None:
        reason = self.policy.check(url)
        if reason:
            raise BrowserCommandError(f"Blocked {url}: {reason}.")

    def _check_landed(self, page: Any) -> None:
        message = self._leave_if_blocked(page)
        if message:
            raise BrowserCommandError(message)

    def _note_bot_check(self, page: Any, status: int | None) -> None:
        try:
            found = bool(_CHALLENGE_TITLE.search(page.title() or "")) or page.evaluate(
                _CHALLENGE_SCRIPT, status in _CHALLENGE_STATUS
            )
        except Exception:
            return  # page went away mid-check; the next command will see it
        if found:
            host = urlsplit(page.url).hostname or page.url
            self._notes.append(f"Bot check detected at {host} — stop; don't retry or bypass.")

    def _leave_if_blocked(self, page: Any) -> str | None:
        """Playwright's routing does not see redirect hops, so a redirect can
        land on a blocked address. Leave it before the model can read it."""
        reason = self.policy.check(page.url)
        if not reason or page.url.startswith("chrome-error://"):
            return None
        landed = page.url
        page.goto("about:blank")
        return f"Redirected to blocked {_clip(landed)}: {reason}; left the page."

    def _on_route(self, route: Any) -> None:
        url = route.request.url
        if url.split(":", 1)[0].lower() in ("data", "blob"):
            route.continue_()
            return
        if self._sends_password(route.request):
            self._login_in_url = True
            # "aborted" leaves the page as it is; others show an error page at this URL.
            route.abort("aborted")
            self._notes.append(LOGIN_IN_URL)
            return
        reason = self.policy.check(url)
        if reason is None:
            route.continue_()
            return
        route.abort("blockedbyclient")
        if reason not in self._blocked_noted:  # once per reason per tool call
            self._blocked_noted.add(reason)
            self._notes.append(f"Blocked a request to {_clip(url)}: {reason}.")

    def _sends_password(self, request: Any) -> bool:
        """A page load whose query holds a password from a sign-in card."""
        if self.passwords is None or not request.is_navigation_request():
            return False
        query = urlsplit(request.url).query
        return self.passwords.scrub(query) != query

    def _prepared_page(self) -> Any:
        page = self._require_page()
        page.evaluate(PAGE_SCRIPT)
        return page

    def _check_ref(self, ref: str) -> None:
        if not isinstance(ref, str) or not _REF.match(ref):
            raise BrowserCommandError(f"{ref!r} is not a ref; refs look like e12.")

    def _locate(self, ref: str) -> Any:
        self._check_ref(ref)
        locator = self._require_page().locator(f'[{REF_ATTR}="{ref}"]')
        if locator.count() == 0:
            raise BrowserCommandError(
                f"No element with ref {ref} on this page; take a new browser_snapshot."
            )
        return locator.first

    def _where(self) -> tuple[str, str, int]:
        page = self._require_page()
        return page.url, page.title(), len(self._context.pages)

    def _changes(self, before: tuple[str, str, int]) -> dict:
        """What an action changed, after letting a navigation it started settle."""
        page = self._require_page()
        page.wait_for_timeout(150)
        try:
            page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass  # still loading; the model can wait or snapshot
        blocked = self._leave_if_blocked(page)
        if blocked:
            self._notes.append(blocked)
        self._note_bot_check(page, None)
        url, title, _tabs = self._where()
        changed: dict[str, Any] = {}
        if url != before[0]:
            changed["url"] = url
        if title != before[1]:
            changed["title"] = title
        return changed

    def _tab_index(self, tab_id: int | None, pages: list) -> int:
        if tab_id is None:
            return pages.index(self.page)
        if not 0 <= tab_id < len(pages):
            raise BrowserCommandError(f"No tab {tab_id}; there are {len(pages)} tabs.")
        return tab_id

    def _on_disconnected(self, _browser: Any = None) -> None:
        self.lost = True

    def connection_lost(self) -> bool:
        """The browser (service) went away. Playwright may not have noticed yet
        (no event, ``is_connected()`` still true), so ask it something."""
        if self.lost or self._context is None:
            return self.lost
        try:
            self._context.cookies()
        except Exception:
            self.lost = True
        return self.lost

    def _require_page(self) -> Any:
        if self.lost:
            raise BrowserLostError("The browser connection was lost.")
        if self.page is None:
            raise RuntimeError("The browser is not running.")
        if self.page.is_closed():
            pages = self._context.pages
            self.page = pages[-1] if pages else self._context.new_page()
            self._notes.append("The active tab was closed; switched to another tab.")
        return self.page


def _empty(fields: Any) -> None:
    for element in fields:
        try:
            element.fill("", timeout=1000)
        except Exception:
            pass  # gone with its page


def _origin(url: str) -> str:
    """scheme://host[:port] of a web page, or "" for anything else."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme in ("http", "https") else ""


def _recent(entries: deque, pattern: str | None, fields: tuple[str, ...]) -> list[dict]:
    """The newest ``LOG_LIMIT`` entries whose fields match ``pattern``."""
    try:
        rx = re.compile(pattern, re.I) if pattern else None
    except re.error as exc:
        raise BrowserCommandError(f"invalid regex: {exc}") from None
    picked = [
        e for e in entries
        if rx is None or rx.search(" ".join(str(e.get(f, "")) for f in fields))
    ]
    return picked[-LOG_LIMIT:]


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    if len(text) <= _NOTE_TEXT_CHARS:
        return text
    return text[:_NOTE_TEXT_CHARS] + "..."


def _unique_path(path: str) -> str:
    stem, ext = os.path.splitext(path)
    candidate, n = path, 1
    while os.path.exists(candidate):
        candidate = f"{stem}-{n}{ext}"
        n += 1
    return candidate
