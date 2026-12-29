"""The browser tools the model calls.

Each tool is a thin wrapper: check arguments, send one command to the
browser session, and turn the result into compact text. They share these
rules to keep tokens down:

- Pages are read through ``browser_snapshot`` (an accessibility tree with
  ``[ref=eN]`` ids), never raw HTML; actions take those refs.
- An action returns only what it changed (new URL or title), not the page.
- Dialogs, new tabs and downloads arrive as short notes on the next result.

All tools sit in the deferred ``browser`` group (``tool_search`` with
``server:browser``) and none is parallel-safe: one browser, one action at a
time.
"""

from __future__ import annotations

import base64
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from terno_agent.core.exceptions import ToolError
from terno_agent.core.messages import ImagePart
from terno_agent.core.tool import ToolOutput, ToolSchema
from terno_agent.skills.manager import Skill, parse_skill_file
from terno_agent.tools.browser.engine import SNAPSHOT_MAX_CHARS
from terno_agent.tools.browser.safety import wrap_untrusted
from terno_agent.tools.browser.session import BrowserSession

logger = logging.getLogger(__name__)

SCREENSHOT_DIR = ".terno/screenshots"
# A query string (or fragment) longer than this is shown as "?…": tracking and
# session parameters cost tokens and rarely matter; refs act on the element.
URL_TAIL_MAX = 40
_URL_TAIL = re.compile(r"(https?://[^\s?#\"'<>]+)([?#][^\s\"'<>]*)")
LOGIN_UNAVAILABLE = (
    "Secure sign-in is only available in the Terno web chat. Tell the user to run this "
    "request from the Terno web app; never ask for credentials in chat."
)
TAKEOVER_UNAVAILABLE = (
    "Live browser takeover is only available in the Terno web chat. Tell the user to run "
    "this request from the Terno web app; never ask for credentials in chat."
)
TAKEOVER_USE_LOGIN = (
    "Live browser takeover isn't available here. If this is a sign-in form, use "
    "browser_request_login; never ask for credentials in chat."
)
AFTER_TAKEOVER = "Take a snapshot before continuing the user's original task."
_REF = {"type": "string", "description": "Element ref from browser_snapshot, e.g. 'e12'."}


class _BrowserTool:
    server = "browser"
    name = ""
    description = ""
    parameters: dict[str, Any] = {"type": "object", "properties": {}}

    def __init__(self, session: BrowserSession) -> None:
        self.session = session

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(name=self.name, description=self.description, parameters=self.parameters)

    def run(self, **kwargs: Any) -> str | ToolOutput:
        try:
            output = self.execute(**kwargs)
            notes = self.session.take_notes()
        except ToolError as exc:
            message = self._scrub(str(exc))
            if message == str(exc):
                raise
            raise ToolError(message) from None
        suffix = ""
        if notes:
            suffix = "\nNotes:\n" + "\n".join(f"- {note}" for note in notes)
        # Titles, page text, dialog messages: all of it comes from the page.
        if isinstance(output, ToolOutput):
            text = shorten_urls(self._scrub(output.text + suffix))
            return ToolOutput(text=wrap_untrusted(text), images=output.images)
        return wrap_untrusted(shorten_urls(self._scrub(output + suffix)))

    def _scrub(self, text: str) -> str:
        """Without any password or code the user entered in a sign-in card."""
        secrets = getattr(self.session, "secrets", None)
        return secrets.scrub(text) if secrets is not None else text

    def execute(self, **kwargs: Any) -> str | ToolOutput:  # pragma: no cover
        raise NotImplementedError


class BrowserNavigateTool(_BrowserTool):
    name = "browser_navigate"
    description = "Open a URL in the browser, or go 'back' / 'forward'."
    parameters = {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "URL, 'back' or 'forward'."}},
        "required": ["url"],
    }

    def execute(self, **kwargs: Any) -> str:
        url = _required(kwargs, "url")
        result = self.session.call("navigate", url=url)
        status = f" (HTTP {result['status']})" if result.get("status") else ""
        return f"At {_page(result)}{status}"


class BrowserSnapshotTool(_BrowserTool):
    name = "browser_snapshot"
    description = (
        "Read the page as an accessibility tree; actionable elements carry "
        "[ref=eN] ids for the other browser tools. The main way to see a page."
    )
    parameters = {
        "type": "object",
        "properties": {
            "selector": {"type": "string", "description": "CSS selector to read only part."},
            "max_depth": {"type": "integer", "description": "Stop below this nesting level."},
        },
    }

    def execute(self, **kwargs: Any) -> str:
        result = self.session.call(
            "snapshot", selector=kwargs.get("selector") or None,
            max_depth=_optional_int(kwargs, "max_depth"),
        )
        body = result["text"] or "(nothing visible)"
        text = f"Page: {_page(result)}\n{body}"
        if result.get("truncated"):
            text += (
                f"\n[truncated at {SNAPSHOT_MAX_CHARS} chars; use a selector or max_depth, "
                "or browser_find]"
            )
        return text


class BrowserGetTextTool(_BrowserTool):
    name = "browser_get_text"
    description = "Readable main text of the page (article-style), without markup."
    parameters = {"type": "object", "properties": {}}

    def execute(self, **kwargs: Any) -> str:
        result = self.session.call("get_text")
        text = f"Page: {_page(result)}\n{result['text'] or '(no text)'}"
        if result["total"] > len(result["text"]):
            text += f"\n[showing {len(result['text'])} of {result['total']} chars]"
        return text


class BrowserFindTool(_BrowserTool):
    name = "browser_find"
    description = "Find elements by visible text, label or role; returns their refs."
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Text to look for."}},
        "required": ["query"],
    }

    def execute(self, **kwargs: Any) -> str:
        query = _required(kwargs, "query")
        hits = self.session.call("find", query=query)
        return "\n".join(hits) if hits else f"(no elements match {query!r})"


class BrowserClickTool(_BrowserTool):
    name = "browser_click"
    description = "Click an element by ref, or a point by x and y (CSS pixels)."
    parameters = {
        "type": "object",
        "properties": {
            "ref": _REF,
            "x": {"type": "number"},
            "y": {"type": "number"},
        },
    }

    def execute(self, **kwargs: Any) -> str:
        ref = kwargs.get("ref") or None
        changed = self.session.call("click", ref=ref, x=kwargs.get("x"), y=kwargs.get("y"))
        target = ref or f"({kwargs.get('x')}, {kwargs.get('y')})"
        return f"Clicked {target}.{_changed(changed)}"


class BrowserTypeTool(_BrowserTool):
    name = "browser_type"
    description = "Replace the text in a field; optionally press Enter to submit."
    parameters = {
        "type": "object",
        "properties": {
            "ref": _REF,
            "text": {"type": "string"},
            "submit": {"type": "boolean", "description": "Press Enter after typing."},
        },
        "required": ["ref", "text"],
    }

    def execute(self, **kwargs: Any) -> str:
        ref = _required(kwargs, "ref")
        text = str(kwargs.get("text", ""))
        submit = bool(kwargs.get("submit"))
        changed = self.session.call("type", ref=ref, text=text, submit=submit)
        # The typed text is never echoed back: it may be a password.
        enter = " and pressed Enter" if submit else ""
        return f"Typed {len(text)} characters into {ref}{enter}.{_changed(changed)}"


class BrowserRequestLoginTool(_BrowserTool):
    name = "browser_request_login"
    description = (
        "Ask the user to sign in on this page. They type into a secure card; you "
        "never see the values. Pass the refs of the fields shown."
    )
    parameters = {
        "type": "object",
        "properties": {
            "username_ref": {"type": "string"},
            "password_ref": {"type": "string"},
            "otp_ref": {"type": "string", "description": "One-time code field."},
            "submit_ref": {"type": "string", "description": "Button to click after."},
        },
    }

    @property
    def _ask(self) -> Any:
        return getattr(getattr(self.session, "config", None), "on_credentials_request", None)

    def run(self, **kwargs: Any) -> str | ToolOutput:
        if self._ask is None:
            return LOGIN_UNAVAILABLE  # our own instruction, so not wrapped as page content
        return super().run(**kwargs)

    def execute(self, **kwargs: Any) -> str:
        refs = {
            name: str(kwargs[f"{name}_ref"])
            for name in ("username", "password", "otp") if kwargs.get(f"{name}_ref")
        }
        if not refs:
            raise ToolError("Pass the ref of at least one sign-in field.")
        submit_ref = kwargs.get("submit_ref") or None
        origin = self.session.call("login_origin", refs=refs, submit_ref=submit_ref)
        try:
            with self.session.held_open():
                answer = self._ask(origin, list(refs))
        except Exception:
            logger.exception("The sign-in request failed")
            answer = None
        if not answer or not all(isinstance(answer.get(n), str) and answer[n] for n in refs):
            return "Login cancelled. Don't ask again; ask the user how to continue."
        values = {name: answer[name] for name in refs}
        answer = None
        # The username stays readable: pages show it as ordinary content.
        self.session.secrets.remember(values[n] for n in ("password", "otp") if n in values)
        try:
            page = self.session.call(
                "fill_login", origin=origin, refs=refs, values=values, submit_ref=submit_ref)
        finally:
            values.clear()
        if submit_ref is None:
            return f"Filled in the sign-in fields; not submitted yet. At {_login_page(page)}"
        return (
            f"Sign-in submitted; now at {_login_page(page)}. "
            "Take a snapshot to see whether it worked."
        )


class BrowserRequestTakeoverTool(_BrowserTool):
    name = "browser_request_takeover"
    description = (
        "Hand the live browser to the user for any login, sign-up, OAuth, 2FA or CAPTCHA "
        "page. They act on it and hand it back; you see nothing meanwhile."
    )
    parameters = {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "What the user should do, in a sentence."}
        },
        "required": ["reason"],
    }

    def run(self, **kwargs: Any) -> str | ToolOutput:
        config = getattr(self.session, "config", None)
        ask = getattr(config, "on_takeover_request", None)
        if ask is None:
            has_card = getattr(config, "on_credentials_request", None) is not None
            return TAKEOVER_USE_LOGIN if has_card else TAKEOVER_UNAVAILABLE
        reason = _clip(_required(kwargs, "reason"), 300)

        def host(control: Any) -> str | None:
            try:
                return ask(reason, control)
            except Exception:
                logger.exception("The browser takeover failed")
                return None

        answer, page = self.session.takeover(host)
        # Notes (a download, say) stay queued: this result holds nothing else.
        if answer != "done":
            return "Takeover cancelled"
        where = wrap_untrusted(self._scrub(f"User finished; now at {_login_page(page)}."))
        # Our own instruction, so outside the page content the model must not obey.
        return f"{where}\n{AFTER_TAKEOVER}"


class BrowserPressTool(_BrowserTool):
    name = "browser_press"
    description = "Press a key or chord, e.g. 'Enter', 'Escape', 'Control+A'."
    parameters = {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
    }

    def execute(self, **kwargs: Any) -> str:
        key = _required(kwargs, "key")
        changed = self.session.call("press", key=key)
        return f"Pressed {key}.{_changed(changed)}"


class BrowserScrollTool(_BrowserTool):
    name = "browser_scroll"
    description = "Scroll the page (default: down most of a screen), or bring a ref into view."
    parameters = {
        "type": "object",
        "properties": {
            "direction": {"type": "string", "enum": ["down", "up", "left", "right"]},
            "amount": {"type": "integer", "description": "Pixels."},
            "ref": _REF,
        },
    }

    def execute(self, **kwargs: Any) -> str:
        pos = self.session.call(
            "scroll", direction=kwargs.get("direction") or "down",
            amount=_optional_int(kwargs, "amount"), ref=kwargs.get("ref") or None,
        )
        return f"Scrolled to y={pos['y']} of {max(pos['maxY'], 0)} (x={pos['x']})."


class BrowserSelectTool(_BrowserTool):
    name = "browser_select"
    description = "Choose an option in a dropdown by its value or visible label."
    parameters = {
        "type": "object",
        "properties": {"ref": _REF, "value": {"type": "string"}},
        "required": ["ref", "value"],
    }

    def execute(self, **kwargs: Any) -> str:
        ref, value = _required(kwargs, "ref"), _required(kwargs, "value")
        changed = self.session.call("select", ref=ref, value=value)
        return f"Selected {value!r} in {ref}.{_changed(changed)}"


class BrowserHoverTool(_BrowserTool):
    name = "browser_hover"
    description = "Move the mouse over an element (opens hover menus)."
    parameters = {"type": "object", "properties": {"ref": _REF}, "required": ["ref"]}

    def execute(self, **kwargs: Any) -> str:
        ref = _required(kwargs, "ref")
        changed = self.session.call("hover", ref=ref)
        return f"Hovering {ref}.{_changed(changed)}"


def screenshot_folder(session) -> Path:
    """The folder screenshots go to: ``config.screenshots_dir`` if set (relative
    to the workdir), else ``SCREENSHOT_DIR`` under the workdir."""
    configured = getattr(getattr(session, "config", None), "screenshots_dir", "") or SCREENSHOT_DIR
    path = Path(configured).expanduser()
    return path if path.is_absolute() else session.workdir / path


class BrowserScreenshotTool(_BrowserTool):
    name = "browser_screenshot"
    description = (
        "Screenshot of the viewport, the full page, or one element. Costs far "
        "more tokens than browser_snapshot; use it when layout or visuals matter."
    )
    parameters = {
        "type": "object",
        "properties": {"full_page": {"type": "boolean"}, "ref": _REF},
    }
    # Set False when the model can't receive images: the result then says so.
    model_sees_images = True

    def execute(self, **kwargs: Any) -> ToolOutput | str:
        shot = self.session.call(
            "screenshot", full_page=bool(kwargs.get("full_page")), ref=kwargs.get("ref") or None
        )
        folder = screenshot_folder(self.session)
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex[:10]}.jpg"
        path = folder / name
        path.write_bytes(base64.b64decode(shot["data"]))
        if not self.model_sees_images:
            return (
                f"Image saved to {path}; not visible to you — describe the page with "
                "browser_snapshot/get_text instead. Don't claim to have seen it."
            )
        image = ImagePart(attachment_id=name, filename=name, mime_type="image/jpeg", path=path)
        return ToolOutput(
            text=f"Screenshot {shot['width']}x{shot['height']} saved to {path}.",
            images=(image,),
        )


class BrowserTabsTool(_BrowserTool):
    name = "browser_tabs"
    description = "List, open, switch or close tabs."
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "new", "switch", "close"]},
            "id": {"type": "integer", "description": "Tab id from the list (switch/close)."},
            "url": {"type": "string", "description": "URL to open (new)."},
        },
        "required": ["action"],
    }

    def execute(self, **kwargs: Any) -> str:
        result = self.session.call(
            "tabs", action=kwargs.get("action") or "list",
            tab_id=_optional_int(kwargs, "id"), url=kwargs.get("url") or None,
        )
        return "\n".join(
            f"{'*' if t['active'] else ' '} {t['id']}: {_page(t)}" for t in result["tabs"]
        )


class BrowserConsoleTool(_BrowserTool):
    name = "browser_console"
    description = "Recent console messages and page errors, optionally filtered by regex."
    parameters = {"type": "object", "properties": {"pattern": {"type": "string"}}}

    def execute(self, **kwargs: Any) -> str:
        entries = self.session.call("console_entries", pattern=kwargs.get("pattern") or None)
        if not entries:
            return "(no console messages)"
        return "\n".join(f"[{e['type']}] {_clip(e['text'], 300)}" for e in entries)


class BrowserNetworkTool(_BrowserTool):
    name = "browser_network"
    description = "Recent network requests (status, method, URL), optionally filtered by regex."
    parameters = {"type": "object", "properties": {"pattern": {"type": "string"}}}

    def execute(self, **kwargs: Any) -> str:
        entries = self.session.call("network_entries", pattern=kwargs.get("pattern") or None)
        if not entries:
            return "(no matching requests)"
        return "\n".join(
            f"{e['status']} {e['method']} {_clip(e['url'], 200)} ({e['type']})" for e in entries
        )


class BrowserEvalTool(_BrowserTool):
    name = "browser_eval"
    description = "Run JavaScript in the page and return its JSON result. Needs approval."
    parameters = {
        "type": "object",
        "properties": {"js": {"type": "string", "description": "An expression or function."}},
        "required": ["js"],
    }

    def execute(self, **kwargs: Any) -> str:
        return self.session.call("evaluate", js=_required(kwargs, "js"))


class BrowserWaitTool(_BrowserTool):
    name = "browser_wait"
    description = "Wait for a selector, some text, the load event, or a number of ms (max 10000)."
    parameters = {
        "type": "object",
        "properties": {
            "for": {"type": "string", "enum": ["selector", "text", "load", "ms"]},
            "value": {"type": "string", "description": "Selector, text, or milliseconds."},
        },
        "required": ["for"],
    }

    def execute(self, **kwargs: Any) -> str:
        result = self.session.call(
            "wait", kind=_required(kwargs, "for"), value=str(kwargs.get("value") or "")
        )
        return f"Done waiting. At {_page(result)}"


_TOOL_CLASSES = (
    BrowserNavigateTool, BrowserSnapshotTool, BrowserGetTextTool, BrowserFindTool,
    BrowserClickTool, BrowserTypeTool, BrowserRequestLoginTool, BrowserRequestTakeoverTool,
    BrowserPressTool, BrowserScrollTool,
    BrowserSelectTool, BrowserHoverTool, BrowserScreenshotTool, BrowserTabsTool,
    BrowserConsoleTool, BrowserNetworkTool, BrowserEvalTool, BrowserWaitTool,
)


SKILL_FILE = Path(__file__).parent / "skill" / "browser" / "SKILL.md"


def browser_skill() -> Skill:
    """The browser skill: its catalog line and usage rules (``SKILL.md``)."""
    skill = parse_skill_file(SKILL_FILE)
    if not isinstance(skill, Skill):
        raise RuntimeError(f"Bad browser skill file: {skill.message}")
    return skill


def browser_tools(session: BrowserSession) -> list[_BrowserTool]:
    # The sign-in card is offered only where the host can show one.
    has_card = session.config.on_credentials_request is not None
    return [cls(session) for cls in _TOOL_CLASSES
            if has_card or cls is not BrowserRequestLoginTool]


# ----- helpers ------------------------------------------------------------ #


def _required(kwargs: dict, key: str) -> str:
    value = kwargs.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ToolError(f"'{key}' is required.")
    return str(value)


def _optional_int(kwargs: dict, key: str) -> int | None:
    value = kwargs.get(key)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ToolError(f"'{key}' must be a whole number.") from None


def shorten_urls(text: str) -> str:
    """Keep each URL's scheme, host and path; cut a long query to "?…"."""
    def cut(match: re.Match) -> str:
        tail = match.group(2)
        return match.group(0) if len(tail) <= URL_TAIL_MAX else f"{match.group(1)}{tail[0]}…"
    return _URL_TAIL.sub(cut, text)


def _page(result: dict) -> str:
    title = result.get("title") or "(untitled)"
    return f"{title!r} {result.get('url', '')}"


def _login_page(result: dict) -> str:
    return f"{result.get('title') or '(untitled)'!r} {result.get('origin', '')}"


def _changed(changed: dict) -> str:
    if not changed:
        return ""
    parts = []
    if "url" in changed:
        parts.append(f"now at {changed['url']}")
    if "title" in changed:
        parts.append(f"title {changed['title']!r}")
    return " Page changed: " + ", ".join(parts) + "."


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


__all__ = ["SCREENSHOT_DIR", "SKILL_FILE", "browser_skill", "browser_tools", "screenshot_folder"]
