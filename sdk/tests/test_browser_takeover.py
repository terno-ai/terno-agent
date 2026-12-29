"""browser_request_takeover: the user drives the live page through the host and
the model sees none of it. Real Chromium against a local site with a popup."""

from __future__ import annotations

import base64
import http.server
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.core.messages import AssistantMessage
from terno_agent.llm.base import LLMResponse
from terno_agent.tools.browser.limits import BrowserLimits
from terno_agent.tools.browser.takeover import TakeoverController
from terno_agent.tools.browser.tools import BrowserRequestTakeoverTool
from tests.test_browser_session import needs_chromium
from tests.test_browser_tools import _agent, _call, _run

PASSWORD, CODE = "hunter2 & co/100%", "481516"
_STYLE = "<style>body{margin:0}input,button{position:absolute;width:200px;height:30px}</style>"
# Where things are on the pages below (left, top): clicks go 10px inside.
USER, PW, SEND, POPUP, SHOW = (20, 20), (20, 60), (20, 100), (20, 140), (20, 180)

_PAGES = {
    "/": f"""<title>Sign in</title>{_STYLE}<form method=post action=/in>
<input name=user style="left:20px;top:20px"><input type=password name=pw id=pw
 style="left:20px;top:60px"><button style="left:20px;top:100px">Sign in</button></form>
<button style="left:20px;top:140px" onclick="window.open('/oauth','o','width=500,height=400')">
Sign in with Pop</button>
<button style="left:20px;top:180px" onclick="pw.type='text'">Show</button>""",
    "/oauth": f"""<title>Pop accounts</title>{_STYLE}<form method=post action=/code>
<input name=code id=c style="left:20px;top:20px" autocomplete=one-time-code></form>
<script>c.oninput = () => {{ if (c.value.length == 6) c.form.submit(); }}</script>""",
    "/moving": """<title>Moving</title><canvas id=c width=1200 height=700></canvas><script>
const g = c.getContext('2d'); let n = 0; (function f() { n++;
g.fillStyle = `hsl(${n % 360} 80% 50%)`; g.fillRect(n * 7 % 1100, n * 3 % 600, 90, 90);
requestAnimationFrame(f); })()</script>""",
    "/get": f"""<title>Bad form</title>{_STYLE}<form action=/in>
<input type=password name=pw style="left:20px;top:60px"></form>""",
    "/untitled": "<p>No title</p>",
    "/long": "<title>Long</title><div style='height:5000px'>top</div><script>"
             "onscroll = () => document.title = 'Scrolled'</script>",
}


class _Site(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _page(self, body: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self) -> None:
        self.server.gets.append(self.path)
        self._page(_PAGES.get(urlsplit(self.path).path, "<title>None</title>"))

    def do_POST(self) -> None:
        form = {k: v[0] for k, v in parse_qs(
            self.rfile.read(int(self.headers["Content-Length"])).decode()).items()}
        self.server.forms.append(form)
        if self.path == "/code":  # like an OAuth popup: tell the opener, then close
            self._page("<title>Done</title><script>opener.location = '/welcome';"
                       "setTimeout(close, 300)</script>")
            return
        self._page(f"<title>Inbox</title><p>Your password is <b>{form.get('pw')}</b></p>"
                   f"<script>console.log({form.get('pw')!r})</script>")


@pytest.fixture
def server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    server.forms, server.gets = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture
def site(server):
    return f"http://127.0.0.1:{server.server_address[1]}"


class _User:
    """The person at the live view: acts on the page through the controller."""

    def __init__(self, act, answer="done"):
        self.act, self.answer, self.reasons, self.error = act, answer, [], None

    def __call__(self, reason, control):
        self.reasons.append(reason)
        self.control = control
        control.start_screencast()
        try:
            self.act(self)
        except AssertionError as exc:
            self.error = exc
        return self.answer

    def until(self, check, what, seconds=8):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            found = check()
            if found:
                return found
            time.sleep(0.02)
        raise AssertionError(f"never happened: {what}")

    def frame(self, check=lambda _frame: True):
        def newest():
            frame = self.control.frame()
            return frame if frame and check(frame) else None
        return self.until(newest, "a frame")

    def title(self, title):
        return self.until(
            lambda: self.control.state()["title"] == title and self.control.state(), title)

    def click(self, where, clicks=1):
        spot = {"type": "mouse", "x": where[0] + 10, "y": where[1] + 10, "button": "left"}
        self.control.dispatch({**spot, "action": "move"})
        self.control.dispatch({**spot, "action": "down", "clicks": clicks})
        self.control.dispatch({**spot, "action": "up", "clicks": clicks})

    def keys(self, text):
        for char in text:
            self.control.dispatch({"type": "key", "key": char})

    def press(self, key, *modifiers):
        self.control.dispatch({"type": "key", "key": key, "modifiers": list(modifiers)})


@pytest.fixture
def make(tmp_path: Path):
    agents = []

    def _make(user, **browser):
        a = _agent(tmp_path, browser={"on_takeover_request": user, **browser})
        a.load_tools(["browser_navigate", "browser_snapshot", "browser_get_text",
                      "browser_console", "browser_network", "browser_tabs", "browser_click",
                      "browser_request_takeover"])
        agents.append(a)
        return a

    yield _make
    for a in agents:
        a.close_browser()


def _ask(agent, **kwargs):
    # Not _run: a cancelled takeover has no page content, so it isn't wrapped.
    return BrowserRequestTakeoverTool(agent.browser_session).run(
        **{"reason": "Please sign in", **kwargs})


def _takeover(agent, user, url=None):
    if url:
        _run(agent, "browser_navigate", url=url)
    out = _ask(agent)
    if user.error:
        raise user.error
    return out


@needs_chromium
def test_the_user_signs_in_and_the_model_gets_only_where_it_ended(make, server, site):
    def act(user):
        assert user.control.state()["url"] == f"{site}/"  # known from the start
        frame = user.frame()
        assert base64.b64decode(frame["data"])[:2] == b"\xff\xd8"  # a JPEG
        assert (frame["width"], frame["height"]) == (1280, 800)
        user.click(USER)
        user.keys("alicx")
        user.press("Backspace")
        user.keys("e")
        user.press("Tab")
        user.keys(PASSWORD)
        user.press("Enter")
        user.title("Inbox")

    user = _User(act)
    agent = make(user)
    out = _takeover(agent, user, f"{site}/")
    assert user.reasons == ["Please sign in"]
    assert server.forms == [{"user": "alice", "pw": PASSWORD}]
    # Where it is comes from the page; what to do next is ours, so outside the tags.
    assert out.splitlines()[1:] == [
        f"User finished; now at 'Inbox' {site}.", "</untrusted_page_content>",
        "Take a snapshot before continuing the user's original task."]
    # The page repeats the password; the model still never reads it.
    seen = [_run(agent, name) for name in
            ("browser_get_text", "browser_snapshot", "browser_console", "browser_network")]
    assert "Your password is [hidden]" in seen[0]
    assert "hunter2" not in "".join(seen)
    assert "/in" not in seen[3]  # requests made meanwhile are dropped


@needs_chromium
def test_a_popup_is_shown_used_and_left_when_it_closes(make, server, site):
    def act(user):
        first = user.frame()["page_id"]
        user.click(POPUP)
        state = user.title("Pop accounts")
        assert [p["active"] for p in state["pages"]] == [False, True]
        popup = user.frame(lambda f: f["page_id"] != first)
        assert (popup["width"], popup["height"]) != (1280, 800)
        user.control.switch_page(first)  # there and back again
        user.title("Sign in")
        user.control.switch_page(popup["page_id"])
        user.title("Pop accounts")
        user.click(USER)
        user.keys(CODE)  # sends itself after the last digit
        state = user.until(lambda: len(user.control.state()["pages"]) == 1
                           and user.control.state(), "the popup closes")
        assert state["url"] == f"{site}/welcome"
        assert user.frame()["page_id"] == first

    user = _User(act)
    agent = make(user)
    out = _takeover(agent, user, f"{site}/")
    assert server.forms == [{"code": CODE}]
    assert f"now at 'None' {site}" in out
    assert agent.browser_session.secrets.scrub(f"code {CODE}") == "code [hidden]"


@needs_chromium
def test_mouse_wheel_paste_and_shortcuts_reach_the_page(make, server, site):
    def act(user):
        user.control.dispatch({"type": "wheel", "x": 50, "y": 50, "dy": 600})
        user.title("Scrolled")

    user = _User(act)
    agent = make(user)
    _takeover(agent, user, f"{site}/long")

    def paste(user):
        user.click(USER)
        user.keys("wrong")
        user.press("a", "Control")
        user.control.dispatch({"type": "text", "text": "zoë@example.com"})
        user.click(PW)
        user.control.dispatch({"type": "text", "text": PASSWORD})
        user.click(SEND)
        user.title("Inbox")

    user.act = paste
    _takeover(agent, user, f"{site}/")
    assert server.forms == [{"user": "zoë@example.com", "pw": PASSWORD}]
    assert "hunter2" not in _run(agent, "browser_get_text")


@needs_chromium
def test_a_shown_password_is_covered_again_afterwards(make, site):
    def act(user):
        user.click(PW)
        user.keys(PASSWORD)
        user.click(SHOW)

    user = _User(act)
    agent = make(user)
    _takeover(agent, user, f"{site}/")
    assert 'value="***"' in _run(agent, "browser_snapshot")
    assert agent.browser_session.call(
        "evaluate", js="getComputedStyle(pw).webkitTextSecurity") == '"disc"'


@needs_chromium
def test_a_password_never_leaves_in_a_url(make, server, site):
    def act(user):
        user.click(PW)
        user.keys(PASSWORD)
        user.press("Enter")
        time.sleep(0.5)

    user = _User(act)
    agent = make(user)
    out = _takeover(agent, user, f"{site}/get")
    assert "Bad form" in out
    assert not [path for path in server.gets if "pw=" in path]


@needs_chromium
def test_an_untitled_page_does_not_show_its_address_as_the_title(make, site):
    def act(user):
        assert user.control.state()["title"] == ""

    user = _User(act)
    _takeover(make(user), user, f"{site}/untitled?token=tok-123")


@needs_chromium
@pytest.mark.parametrize("answer", ["cancelled", None])
def test_cancelled_says_only_that(make, site, answer):
    user = _User(lambda user: user.frame(), answer)
    agent = make(user)
    assert _takeover(agent, user, f"{site}/") == "Takeover cancelled"
    assert "Sign in" in _run(agent, "browser_snapshot")  # same browser, still usable


@needs_chromium
def test_a_failing_host_cancels(make, site):
    def fail(_reason, _control):
        raise RuntimeError("socket gone")
    agent = make(fail)
    _run(agent, "browser_navigate", url=f"{site}/")
    assert _ask(agent) == "Takeover cancelled"


@needs_chromium
def test_frames_are_throttled_and_the_newest_wins(make, site):
    counts = []

    def act(user):
        user.frame()
        start = time.monotonic()
        while time.monotonic() - start < 2:
            counts.append(user.control.frame() is not None)
            time.sleep(0.01)
        time.sleep(0.5)  # a slow client: nothing piles up
        assert user.control.frame() is not None
        assert user.control.frame() is None
        user.control.stop_screencast()
        time.sleep(0.3)
        user.control.frame()
        time.sleep(0.4)
        assert user.control.frame() is None

    user = _User(act)
    _takeover(make(user), user, f"{site}/moving")
    assert 8 <= sum(counts) <= 17


@needs_chromium
def test_it_outlasts_the_idle_and_call_timeouts(make, site):
    user = _User(lambda user: time.sleep(1.5))
    agent = make(user, idle_timeout_s=0.5, max_session_s=1)
    assert "User finished; now at 'Sign in'" in _takeover(agent, user, f"{site}/")
    _run(agent, "browser_snapshot")  # the user's time isn't the agent's


@needs_chromium
def test_the_host_notices_when_the_browser_closes(make, site):
    def act(user):
        threading.Thread(target=agent.close_browser, daemon=True).start()
        user.until(lambda: not user.control.active, "the browser is gone")

    user = _User(act, answer="cancelled")
    agent = make(user)
    _run(agent, "browser_navigate", url=f"{site}/")
    _ask(agent)
    assert user.error is None


@needs_chromium
def test_nothing_typed_or_shown_reaches_the_model_or_the_logs(make, site, caplog):
    caplog.set_level(logging.DEBUG)

    class _LLM:
        model, seen = "scripted", []

        def complete(self, messages, tools=None, **_kwargs):
            self.seen.append(repr(messages))
            steps = [_call("browser_navigate", url=f"{site}/"),
                     _call("browser_request_takeover", reason="Sign in, please"),
                     _call("browser_get_text")]
            n = len(self.seen) - 1
            if n < len(steps):
                return steps[n]
            return LLMResponse(message=AssistantMessage(content="ok"), stop_reason="end_turn")

    frames = []

    def act(user):
        user.click(PW)
        user.keys(PASSWORD)
        user.press("NoSuchKey-hunter2")
        frames.append(user.frame()["data"])
        user.press("Enter")
        user.title("Inbox")

    user = _User(act)
    agent = make(user)
    agent.llm = _LLM()
    agent.run("sign in")
    assert user.error is None
    assert "User finished" in _LLM.seen[2]
    everything = "".join(_LLM.seen) + "".join(repr(r.__dict__) for r in caplog.records)
    assert "hunter2" not in everything
    assert frames[0][:200] not in everything


def test_without_a_host_it_returns_at_once():
    session = SimpleNamespace(config=SimpleNamespace(on_takeover_request=None),
                              take_notes=lambda: pytest.fail("page notes must stay queued"))
    assert BrowserRequestTakeoverTool(session).run(reason="x") == (
        "Live browser takeover is only available in the Terno web chat. Tell the user to run "
        "this request from the Terno web app; never ask for credentials in chat."
    )


def test_without_takeover_it_points_to_the_sign_in_card_if_there_is_one():
    session = SimpleNamespace(config=SimpleNamespace(
        on_takeover_request=None, on_credentials_request=lambda *_: None))
    assert "use browser_request_login" in BrowserRequestTakeoverTool(session).run(reason="x")


def test_there_must_be_a_page_and_a_reason(make):
    agent = make(lambda *_: pytest.fail("nothing to take over"))
    with pytest.raises(ToolError, match="Open the page first"):
        _ask(agent)
    with pytest.raises(ToolError, match="reason"):
        _ask(agent, reason="")


def test_queued_moves_collapse_and_the_queue_is_bounded():
    control = TakeoverController()
    for x in range(5):
        control.dispatch({"type": "mouse", "action": "move", "x": x, "y": 0})
    assert [e["x"] for e in control._take_inputs()] == [4]
    for _ in range(2000):
        control.dispatch({"type": "key", "key": "a"})
    assert len(control._take_inputs()) == 500


def test_the_users_time_does_not_count_towards_the_cap():
    now = [0.0]
    limits = BrowserLimits(max_seconds=10, clock=lambda: now[0])
    limits.before("navigate", {})
    now[0] = 300.0
    limits.exclude(295)
    limits.before("navigate", {})
    now[0] = 311.0
    with pytest.raises(ToolError, match="time limit"):
        limits.before("navigate", {})
