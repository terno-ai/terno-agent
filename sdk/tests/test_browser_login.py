"""browser_request_login: the user signs in through the host's card and the
model never sees the values. Real Chromium against a local login server."""

from __future__ import annotations

import http.server
import json
import logging
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.core.messages import AssistantMessage, ToolCall
from terno_agent.llm.base import LLMResponse
from terno_agent.tools.browser.safety import BrowserSafetyHook, SecretScrubber
from terno_agent.tools.browser.tools import BrowserRequestLoginTool
from tests.test_browser_session import needs_chromium
from tests.test_browser_tools import _agent, _call, _run

USER, PASSWORD, OTP = "alice", "hunter2 & co/100%", "481516"
SECRETS = {"username": USER, "password": PASSWORD, "otp": OTP}

_LOGIN = """<title>Sign in</title><form method={method} action=/in>
<label>User <input name=user></label>
<label>Password <input type=password name=pw id=pw></label>
<label>Code <input name=otp></label>
<label>Comment <input name=comment id=comment></label>
<button>Sign in</button></form>
<button type=button onclick="pw.type='text'">Show</button>
<button type=button onclick="location.href='/stay'">Delete account</button>
<form method=post action=/pay><button>Pay now</button></form>"""


class _Login(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _page(self, body: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def _signed_in(self, query: str) -> None:
        form = {k: v[0] for k, v in parse_qs(query).items()}
        self.server.forms.append(form)
        ok = (form.get("user"), form.get("pw")) == (USER, PASSWORD)
        # A careless site: it shows and logs the password.
        self._page(f"<title>{'Welcome' if ok else 'Try again'}</title><p>You sent "
                   f"<span id=p></span></p><script>p.textContent={json.dumps(form.get('pw', ''))};"
                   "console.log('pw', p.textContent)</script>")

    def do_GET(self) -> None:
        parts = urlsplit(self.path)
        if parts.path == "/in":
            self._signed_in(parts.query)
        else:  # /post, /get, /none (no method), /script (sent by a script), /stay (never sent)
            page = _LOGIN.format(method="get" if parts.path == "/get" else "post")
            if parts.path in ("/none", "/script"):
                page = page.replace("<form method=post ", "<form ", 1)
            if parts.path == "/script":
                page = page.replace("<form ", """<form onsubmit="event.preventDefault();
                    fetch('/in', {method: 'POST', body: new URLSearchParams(new FormData(this))})
                    .then(() => document.title = 'Welcome')" """, 1)
            if parts.path == "/stay":
                page = page.replace("<form ", "<form onsubmit='return false' ")
            self._page(page)

    def do_POST(self) -> None:
        self._signed_in(self.rfile.read(int(self.headers["Content-Length"])).decode())


@pytest.fixture
def server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Login)
    server.forms = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture
def site(server):
    return f"http://127.0.0.1:{server.server_address[1]}"


class _Card:
    """The host's sign-in card; ``before`` runs while the user is typing."""

    def __init__(self, answer=SECRETS, before=None):
        self.answer, self.before, self.asked = answer, before, []

    def __call__(self, origin, fields):
        self.asked.append((origin, fields))
        if self.before:
            self.before()
        return self.answer and {k: self.answer[k] for k in fields}


@pytest.fixture
def make(tmp_path: Path):
    agents = []

    def _make(card, **kwargs):
        browser = {"on_credentials_request": card, **kwargs.pop("browser", {})}
        a = _agent(tmp_path, browser=browser, **kwargs)
        a.load_tools(["browser_navigate", "browser_snapshot", "browser_find", "browser_click",
                      "browser_get_text", "browser_console", "browser_network", "browser_eval",
                      "browser_request_login", "browser_type"])
        agents.append(a)
        return a

    yield _make
    for a in agents:
        a.close_browser()


def _refs(agent, url) -> dict[str, str]:
    _run(agent, "browser_navigate", url=url)
    snap = _run(agent, "browser_snapshot")
    return {label: ref for ref, label in re.findall(r'\[ref=(e\d+)\] \w+ "([^"]+)"', snap)}


def _login_args(refs, *fields, submit=True):
    labels = {"username": "User", "password": "Password", "otp": "Code"}
    args = {f"{f}_ref": refs[labels[f]] for f in fields or ("username", "password")}
    return {**args, "submit_ref": refs["Sign in"]} if submit else args


@needs_chromium
def test_signs_in_and_the_result_has_no_values(make, server, site):
    card = _Card()
    agent = make(card)
    out = _run(agent, "browser_request_login", **_login_args(_refs(agent, f"{site}/post")))
    assert card.asked == [(site, ["username", "password"])]
    assert (server.forms[0]["user"], server.forms[0]["pw"]) == (USER, PASSWORD)
    assert out.startswith(f"Sign-in submitted; now at 'Welcome' {site}.")
    assert PASSWORD not in out


@needs_chromium
def test_code_is_asked_for_in_the_same_card_or_a_later_one(make, server, site):
    card = _Card()
    agent = make(card)
    args = _login_args(_refs(agent, f"{site}/post"), "username", "password", "otp")
    _run(agent, "browser_request_login", **args)
    assert server.forms[0]["otp"] == OTP
    _run(agent, "browser_request_login", **_login_args(_refs(agent, f"{site}/post"), "otp"))
    assert [fields for _, fields in card.asked] == [["username", "password", "otp"], ["otp"]]


@needs_chromium
def test_a_form_that_sends_credentials_in_the_url_is_refused(make, server, site):
    card = _Card()
    agent = make(card)
    refs = _refs(agent, f"{site}/get")
    with pytest.raises(ToolError, match="sends credentials in the URL; not filling it"):
        _run(agent, "browser_request_login", **_login_args(refs))
    assert card.asked == [] and server.forms == []  # refused before asking the user


@needs_chromium
@pytest.mark.parametrize("submit", [True, False])
def test_a_form_without_a_method_never_puts_the_password_in_a_url(make, server, site, submit):
    agent = make(_Card())
    refs = _refs(agent, f"{site}/none")
    if submit:
        with pytest.raises(ToolError, match="sends credentials in the URL"):
            _run(agent, "browser_request_login", **_login_args(refs))
        assert "value=" not in _run(agent, "browser_snapshot")  # emptied again
    else:  # the model clicks the button itself afterwards
        _run(agent, "browser_request_login", **_login_args(refs, submit=False))
        assert "sends credentials in the URL" in _run(
            agent, "browser_click", ref=refs["Sign in"])
    assert server.forms == []
    assert f"{site}/none" in _run(agent, "browser_snapshot")  # still on the login page


@needs_chromium
def test_a_form_without_a_method_sent_by_a_script_still_works(make, server, site):
    agent = make(_Card())
    out = _run(agent, "browser_request_login", **_login_args(_refs(agent, f"{site}/script")))
    assert "Sign-in submitted" in out
    assert server.forms[0]["pw"] == PASSWORD


@needs_chromium
def test_only_a_button_of_the_same_form_is_clicked(make, site):
    card = _Card()
    agent = make(card)
    refs = _refs(agent, f"{site}/post")
    for label in ("Pay now", "Delete account"):
        args = {**_login_args(refs), "submit_ref": refs[label]}
        with pytest.raises(ToolError, match="not a button of the sign-in form"):
            _run(agent, "browser_request_login", **args)
    assert card.asked == []


@needs_chromium
def test_a_page_that_repeats_the_password_is_scrubbed(make, server, site):
    agent = make(_Card())
    outs = [_run(agent, "browser_request_login", **_login_args(_refs(agent, f"{site}/post")))]
    assert server.forms[0]["pw"] == PASSWORD
    for tool in ("browser_get_text", "browser_snapshot", "browser_console", "browser_network"):
        outs.append(_run(agent, tool))
    outs.append(_run(agent, "browser_eval", js="[p.textContent, location.href]"))
    with pytest.raises(ToolError) as error:
        _run(agent, "browser_eval", js="(() => { throw new Error(p.textContent) })()")
    text = "\n".join([*outs, str(error.value)])
    assert "[hidden]" in text
    assert "hunter2" not in text


@needs_chromium
def test_filled_fields_stay_hidden_even_when_the_site_shows_them(make, site):
    agent = make(_Card())
    refs = _refs(agent, f"{site}/stay")
    out = _run(agent, "browser_request_login", **_login_args(refs, submit=False))
    assert "not submitted yet" in out
    _run(agent, "browser_click", ref=refs["Show"])  # the password field is a text field now
    snap = _run(agent, "browser_snapshot")
    assert snap.count('value="***"') == 2
    assert USER not in snap and "hunter2" not in snap
    # Screenshots draw the text as dots.
    drawn = _run(agent, "browser_eval", js="getComputedStyle(pw).webkitTextSecurity")
    assert drawn == '"disc"'


@needs_chromium
@pytest.mark.parametrize("elsewhere", ["/post", ""])
def test_nothing_is_typed_if_the_page_changed_meanwhile(make, server, site, elsewhere):
    # Same look, other origin; and same origin but a new document.
    other = site.replace("127.0.0.1", "localhost") + "/post" if elsewhere else f"{site}/post"
    card = _Card(before=lambda: _refs(agent, other))
    agent = make(card)
    args = _login_args(_refs(agent, f"{site}/post"))
    if elsewhere:
        with pytest.raises(ToolError, match="no longer on") as error:
            _run(agent, "browser_request_login", **args)
        assert "hunter2" not in str(error.value)
        assert server.forms == []
        assert 'value=' not in _run(agent, "browser_snapshot")
    else:  # still the origin the user agreed to
        assert "submitted" in _run(agent, "browser_request_login", **args)


@needs_chromium
def test_a_password_only_goes_into_a_password_field(make, site):
    card = _Card()
    agent = make(card)
    refs = _refs(agent, f"{site}/post")
    with pytest.raises(ToolError, match="not a password field"):
        _run(agent, "browser_request_login", password_ref=refs["Comment"])
    with pytest.raises(ToolError, match="at least one"):
        _run(agent, "browser_request_login")
    assert card.asked == []


def _boom():
    raise RuntimeError("card failed")


@needs_chromium
@pytest.mark.parametrize("card", [_Card(answer=None), _Card(before=_boom),
                                  _Card(answer={"username": "", "password": ""})])
def test_cancel_timeout_or_failure_types_nothing(make, server, site, card):
    agent = make(card)
    out = _run(agent, "browser_request_login", **_login_args(_refs(agent, f"{site}/post")))
    assert out.startswith("Login cancelled")
    assert server.forms == []


@needs_chromium
def test_browser_does_not_idle_out_while_the_user_types(make, server, site):
    agent = make(_Card(before=lambda: time.sleep(1.5)), browser={"idle_timeout_s": 0.5})
    out = _run(agent, "browser_request_login", **_login_args(_refs(agent, f"{site}/post")))
    assert "submitted" in out


@needs_chromium
def test_values_never_reach_history_or_logs(make, site, caplog):
    caplog.set_level(logging.DEBUG)

    class _LLM:
        model = "scripted"
        seen: list[str] = []

        def complete(self, messages, tools=None, **_kwargs):
            self.seen.append(repr(messages))
            step = len(self.seen)
            if step == 1:
                call = _call("browser_navigate", url=f"{site}/post")
            elif step == 2:
                call = _call("browser_snapshot")
            elif step == 3:
                refs = {label: ref for ref, label in re.findall(
                    r'\[ref=(e\d+)\] \w+ \\?"([^"\\]+)', self.seen[-1])}
                call = _call("browser_request_login", **_login_args(refs))
            elif step == 4:
                call = _call("browser_get_text")
            else:
                return LLMResponse(message=AssistantMessage(content="done"),
                                   stop_reason="end_turn")
            return call if isinstance(call, LLMResponse) else LLMResponse(
                message=AssistantMessage(tool_calls=[call]), stop_reason="tool_use")

    agent = make(_Card())
    agent.llm = _LLM()
    agent.run("sign in")
    assert "Sign-in submitted" in _LLM.seen[-1]
    records = "".join(repr(r.__dict__) for r in caplog.records)
    everything = "".join(_LLM.seen) + caplog.text + records
    assert "hunter2" not in everything


def test_without_a_host_card_it_returns_at_once():
    session = SimpleNamespace(config=SimpleNamespace(on_credentials_request=None),
                              take_notes=lambda: pytest.fail("page notes must stay queued"))
    # Exactly our own words: not wrapped as page content.
    assert BrowserRequestLoginTool(session).run(password_ref="e1") == (
        "Secure sign-in is only available in the Terno web chat. Tell the user to run this "
        "request from the Terno web app; never ask for credentials in chat."
    )


def test_signing_in_needs_no_approval_but_other_submits_do():
    session = SimpleNamespace(call=lambda *_a, **_k: {"name": "Submit", "role": "button"})
    hook = BrowserSafetyHook(session, None)

    def denied(name, **arguments):
        reasons = []
        hook(SimpleNamespace(tool_call=ToolCall(id="1", name=name, arguments=arguments),
                             decision=None, deny=reasons.append))
        return reasons

    assert denied("browser_request_login", password_ref="e1", submit_ref="e2") == []
    assert "needs the user's approval" in denied("browser_click", ref="e2")[0]


def test_scrubber_keeps_no_plaintext_and_leaves_other_text():
    scrubber = SecretScrubber()
    scrubber.remember(["p@ss word", "abc"])  # "abc" is too short to scrub safely
    text = "a p@ss word b p%40ss%20word c p%40ss+word d abc"
    assert scrubber.scrub(text) == "a [hidden] b [hidden] c [hidden] d abc"
    assert "p@ss" not in repr(vars(scrubber))
    assert SecretScrubber().scrub("same") == "same"
