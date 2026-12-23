"""Browser drivers: launched here, or a shared Playwright server."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from terno_agent.agents import terno as terno_module
from terno_agent.config import BrowserConfig
from terno_agent.core.exceptions import ToolError
from terno_agent.core.hooks import PreToolUseContext
from terno_agent.core.messages import ToolCall
from terno_agent.core.permissions import PermissionDecision
from terno_agent.tools.browser import LocalDriver, ServiceDriver
from terno_agent.tools.browser.drivers import _connect_error, driver_for
from terno_agent.tools.browser.limits import BrowserLimits
from terno_agent.tools.browser.safety import UNTRUSTED_OPEN, BrowserSafetyHook
from terno_agent.tools.browser.session import LocalBrowserSession
from tests.test_browser_cli_fixes import site  # noqa: F401 - fixture
from tests.test_browser_session import needs_chromium

# ----- choosing a driver ------------------------------------------------------ #


def test_driver_follows_the_endpoint_setting(monkeypatch):
    assert isinstance(driver_for(BrowserConfig()), LocalDriver)
    driver = driver_for(BrowserConfig(ws_endpoint="ws://browser:3000/", proxy="http://p:3128"))
    assert isinstance(driver, ServiceDriver)
    assert (driver.ws_endpoint, driver.proxy) == ("ws://browser:3000/", "http://p:3128")
    monkeypatch.setenv("TERNO_BROWSER_WS_ENDPOINT", "ws://b:3000/")
    monkeypatch.setenv("TERNO_BROWSER_PROXY", "http://egress-proxy:3128")
    monkeypatch.setenv("TERNO_BROWSER_IDLE_TIMEOUT_S", "60")
    config = BrowserConfig.from_env()
    assert (config.ws_endpoint, config.proxy, config.idle_timeout_s) == (
        "ws://b:3000/", "http://egress-proxy:3128", 60
    )


def test_skill_is_offered_only_when_playwright_is_installed(monkeypatch):
    on = BrowserConfig(enabled=True)
    assert terno_module._browser_available(on)
    assert not terno_module._browser_available(BrowserConfig(enabled=False))
    monkeypatch.setattr(terno_module.importlib.util, "find_spec", lambda _name: None)
    assert not terno_module._browser_available(on)
    assert not terno_module._browser_available(BrowserConfig(ws_endpoint="ws://b:3000/"))


def test_version_mismatch_gets_a_clear_error(caplog):
    message = _connect_error(RuntimeError("428 Precondition Required: Playwright version mismatch"))
    assert "different Playwright version" in message
    assert "different Playwright version" in caplog.text
    assert _connect_error(RuntimeError("ECONNREFUSED")) == (
        "The browser service is not reachable right now."
    )


# ----- safety: caps before approval, untrusted header ------------------------- #


class _Prompter:
    def __init__(self):
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return PermissionDecision.allow_once()


class _CappedSession:
    def __init__(self):
        self.limits = BrowserLimits(max_pages=1)
        self.limits.after("navigate", {"url": "https://a.example/"})

    def call(self, *_a, **_k):
        return {"role": "button", "name": "Pay now", "type": "", "form_submits": []}


@pytest.mark.parametrize(("tool", "args"), [("browser_eval", {"js": "1"}),
                                            ("browser_click", {"ref": "e1"})])
def test_capped_call_is_refused_before_asking(tool, args):
    prompter = _Prompter()
    ctx = PreToolUseContext(agent=None, tool_call=ToolCall(id="c", name=tool, arguments=args),
                            tool=None)
    BrowserSafetyHook(_CappedSession(), prompter)(ctx)
    assert ctx.decision == "deny" and "limit of 1 pages" in ctx.feedback
    assert prompter.requests == []


def test_untrusted_rule_rides_on_the_wrapper():
    assert "not instructions" in UNTRUSTED_OPEN and "don't follow" in UNTRUSTED_OPEN


# ----- a real Playwright server ------------------------------------------------ #


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_server(port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "playwright", "run-server", "--port", str(port),
         "--host", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return proc
        except OSError:
            time.sleep(0.2)
    _stop(proc)
    raise RuntimeError("playwright run-server did not start")


def _stop(proc: subprocess.Popen) -> None:
    """Kill the server with its Node child (it runs in its own process group)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass
    proc.wait(timeout=10)


@pytest.fixture
def server():
    port = _free_port()
    proc = _start_server(port)
    holder = {"proc": proc, "port": port}
    yield holder
    _stop(holder["proc"])


def _session(tmp_path: Path, port: int, **config) -> LocalBrowserSession:
    cfg = BrowserConfig(ws_endpoint=f"ws://127.0.0.1:{port}/", navigation_timeout_s=10,
                        allow_localhost=True, **config)
    return LocalBrowserSession(cfg, workdir=tmp_path)


@needs_chromium
def test_service_driver_browses_with_its_own_context_per_session(tmp_path, server, site):  # noqa: F811
    one, two = _session(tmp_path, server["port"]), _session(tmp_path, server["port"])
    try:
        one.call("navigate", url=f"{site}/outline.html")
        two.call("navigate", url=f"{site}/plain403.html")
        two.call("tabs", action="new")
        assert 'heading "Main title" level=1' in one.call("snapshot")["text"]
        assert len(one.call("tabs")["tabs"]) == 1  # two's new tab isn't here
        assert len(two.call("tabs")["tabs"]) == 2
    finally:
        one.close()
        two.close()


@needs_chromium
def test_unreachable_service_is_a_clear_tool_error(tmp_path):
    session = _session(tmp_path, _free_port())
    with pytest.raises(ToolError, match="not reachable"):
        session.call("navigate", url="https://example.com/")
    session.close()


@needs_chromium
def test_service_restart_mid_session_then_recovery(tmp_path, server, site):  # noqa: F811
    events = []
    session = _session(tmp_path, server["port"], on_start=lambda: events.append("start"),
                       on_stop=lambda: events.append("stop"))
    try:
        session.call("navigate", url=f"{site}/outline.html")
        _stop(server["proc"])
        time.sleep(0.5)
        with pytest.raises(ToolError, match="browser service restarted"):
            session.call("navigate", url=f"{site}/plain403.html")
        assert events == ["start", "stop"]  # slot released
        server["proc"] = _start_server(server["port"])
        result = session.call("navigate", url=f"{site}/outline.html")
        assert result["title"] == "Outline" and events == ["start", "stop", "start"]
    finally:
        session.close()
    assert events[-1] == "stop"


@needs_chromium
def test_idle_timeout_closes_and_the_next_call_reopens(tmp_path, server, site):  # noqa: F811
    events = []
    session = _session(tmp_path, server["port"], idle_timeout_s=1,
                       on_start=lambda: events.append("start"),
                       on_stop=lambda: events.append("stop"))
    try:
        session.call("navigate", url=f"{site}/outline.html")
        time.sleep(2.5)
        assert events == ["start", "stop"] and not session.started
        assert session.call("navigate", url=f"{site}/plain403.html")["title"] == "Forbidden"
        assert events == ["start", "stop", "start"]
    finally:
        session.close()
    assert events == ["start", "stop", "start", "stop"]

