"""Browser session (step 2): config, lifecycle, threading, page events.

Tests that need a real Chromium skip when Playwright or its browser is not
installed (``uv sync --extra browser`` + ``uv run playwright install chromium``).
"""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

import pytest

from terno_agent.config import BrowserConfig
from terno_agent.core.cancel import CancelToken
from terno_agent.core.exceptions import AgentCancelled, ConfigError, ToolError
from terno_agent.tools.browser import BrowserEngine, LocalBrowserSession


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            return Path(p.chromium.executable_path).exists()
    except Exception:
        return False


needs_chromium = pytest.mark.skipif(
    not _chromium_available(), reason="Playwright Chromium is not installed"
)

_PAGES = {
    "index.html": "<title>Home</title><h1>Hello</h1><a href='next.html'>next</a>",
    "next.html": "<title>Next</title><p>second page</p>",
    "dialog.html": "<title>Dialog</title><script>alert('Hi there')</script>",
    "console.html": "<title>Console</title><script>console.log('from page')</script>",
    "popup.html": "<title>Popup</title><a id=p href='next.html' target=_blank>open</a>",
    "file.txt": "downloaded body",
    "download.html": "<title>Dl</title><a id=d href='file.txt' download='report.txt'>get</a>",
}


@pytest.fixture
def site(tmp_path: Path):
    root = tmp_path / "site"
    root.mkdir()
    for name, body in _PAGES.items():
        (root / name).write_text(body)
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass


@pytest.fixture
def session(tmp_path: Path):
    s = LocalBrowserSession(
        BrowserConfig(navigation_timeout_s=10, allow_localhost=True), workdir=tmp_path
    )
    yield s
    s.close()


# --------------------------------------------------------------------------- #
# Config (no browser needed)
# --------------------------------------------------------------------------- #


def test_browser_config_defaults(monkeypatch):
    for key in ("ENABLED", "HEADLESS", "VIEWPORT", "NAV_TIMEOUT_S", "DOWNLOADS_DIR",
                "USER_DATA_DIR", "CHANNEL", "SCREENSHOTS_DIR", "MAX_PAGES", "MAX_SESSION_S"):
        monkeypatch.delenv(f"TERNO_BROWSER_{key}", raising=False)
    cfg = BrowserConfig.from_env()
    assert cfg == BrowserConfig()
    assert cfg.enabled and cfg.headless  # kill switch defaults to on
    assert (cfg.viewport_width, cfg.viewport_height) == (1280, 800)


def test_browser_config_from_env(monkeypatch):
    monkeypatch.setenv("TERNO_BROWSER_ENABLED", "true")
    monkeypatch.setenv("TERNO_BROWSER_HEADLESS", "false")
    monkeypatch.setenv("TERNO_BROWSER_VIEWPORT", "800x600")
    monkeypatch.setenv("TERNO_BROWSER_NAV_TIMEOUT_S", "5")
    monkeypatch.setenv("TERNO_BROWSER_USER_DATA_DIR", "~/profile")
    monkeypatch.setenv("TERNO_BROWSER_CHANNEL", " Chrome ")
    monkeypatch.setenv("TERNO_BROWSER_SCREENSHOTS_DIR", " /srv/shots ")
    cfg = BrowserConfig.from_env()
    assert cfg.screenshots_dir == "/srv/shots"
    assert cfg.channel == "chrome"
    assert cfg.enabled and not cfg.headless
    assert (cfg.viewport_width, cfg.viewport_height) == (800, 600)
    assert cfg.navigation_timeout_s == 5
    assert cfg.user_data_dir == "~/profile"


def test_screenshot_folder(tmp_path):
    from types import SimpleNamespace

    from terno_agent.tools.browser.tools import screenshot_folder

    def folder(screenshots_dir):
        config = BrowserConfig(screenshots_dir=screenshots_dir)
        return screenshot_folder(SimpleNamespace(config=config, workdir=tmp_path))

    assert folder("") == tmp_path / ".terno" / "screenshots"
    assert folder("shots") == tmp_path / "shots"
    assert folder(str(tmp_path / "abs")) == tmp_path / "abs"
    no_config = SimpleNamespace(workdir=tmp_path)
    assert screenshot_folder(no_config) == tmp_path / ".terno" / "screenshots"


@pytest.mark.parametrize("raw", ["big", "0x600", "800"])
def test_browser_config_rejects_bad_viewport(monkeypatch, raw):
    monkeypatch.setenv("TERNO_BROWSER_VIEWPORT", raw)
    with pytest.raises(ConfigError):
        BrowserConfig.from_env()


# --------------------------------------------------------------------------- #
# Lifecycle without a browser
# --------------------------------------------------------------------------- #


def test_session_does_not_start_until_used(tmp_path: Path):
    s = LocalBrowserSession(BrowserConfig(), workdir=tmp_path)
    assert not s.started
    assert s.take_notes() == []
    s.close()
    s.close()  # idempotent


def test_closed_session_rejects_calls(tmp_path: Path):
    s = LocalBrowserSession(BrowserConfig(), workdir=tmp_path)
    s.close()
    with pytest.raises(ToolError, match="closed"):
        s.call("status")


def test_start_failure_explains_install_and_allows_retry(tmp_path: Path, monkeypatch):
    def fail(_self):
        raise RuntimeError("Executable doesn't exist at /nowhere/chrome")

    monkeypatch.setattr(BrowserEngine, "start", fail)
    s = LocalBrowserSession(BrowserConfig(), workdir=tmp_path)
    with pytest.raises(ToolError, match="playwright install chromium"):
        s.call("status")
    assert not s.started
    with pytest.raises(ToolError, match="playwright install chromium"):
        s.call("status")  # retried, not "stopped unexpectedly"
    s.close()


# --------------------------------------------------------------------------- #
# With Chromium
# --------------------------------------------------------------------------- #


@needs_chromium
def test_navigate_starts_lazily_and_reports_page(session, site):
    assert not session.started
    result = session.call("navigate", url=f"{site}/index.html")
    assert session.started
    assert result == {"url": f"{site}/index.html", "title": "Home", "status": 200}
    session.call("navigate", url=f"{site}/next.html")
    back = session.call("navigate", url="back")
    assert back["title"] == "Home"


@needs_chromium
def test_all_playwright_work_runs_on_one_thread(session, site, monkeypatch):
    threads: set[str] = set()
    original = BrowserEngine.status

    def spy(self):
        threads.add(threading.current_thread().name)
        return original(self)

    monkeypatch.setattr(BrowserEngine, "status", spy)
    session.call("navigate", url=f"{site}/index.html")
    callers = [threading.Thread(target=session.call, args=("status",)) for _ in range(4)]
    for t in callers:
        t.start()
    for t in callers:
        t.join()
    assert threads == {"terno-browser"}


@needs_chromium
def test_dialog_is_dismissed_and_reported(session, site):
    result = session.call("navigate", url=f"{site}/dialog.html")
    assert result["title"] == "Dialog"
    notes = session.take_notes()
    assert any("alert" in n and "Hi there" in n for n in notes)
    assert session.take_notes() == []


@needs_chromium
def test_console_and_network_are_recorded(session, site):
    session.call("navigate", url=f"{site}/console.html")
    engine_state = session.call("status")
    assert engine_state["title"] == "Console"
    # Buffers live on the engine; read them on the browser thread.
    session_engine_console = _engine_attr(session, "console")
    session_engine_network = _engine_attr(session, "network")
    assert any(e["text"] == "from page" for e in session_engine_console)
    assert any(e["url"].endswith("/console.html") and e["status"] == 200
               for e in session_engine_network)


@needs_chromium
def test_new_tab_is_reported(session, site):
    session.call("navigate", url=f"{site}/popup.html")
    def open_popup(page):
        with page.expect_popup():
            page.click("#p")

    _run_on_page(session, open_popup)
    assert session.call("status")["tabs"] == 2
    assert any("new tab" in n for n in session.take_notes())


@needs_chromium
def test_download_is_saved_in_workspace(session, site, tmp_path: Path):
    session.call("navigate", url=f"{site}/download.html")
    _run_on_page(session, lambda page: page.click("#d"))
    _run_on_page(session, lambda page: page.wait_for_timeout(500))
    notes = session.take_notes()
    saved = tmp_path / "downloads" / "report.txt"
    assert saved.read_text() == "downloaded body"
    assert any("report.txt" in n for n in notes)


@needs_chromium
def test_close_shuts_browser_and_reset_starts_fresh(session, site):
    session.call("navigate", url=f"{site}/next.html")
    session.close()
    assert not session.started
    with pytest.raises(ToolError, match="closed"):
        session.call("status")
    session.reset()
    assert session.call("status")["url"] == "about:blank"


@needs_chromium
def test_cancel_stops_waiting(tmp_path: Path, site):
    token = CancelToken()
    s = LocalBrowserSession(
        BrowserConfig(allow_localhost=True), workdir=tmp_path, cancel_token=token
    )
    try:
        s.call("navigate", url=f"{site}/index.html")
        token.cancel()
        with pytest.raises(AgentCancelled):
            s.call("status")
    finally:
        token.clear()
        s.close()


# ----- helpers ------------------------------------------------------------ #


def _engine_attr(session: LocalBrowserSession, name: str):
    """Copy an engine attribute out via the browser thread."""
    _install_probe()
    return session.call("_probe", fn=lambda engine: list(getattr(engine, name)))


def _run_on_page(session: LocalBrowserSession, fn) -> None:
    _install_probe()
    session.call("_probe", fn=lambda engine: fn(engine.page))


def _install_probe() -> None:
    # Test-only command: run a function against the engine on its thread.
    if not hasattr(BrowserEngine, "_probe"):
        BrowserEngine._probe = lambda self, fn: fn(self)


@pytest.mark.parametrize(("channel", "user_data_dir"), [("", ""), ("chrome", ""),
                                                       ("chrome", "profile")])
def test_channel_is_passed_to_launch_only_when_set(monkeypatch, tmp_path, channel,
                                                   user_data_dir):
    """No browser needed: Playwright is replaced by a recorder."""
    import sys
    import types

    calls: list[tuple[str, dict]] = []

    class Chromium:
        def launch(self, **kwargs):
            calls.append(("launch", kwargs))
            raise RuntimeError("stop here")

        def launch_persistent_context(self, user_data_dir, **kwargs):
            calls.append(("persistent", kwargs))
            raise RuntimeError("stop here")

    class Driver:
        chromium = Chromium()

        def stop(self):
            pass

    fake = types.ModuleType("playwright.sync_api")
    fake.sync_playwright = lambda: types.SimpleNamespace(start=lambda: Driver())
    monkeypatch.setitem(sys.modules, "playwright.sync_api", fake)
    engine = BrowserEngine(downloads_dir=str(tmp_path), channel=channel,
                           user_data_dir=str(tmp_path / user_data_dir) if user_data_dir else "")
    with pytest.raises(RuntimeError, match="stop here"):
        engine.start()
    kind, kwargs = calls[0]
    assert kind == ("persistent" if user_data_dir else "launch")
    assert kwargs.get("channel") == (channel or None)
    assert kwargs["headless"] is True
