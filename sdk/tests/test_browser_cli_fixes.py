"""Fixes from CLI testing: headings, turn caps, screenshots, URLs, bot checks."""

from __future__ import annotations

import http.server
import threading
from pathlib import Path

import pytest

from terno_agent.config import BrowserConfig
from terno_agent.core.messages import AssistantMessage, ToolCall, ToolResultMessage
from terno_agent.core.tool import ToolOutput
from terno_agent.llm.base import LLMResponse, sees_images
from terno_agent.tools.browser.limits import BrowserLimits
from terno_agent.tools.browser.tools import shorten_urls
from tests.test_browser_session import needs_chromium
from tests.test_browser_tools import _NAMES, _agent, _run

_PAGES = {
    "/outline.html": (200, (
        "<title>Outline</title><header><h1>Main title</h1></header>"
        "<nav aria-label='Site'><a href='/a'>A</a></nav>"
        "<main><h2>Section</h2><p>Body text here.</p><h3>Detail</h3></main>"
        "<footer>Footer text</footer>"
    )),
    "/cf.html": (403, (
        "<title>Just a moment...</title><div id='challenge-running'>Checking</div>"
    )),
    "/blocked.html": (429, "<title>Sorry</title><div class='g-recaptcha'></div>"
                           "<p>Our systems detected unusual traffic.</p>"),
    "/plain403.html": (403, "<title>Forbidden</title><p>No access.</p>"),
    "/captcha.html": (200, (
        "<title>Login</title><iframe width='300' height='80' "
        "src='https://www.google.com/recaptcha/api2/anchor?k=x'></iframe>"
    )),
}


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def do_GET(self):  # noqa: N802 - http.server API
        status, body = _PAGES.get(self.path.split("?")[0], (404, "<title>404</title>"))
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def site():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def agent(tmp_path: Path):
    a = _agent(tmp_path)
    a.load_tools(sorted(_NAMES))
    yield a
    a.close_browser()


# ----- headings and landmarks ---------------------------------------------- #


@needs_chromium
def test_snapshot_keeps_headings_with_levels_and_landmarks(agent, site):
    _run(agent, "browser_navigate", url=f"{site}/outline.html")
    snap = _run(agent, "browser_snapshot")
    for line in ('heading "Main title" level=1', 'heading "Section" level=2',
                 'heading "Detail" level=3', "banner:", 'navigation "Site":', "main:",
                 "contentinfo:"):
        assert line in snap, snap


# ----- bot checks ------------------------------------------------------------ #


@needs_chromium
@pytest.mark.parametrize("page", ["/cf.html", "/blocked.html", "/captcha.html"])
def test_bot_check_is_reported(agent, site, page):
    out = _run(agent, "browser_navigate", url=f"{site}{page}")
    assert "Bot check detected at 127.0.0.1 — stop; don't retry or bypass." in out


@needs_chromium
def test_bot_check_is_reported_for_new_tabs_and_snapshots(agent, site):
    note = "Bot check detected at 127.0.0.1"
    assert note in _run(agent, "browser_tabs", action="new", url=f"{site}/cf.html")
    assert note in _run(agent, "browser_snapshot")
    assert note in _run(agent, "browser_tabs", action="switch", tab_id=1)


@needs_chromium
@pytest.mark.parametrize("page", ["/plain403.html", "/outline.html"])
def test_ordinary_pages_are_not_bot_checks(agent, site, page):
    assert "Bot check" not in _run(agent, "browser_navigate", url=f"{site}{page}")


# ----- screenshots ------------------------------------------------------------ #


@needs_chromium
def test_screenshot_says_so_when_the_model_cannot_see_images(agent, site):
    shot = agent.tools["browser_screenshot"]
    _run(agent, "browser_navigate", url=f"{site}/outline.html")
    assert isinstance(_run(agent, "browser_screenshot"), ToolOutput)
    shot.model_sees_images = False
    out = _run(agent, "browser_screenshot")
    assert isinstance(out, str)
    assert "; not visible to you — describe the page with browser_snapshot/get_text" in out
    assert Path(out.split("Image saved to ")[1].split(";")[0]).is_file()


@pytest.mark.parametrize(("model", "env", "expected"), [
    ("gpt-4o", "", True), ("claude-sonnet-5-5", "", True), ("gpt-3.5-turbo", "", False),
    ("o3-mini", "", False), ("gpt-4o", "false", False), ("gpt-3.5-turbo", "true", True),
])
def test_sees_images(monkeypatch, model, env, expected):
    monkeypatch.setenv("TERNO_LLM_IMAGES", env)
    assert sees_images(type("L", (), {"model": model})()) is expected


def test_agent_tells_screenshot_tool_about_text_only_models(tmp_path: Path):
    class TextOnly:
        model = "gpt-3.5-turbo"

        def complete(self, *_a, **_k):  # pragma: no cover - never called
            raise AssertionError

    from terno_agent.agents.terno import TernoAgent
    agent = TernoAgent(TextOnly(), workdir=tmp_path, wire_task_events=False,
                       browser_config=BrowserConfig(enabled=True))
    shot = agent.deferred_tools["browser_screenshot"]
    assert shot.model_sees_images is False


# ----- caps --------------------------------------------------------------------- #


def test_default_caps_match_terno_ai(monkeypatch):
    for name in ("TERNO_BROWSER_MAX_PAGES", "TERNO_BROWSER_MAX_SESSION_S"):
        monkeypatch.delenv(name, raising=False)
    for config in (BrowserConfig(), BrowserConfig.from_env()):
        assert (config.max_pages, config.max_session_s) == (30, 600)
    monkeypatch.setenv("TERNO_BROWSER_MAX_PAGES", "0")
    assert BrowserConfig.from_env().max_pages == 0  # 0 still turns the cap off


def test_caps_restart_each_turn_but_on_start_stays_once():
    starts = []
    limits = BrowserLimits(max_pages=1, on_start=lambda: starts.append(1))
    limits.starting()
    limits.after("navigate", {"url": "https://a.example/"})
    with pytest.raises(Exception, match="limit of 1 pages"):
        limits.before("navigate", {})
    limits.new_turn()
    limits.before("navigate", {})
    limits.starting()
    assert starts == [1]


def _call(name: str, /, **args) -> LLMResponse:
    return LLMResponse(
        message=AssistantMessage(tool_calls=[ToolCall(id=name, name=name, arguments=args)]),
        stop_reason="tool_use",
    )


@needs_chromium
def test_page_cap_applies_by_default_and_resets_next_turn(tmp_path: Path, site):
    pages = [f"{site}/outline.html?n={i}" for i in range(3)]
    agent = _agent(tmp_path, browser={"max_pages": 2}, responses=[
        _call("activate_skill", name="browser"),
        *[_call("browser_navigate", url=url) for url in pages],
    ])
    try:
        run = agent.run("open three pages")
        results = [r for m in run.trace if isinstance(m, ToolResultMessage) for r in m.results]
        assert results[-1].is_error and "limit of 2 pages" in results[-1].content
        agent.llm._responses = [_call("browser_navigate", url=pages[0])]
        run = agent.run("open one more")
        last = [r for m in run.trace if isinstance(m, ToolResultMessage) for r in m.results][-1]
        assert not last.is_error
    finally:
        agent.close_browser()


# ----- long URLs ----------------------------------------------------------------- #


def test_long_query_strings_are_shortened():
    long = "https://shop.example/items/42?utm_source=newsletter&utm_campaign=winter&session=abc"
    assert shorten_urls(f"at {long} now") == "at https://shop.example/items/42?… now"
    short = "https://example.com/search?q=cats"
    assert shorten_urls(short) == short
    assert shorten_urls('link "A" -> https://a.example/p#' + "x" * 50) == (
        'link "A" -> https://a.example/p#…'
    )


@needs_chromium
def test_tool_results_shorten_long_queries(agent, site):
    url = f"{site}/outline.html?" + "&".join(f"tracking{i}=value{i}" for i in range(8))
    out = _run(agent, "browser_navigate", url=url)
    assert f"{site}/outline.html?…" in out and "tracking7" not in out
