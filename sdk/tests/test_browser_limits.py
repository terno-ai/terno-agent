"""Per-session browser caps (pages, time) and the page log; no browser needed."""
from __future__ import annotations

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.tools.browser.limits import BrowserLimits


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _visit(limits: BrowserLimits, url: str) -> None:
    limits.before("navigate", {"url": url})
    limits.after("navigate", {"url": url, "title": "", "status": 200})


def test_no_caps_by_default():
    limits = BrowserLimits()
    for i in range(50):
        _visit(limits, f"https://a.test/{i}")
    assert limits.pages == 50


def test_page_cap_leaves_the_browser_read_only():
    limits = BrowserLimits(max_pages=2)
    _visit(limits, "https://a.test/1")
    _visit(limits, "https://a.test/2")
    for command, kwargs in (("navigate", {"url": "https://a.test/3"}), ("click", {"ref": "e1"}),
                            ("tabs", {"action": "new"}), ("evaluate", {"js": "1"})):
        with pytest.raises(ToolError, match="limit of 2 pages"):
            limits.before(command, kwargs)
    for command, kwargs in (("snapshot", {}), ("get_text", {}), ("screenshot", {}),
                            ("tabs", {"action": "list"}), ("scroll", {})):
        limits.before(command, kwargs)


def test_pages_count_landings_not_commands():
    limits = BrowserLimits(max_pages=5)
    _visit(limits, "https://a.test/1")
    _visit(limits, "https://a.test/1")            # same page again
    limits.after("click", {})                       # click that changed nothing
    limits.after("click", {"url": "https://a.test/2", "title": "Two"})
    limits.after("snapshot", {"url": "https://a.test/2"})
    tabs = [{"url": "https://a.test/2"}, {"url": "https://b.test/", "active": True}]
    limits.after("tabs", {"tabs": tabs})
    limits.after("navigate", {"url": "about:blank"})
    limits.after("status", {"url": "https://c.test/"})  # housekeeping: not a page
    assert limits.pages == 3


def test_time_cap():
    clock = _Clock()
    limits = BrowserLimits(max_seconds=60, clock=clock)
    limits.before("navigate", {})
    clock.now += 59
    limits.before("snapshot", {})
    clock.now += 2
    with pytest.raises(ToolError, match="time limit .60 seconds. is used up"):
        limits.before("snapshot", {})
    limits.before("take_notes", {})   # housekeeping still works
    limits.reset()
    limits.before("navigate", {})     # a fresh session starts a fresh clock


def test_on_page_gets_each_new_page_and_its_errors_are_contained():
    seen = []
    limits = BrowserLimits(on_page=seen.append)
    _visit(limits, "https://a.test/1?q=secret")
    limits.after("click", {"url": "https://a.test/2"})
    _visit(limits, "https://a.test/2")
    assert seen == ["https://a.test/1?q=secret", "https://a.test/2"]

    def boom(_url):
        raise RuntimeError("audit store down")

    limits = BrowserLimits(on_page=boom)
    _visit(limits, "https://a.test/1")   # does not raise
    assert limits.pages == 1


def test_from_config():
    from terno_agent.config import BrowserConfig

    limits = BrowserLimits.from_config(BrowserConfig(max_pages=4, max_session_s=30, on_page=print))
    assert (limits.max_pages, limits.max_seconds, limits.on_page) == (4, 30.0, print)


def test_config_from_env(monkeypatch):
    from terno_agent.config import BrowserConfig
    from terno_agent.core.exceptions import ConfigError

    monkeypatch.setenv("TERNO_BROWSER_MAX_PAGES", "25")
    monkeypatch.setenv("TERNO_BROWSER_MAX_SESSION_S", "600")
    cfg = BrowserConfig.from_env()
    assert (cfg.max_pages, cfg.max_session_s) == (25, 600.0)
    monkeypatch.setenv("TERNO_BROWSER_MAX_PAGES", "-1")
    with pytest.raises(ConfigError):
        BrowserConfig.from_env()
    monkeypatch.setenv("TERNO_BROWSER_MAX_PAGES", "lots")
    with pytest.raises(ConfigError):
        BrowserConfig.from_env()


def test_on_start_runs_once_per_session_and_can_refuse():
    calls = []
    limits = BrowserLimits(on_start=lambda: calls.append(1))
    limits.starting()
    limits.starting()
    assert calls == [1]
    limits.reset()
    limits.starting()
    assert calls == [1, 1]

    def refuse():
        raise ToolError("Your organisation has used its browser sessions for this hour.")

    limits = BrowserLimits(on_start=refuse)
    with pytest.raises(ToolError, match="for this hour"):
        limits.starting()
    with pytest.raises(ToolError):  # still refused: not marked as started
        limits.starting()


def test_on_start_crash_becomes_a_tool_error():
    def crash():
        raise RuntimeError("boom")

    with pytest.raises(ToolError, match="could not start"):
        BrowserLimits(on_start=crash).starting()


def test_refused_start_never_launches_a_browser(tmp_path):
    from terno_agent.config import BrowserConfig
    from terno_agent.tools.browser.session import LocalBrowserSession

    def refuse():
        raise ToolError("limit reached")

    session = LocalBrowserSession(BrowserConfig(on_start=refuse), workdir=tmp_path)
    with pytest.raises(ToolError, match="limit reached"):
        session.call("navigate", url="https://example.com")
    assert not session.started
    session.close()
