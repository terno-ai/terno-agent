"""Browser automation (Playwright + Chromium) for the agent.

Playwright is an optional dependency (``uv sync --extra browser``) and is
imported only when a browser actually starts.
"""

from terno_agent.tools.browser.drivers import LocalDriver, ServiceDriver
from terno_agent.tools.browser.engine import BrowserEngine
from terno_agent.tools.browser.session import BrowserSession, LocalBrowserSession
from terno_agent.tools.browser.tools import browser_skill, browser_tools

__all__ = [
    "BrowserEngine",
    "BrowserSession",
    "LocalBrowserSession",
    "LocalDriver",
    "ServiceDriver",
    "browser_skill",
    "browser_tools",
]
