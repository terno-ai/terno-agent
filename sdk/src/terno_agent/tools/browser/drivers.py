"""Where the browser comes from: launched here, or a shared browser service.

A driver opens a browser and returns ``(browser, context)``; the engine does
the rest (URL policy, refs, tools) the same way for both.

- :class:`LocalDriver` launches Chromium on this machine (CLI, development).
- :class:`ServiceDriver` connects to a Playwright server
  (``playwright run-server``) at ``TERNO_BROWSER_WS_ENDPOINT``. Each connection
  gets its own browser from the server, and each session its own context, so
  nothing is shared between sessions. The server must run the same Playwright
  version as this client.
"""

from __future__ import annotations

import json
import logging
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# How long to wait for the browser service to accept a connection.
CONNECT_TIMEOUT_S = 20.0


class BrowserServiceError(Exception):
    """The browser service can't be reached or rejected this client."""


class BrowserDriver(Protocol):
    def open(
        self, playwright: Any, *, headless: bool, launch_args: list[str], channel: str,
        user_data_dir: str, context_options: dict[str, Any],
    ) -> tuple[Any, Any]:
        """Return ``(browser or None, context)``."""
        ...


class LocalDriver:
    """Launch Chromium on this machine."""

    def open(self, playwright, *, headless, launch_args, channel, user_data_dir,
             context_options):
        chromium = playwright.chromium
        launch_options: dict[str, Any] = {"headless": headless, "args": launch_args}
        if channel:
            launch_options["channel"] = channel
        if user_data_dir:
            context = chromium.launch_persistent_context(
                user_data_dir, **launch_options, **context_options
            )
            return None, context
        browser = chromium.launch(**launch_options)
        return browser, browser.new_context(**context_options)


class ServiceDriver:
    """Connect to a shared Playwright server; one new context per session."""

    def __init__(self, ws_endpoint: str, *, proxy: str = "") -> None:
        self.ws_endpoint = ws_endpoint
        self.proxy = proxy

    def open(self, playwright, *, headless, launch_args, channel, user_data_dir,
             context_options):
        # The server launches the browser for this connection with these options.
        # No Chromium args: the server (without --unsafe) refuses them, and its
        # own setup (shm size, sandboxing) is fixed in its container.
        launch: dict[str, Any] = {"headless": True}
        if self.proxy:
            launch["proxy"] = {"server": self.proxy}
        try:
            browser = playwright.chromium.connect(
                self.ws_endpoint, timeout=CONNECT_TIMEOUT_S * 1000,
                headers={"x-playwright-launch-options": json.dumps(launch)},
            )
        except Exception as exc:
            raise BrowserServiceError(_connect_error(exc)) from exc
        return browser, browser.new_context(**context_options)


def driver_for(config: Any) -> BrowserDriver:
    endpoint = getattr(config, "ws_endpoint", "")
    if endpoint:
        return ServiceDriver(endpoint, proxy=getattr(config, "proxy", ""))
    return LocalDriver()


def _connect_error(exc: Exception) -> str:
    text = str(exc)
    if "version" in text.lower() or "428" in text:
        message = (
            "The browser service runs a different Playwright version than this "
            f"client ({_client_version()}); run the same version on both."
        )
        logger.error("%s Server said: %s", message, text.strip().splitlines()[0])
        return message
    logger.error("Could not connect to the browser service: %s", text.strip()[:300])
    return "The browser service is not reachable right now."


def _client_version() -> str:
    try:
        return version("playwright")
    except PackageNotFoundError:
        return "unknown"


__all__ = ["BrowserDriver", "BrowserServiceError", "LocalDriver", "ServiceDriver", "driver_for"]
