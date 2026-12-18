"""Shared fixtures for integration tests.

Integration tests make real LLM API calls and run real sandbox commands.
They are skipped when the TERNO_INTEGRATION env var is not set.

    TERNO_INTEGRATION=1 pytest tests/integration/ -v
"""

from __future__ import annotations

import os

import pytest

from terno_agent.config import Config
from terno_agent.settings import load_settings


def _have_api_key() -> bool:
    """Return True if we can obtain an LLM API key from env or settings."""
    for var in ("TERNO_LLM_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(var):
            return True
    try:
        settings = load_settings()
        if settings.get("apiKeyHelper"):
            return True
    except Exception:
        pass
    return False


skip_unless_integration = pytest.mark.skipif(
    not os.environ.get("TERNO_INTEGRATION"),
    reason="Set TERNO_INTEGRATION=1 to run integration tests",
)


@pytest.fixture(scope="session")
def integration_config() -> Config:
    """Build a Config from the environment / settings.json."""
    return Config.from_env()


@pytest.fixture
def workdir(tmp_path):
    """Provide a clean temporary working directory for each test."""
    return tmp_path
