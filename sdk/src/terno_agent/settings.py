"""JSON settings files, modeled after ``~/.claude/settings.json``.

Precedence (highest first):
1. Process environment variables and ``.env`` (handled by ``config.py``).
2. Project-local settings — ``.terno/settings.json`` in CWD or any parent.
3. User-global settings — ``~/.terno/settings.json``.

A settings file looks like::

    {
      "apiKeyHelper": "security find-generic-password -s anthropic-api-key -w",
      "provider": "anthropic",
      "model": "claude-sonnet-4-20250514",
      "sandbox": "local",
      "env": {
        "TERNO_MEMORY_ENABLED": "false"
      }
    }

``apiKeyHelper`` is a shell command whose stdout is used as the LLM API key.
It is run once at load time — the result is NOT written to the environment.

``env`` values are injected into ``os.environ`` (existing vars win, same as
``.env``).  Every other top-level key maps to its ``TERNO_*`` env var and is
applied the same way (settings < env < explicit kwargs).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


# Well-known locations
_USER_SETTINGS_DIR = Path("~/.terno").expanduser()
_PROJECT_DIR_NAME = ".terno"
_SETTINGS_FILENAME = "settings.json"

# Top-level keys that map directly to Config fields (and their env-var names).
_KEY_TO_ENV: dict[str, str] = {
    "provider": "TERNO_LLM_PROVIDER",
    "model": "TERNO_LLM_MODEL",
    "sandbox": "TERNO_SANDBOX",
    "sandboxImage": "TERNO_SANDBOX_IMAGE",
    "sandboxFallback": "TERNO_SANDBOX_FALLBACK",
    "databaseUrl": "TERNO_DATABASE_URL",
    "maxRows": "TERNO_MAX_ROWS",
    "readOnlySql": "TERNO_READ_ONLY_SQL",
    "mcpEnabled": "TERNO_MCP_ENABLED",
    "mcpConfigPath": "TERNO_MCP_CONFIG",
    "memoryEnabled": "TERNO_MEMORY_ENABLED",
    "fileMemoryEnabled": "TERNO_FILE_MEMORY_ENABLED",
    "skillsEnabled": "TERNO_SKILLS_ENABLED",
    "embeddingProvider": "TERNO_EMBEDDING_PROVIDER",
    "embeddingModel": "TERNO_EMBEDDING_MODEL",
    "vectorBackend": "TERNO_VECTOR_BACKEND",
    "compactionEnabled": "TERNO_COMPACTION_ENABLED",
    "backgroundTasksEnabled": "TERNO_BACKGROUND_TASKS",
}


def load_settings() -> dict[str, Any]:
    """Load and merge settings from user-global and project-local files.

    Project-local values override user-global ones. Returns the merged
    dict (empty if no files found). Side effects:

    * ``env`` values are set in ``os.environ`` (existing vars are NOT
      overwritten).
    * ``apiKeyHelper`` is executed and the result is set as
      ``TERNO_LLM_API_KEY`` (unless that var is already set).
    * Recognised top-level keys are mapped to their ``TERNO_*`` env vars
      (unless already set).
    """
    merged = _load_and_merge()
    if not merged:
        return merged

    # 1. Inject ``env`` block — existing process env wins.
    for key, value in merged.get("env", {}).items():
        if isinstance(key, str) and isinstance(value, str):
            os.environ.setdefault(key, value)

    # 2a. Use direct apiKey if present and no key is already set.
    direct_key = merged.get("apiKey")
    if direct_key and isinstance(direct_key, str):
        if not os.environ.get("TERNO_LLM_API_KEY") and not os.environ.get(
            "ANTHROPIC_API_KEY"
        ) and not os.environ.get("OPENAI_API_KEY"):
            os.environ.setdefault("TERNO_LLM_API_KEY", direct_key)

    # 2b. Run apiKeyHelper if present and no key is already set.
    helper = merged.get("apiKeyHelper")
    if helper and isinstance(helper, str):
        if not os.environ.get("TERNO_LLM_API_KEY") and not os.environ.get(
            "ANTHROPIC_API_KEY"
        ) and not os.environ.get("OPENAI_API_KEY"):
            resolved = _run_helper(helper)
            if resolved:
                os.environ.setdefault("TERNO_LLM_API_KEY", resolved)

    # 3. Map recognised top-level keys to TERNO_* env vars.
    for json_key, env_name in _KEY_TO_ENV.items():
        value = merged.get(json_key)
        if value is not None:
            os.environ.setdefault(env_name, str(value))

    return merged


def find_project_settings() -> Path | None:
    """Walk from CWD upward looking for ``.terno/settings.json``."""
    cwd = Path.cwd().resolve()
    for directory in [cwd, *cwd.parents]:
        candidate = directory / _PROJECT_DIR_NAME / _SETTINGS_FILENAME
        if candidate.is_file():
            return candidate
    return None


def find_user_settings() -> Path | None:
    """Return ``~/.terno/settings.json`` if it exists."""
    candidate = _USER_SETTINGS_DIR / _SETTINGS_FILENAME
    return candidate if candidate.is_file() else None


def _load_and_merge() -> dict[str, Any]:
    """Read both settings files and merge (project wins)."""
    user_path = find_user_settings()
    project_path = find_project_settings()

    base: dict[str, Any] = {}
    if user_path is not None:
        base = _read_json(user_path)
    if project_path is not None:
        project = _read_json(project_path)
        # Shallow merge: project keys override user keys. ``env`` dicts
        # are deep-merged so project env entries win without wiping user
        # env entries.
        user_env = base.get("env", {})
        project_env = project.get("env", {})
        base.update(project)
        if user_env or project_env:
            merged_env = {**user_env, **project_env}
            base["env"] = merged_env
    return base


def _read_json(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        if not isinstance(data, dict):
            _warn(f"settings file {path} is not a JSON object — ignored")
            return {}
        return data
    except (OSError, json.JSONDecodeError) as exc:
        _warn(f"could not read settings from {path}: {exc}")
        return {}


def _run_helper(command: str) -> str:
    """Run a shell command and return its stripped stdout, or empty on failure."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip()
            _warn(
                f"apiKeyHelper exited with code {result.returncode}"
                + (f": {stderr}" if stderr else "")
            )
            return ""
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        _warn("apiKeyHelper timed out after 10s")
        return ""
    except OSError as exc:
        _warn(f"apiKeyHelper failed: {exc}")
        return ""


_INSTRUCTIONS_FILENAME = "instructions.md"


def load_instructions() -> str:
    """Load and concatenate instructions from user-global and project-local files.

    Returns the combined text (user first, then project — project-local
    instructions appear last so they can narrow or override user-global ones).
    Returns an empty string if no files are found.
    """
    parts: list[str] = []
    user_path = _USER_SETTINGS_DIR / _INSTRUCTIONS_FILENAME
    if user_path.is_file():
        try:
            text = user_path.read_text(encoding="utf-8").strip()
            if text:
                parts.append(text)
        except OSError as exc:
            _warn(f"could not read instructions from {user_path}: {exc}")

    project_path = _find_project_instructions()
    if project_path is not None:
        try:
            text = project_path.read_text(encoding="utf-8").strip()
            if text:
                parts.append(text)
        except OSError as exc:
            _warn(f"could not read instructions from {project_path}: {exc}")

    return "\n\n".join(parts)


def _find_project_instructions() -> Path | None:
    """Walk from CWD upward looking for ``.terno/instructions.md``."""
    cwd = Path.cwd().resolve()
    for directory in [cwd, *cwd.parents]:
        candidate = directory / _PROJECT_DIR_NAME / _INSTRUCTIONS_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


__all__ = [
    "find_project_settings",
    "find_user_settings",
    "load_instructions",
    "load_settings",
]
