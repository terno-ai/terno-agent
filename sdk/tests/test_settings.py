"""Tests for JSON settings file loading (``~/.terno/settings.json`` etc.)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from terno_agent import settings as settings_mod
from terno_agent.settings import (
    _load_and_merge,
    _run_helper,
    find_project_settings,
    find_user_settings,
    load_instructions,
    load_settings,
)


# ----- find helpers --------------------------------------------------------- #


def test_find_user_settings_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / ".terno")
    assert find_user_settings() is None


def test_find_user_settings_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings_dir = tmp_path / ".terno"
    settings_dir.mkdir()
    settings_file = settings_dir / "settings.json"
    settings_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", settings_dir)
    assert find_user_settings() == settings_file


def test_find_project_settings_walks_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Create .terno/settings.json in the grandparent
    grandparent = tmp_path / "a"
    grandparent.mkdir()
    (grandparent / ".terno").mkdir()
    (grandparent / ".terno" / "settings.json").write_text("{}", encoding="utf-8")
    child = grandparent / "b" / "c"
    child.mkdir(parents=True)
    monkeypatch.chdir(child)
    result = find_project_settings()
    assert result is not None
    assert result.parent.parent == grandparent


# ----- merge ---------------------------------------------------------------- #


def test_merge_project_overrides_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    user_dir = tmp_path / "user" / ".terno"
    user_dir.mkdir(parents=True)
    (user_dir / "settings.json").write_text(
        json.dumps({"model": "user-model", "provider": "openai"}), encoding="utf-8"
    )
    proj_dir = tmp_path / "proj" / ".terno"
    proj_dir.mkdir(parents=True)
    (proj_dir / "settings.json").write_text(
        json.dumps({"model": "proj-model"}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", user_dir)
    monkeypatch.chdir(tmp_path / "proj")
    merged = _load_and_merge()
    assert merged["model"] == "proj-model"
    assert merged["provider"] == "openai"


def test_merge_env_deep_merged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    user_dir = tmp_path / "user" / ".terno"
    user_dir.mkdir(parents=True)
    (user_dir / "settings.json").write_text(
        json.dumps({"env": {"A": "1", "B": "2"}}), encoding="utf-8"
    )
    proj_dir = tmp_path / "proj" / ".terno"
    proj_dir.mkdir(parents=True)
    (proj_dir / "settings.json").write_text(
        json.dumps({"env": {"B": "99", "C": "3"}}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", user_dir)
    monkeypatch.chdir(tmp_path / "proj")
    merged = _load_and_merge()
    assert merged["env"] == {"A": "1", "B": "99", "C": "3"}


# ----- load_settings -------------------------------------------------------- #


def test_load_settings_injects_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({"env": {"MY_TEST_VAR_XYZ": "hello"}}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MY_TEST_VAR_XYZ", raising=False)
    load_settings()
    assert os.environ.get("MY_TEST_VAR_XYZ") == "hello"
    # Cleanup
    del os.environ["MY_TEST_VAR_XYZ"]


def test_load_settings_does_not_overwrite_existing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({"env": {"MY_TEST_VAR_XYZ": "from-settings"}}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MY_TEST_VAR_XYZ", "already-set")
    load_settings()
    assert os.environ["MY_TEST_VAR_XYZ"] == "already-set"


def test_load_settings_maps_model_to_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({"model": "my-model", "provider": "openai"}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERNO_LLM_MODEL", raising=False)
    monkeypatch.delenv("TERNO_LLM_PROVIDER", raising=False)
    load_settings()
    assert os.environ.get("TERNO_LLM_MODEL") == "my-model"
    assert os.environ.get("TERNO_LLM_PROVIDER") == "openai"
    del os.environ["TERNO_LLM_MODEL"]
    del os.environ["TERNO_LLM_PROVIDER"]


# ----- apiKeyHelper -------------------------------------------------------- #


def test_api_key_helper_runs_command():
    result = _run_helper("echo test-key-123")
    assert result == "test-key-123"


def test_api_key_helper_failure_returns_empty(capsys):
    result = _run_helper("exit 1")
    assert result == ""
    captured = capsys.readouterr()
    assert "apiKeyHelper exited with code 1" in captured.err


def test_api_key_helper_sets_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({"apiKeyHelper": "echo secret-key-abc"}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERNO_LLM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    load_settings()
    assert os.environ.get("TERNO_LLM_API_KEY") == "secret-key-abc"
    del os.environ["TERNO_LLM_API_KEY"]


def test_api_key_helper_skipped_when_key_already_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({"apiKeyHelper": "echo should-not-run"}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "already-have-one")
    monkeypatch.delenv("TERNO_LLM_API_KEY", raising=False)
    load_settings()
    # Should NOT have set TERNO_LLM_API_KEY since ANTHROPIC_API_KEY exists
    assert os.environ.get("TERNO_LLM_API_KEY") is None


# ----- malformed files ------------------------------------------------------ #


def test_malformed_json_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text("not json {{{", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    result = load_settings()
    assert result == {}


def test_no_settings_files_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    result = load_settings()
    assert result == {}


# ----- load_instructions ---------------------------------------------------- #


def test_load_instructions_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    assert load_instructions() == ""


def test_load_instructions_user_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    user_dir = tmp_path / "home" / ".terno"
    user_dir.mkdir(parents=True)
    (user_dir / "instructions.md").write_text("Always be concise.", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", user_dir)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert load_instructions() == "Always be concise."


def test_load_instructions_project_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "instructions.md").write_text("Use Python 3.12.", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    assert load_instructions() == "Use Python 3.12."


def test_load_instructions_both_concatenated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    user_dir = tmp_path / "user" / ".terno"
    user_dir.mkdir(parents=True)
    (user_dir / "instructions.md").write_text("User rules.", encoding="utf-8")
    proj_dir = tmp_path / "proj" / ".terno"
    proj_dir.mkdir(parents=True)
    (proj_dir / "instructions.md").write_text("Project rules.", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", user_dir)
    monkeypatch.chdir(tmp_path / "proj")
    result = load_instructions()
    assert "User rules." in result
    assert "Project rules." in result
    # User comes first, project second (so project can narrow/override)
    assert result.index("User rules.") < result.index("Project rules.")


def test_load_instructions_project_walks_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    grandparent = tmp_path / "a"
    (grandparent / ".terno").mkdir(parents=True)
    (grandparent / ".terno" / "instructions.md").write_text(
        "Found me.", encoding="utf-8"
    )
    child = grandparent / "b" / "c"
    child.mkdir(parents=True)
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(child)
    assert load_instructions() == "Found me."


def test_load_instructions_empty_file_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "instructions.md").write_text("   \n  \n  ", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    assert load_instructions() == ""


# ----- apiKey (direct key) ------------------------------------------------- #


def test_api_key_direct_sets_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({"apiKey": "sk-direct-key-123"}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERNO_LLM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    load_settings()
    assert os.environ.get("TERNO_LLM_API_KEY") == "sk-direct-key-123"
    del os.environ["TERNO_LLM_API_KEY"]


def test_api_key_direct_skipped_when_env_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({"apiKey": "sk-should-not-use"}), encoding="utf-8"
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "already-have-one")
    monkeypatch.delenv("TERNO_LLM_API_KEY", raising=False)
    load_settings()
    assert os.environ.get("TERNO_LLM_API_KEY") is None


def test_api_key_direct_takes_precedence_over_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When both apiKey and apiKeyHelper are set, apiKey wins (runs first)."""
    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "settings.json").write_text(
        json.dumps({
            "apiKey": "sk-direct-wins",
            "apiKeyHelper": "echo sk-helper-loses",
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERNO_LLM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    load_settings()
    assert os.environ.get("TERNO_LLM_API_KEY") == "sk-direct-wins"
    del os.environ["TERNO_LLM_API_KEY"]
