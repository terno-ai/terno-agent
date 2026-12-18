"""Verify TernoAgent registers the right tools regardless of sandbox config."""

from __future__ import annotations

from terno_agent.agents.terno import TernoAgent
from terno_agent.sandbox.local import LocalSandbox


class _DummyLLM:
    model = "dummy"

    def complete(self, *args, **kwargs):  # pragma: no cover - not called here
        raise AssertionError("LLM should not be invoked in this test")


def test_run_python_available_without_sandbox():
    agent = TernoAgent(_DummyLLM())
    assert "run_python" in agent.tools
    for name in (
        "read_file",
        "write_file",
        "edit_file",
        "bash",
        "task_create",
        "task_list",
        "task_get",
        "task_update",
        "spawn_agent",
    ):
        assert name in agent.tools


def test_run_python_registered_with_sandbox():
    agent = TernoAgent(_DummyLLM(), sandbox=LocalSandbox())
    assert "run_python" in agent.tools


def test_instructions_kwarg_appended_to_prompt():
    agent = TernoAgent(_DummyLLM(), instructions="Always reply in French.")
    assert "# Additional Instructions" in agent.system_prompt
    assert "Always reply in French." in agent.system_prompt


def test_instructions_file_and_kwarg_combined(tmp_path, monkeypatch):
    from terno_agent import settings as settings_mod

    proj_dir = tmp_path / ".terno"
    proj_dir.mkdir()
    (proj_dir / "instructions.md").write_text("From file.", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "_USER_SETTINGS_DIR", tmp_path / "none")
    monkeypatch.chdir(tmp_path)
    agent = TernoAgent(_DummyLLM(), instructions="From kwarg.")
    assert "From file." in agent.system_prompt
    assert "From kwarg." in agent.system_prompt
    assert agent.system_prompt.index("From file.") < agent.system_prompt.index("From kwarg.")
