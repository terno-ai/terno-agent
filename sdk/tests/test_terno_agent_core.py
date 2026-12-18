"""Tests for agents/terno.py — constructor, helpers, and static methods."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.agents.terno import (
    TernoAgent,
    _resolve_permissions,
    _sandbox_options,
    _warn_no_sandbox,
    _with_instructions,
    _with_skill_catalog,
    _wrap_memory_extractor,
)
from terno_agent.config import Config
from terno_agent.core.exceptions import ConfigError, SandboxError
from terno_agent.core.hooks import HookContext
from terno_agent.core.permissions import PermissionMode, PermissionPolicy
from terno_agent.skills.manager import SkillCatalog, Skill


# ── _with_instructions ───────────────────────────────────────────── #

def test_with_instructions_no_instructions():
    result = _with_instructions("base", None)
    with patch("terno_agent.agents.terno.load_instructions", return_value=""):
        result = _with_instructions("base", None)
    assert result == "base"


def test_with_instructions_explicit_only():
    with patch("terno_agent.agents.terno.load_instructions", return_value=""):
        result = _with_instructions("base", "extra stuff")
    assert "Additional Instructions" in result
    assert "extra stuff" in result


def test_with_instructions_file_only():
    with patch("terno_agent.agents.terno.load_instructions", return_value="from file"):
        result = _with_instructions("base", None)
    assert "from file" in result


def test_with_instructions_both():
    with patch("terno_agent.agents.terno.load_instructions", return_value="from file"):
        result = _with_instructions("base", "explicit")
    assert "from file" in result
    assert "explicit" in result


# ── _with_skill_catalog ──────────────────────────────────────────── #

def test_with_skill_catalog_empty():
    catalog = SkillCatalog()
    result = _with_skill_catalog("base", catalog)
    assert result == "base"


def test_with_skill_catalog_with_skills():
    catalog = SkillCatalog(skills={
        "foo": Skill(name="foo", description="d", path=Path("/s"), body="b"),
    })
    result = _with_skill_catalog("base", catalog)
    assert "Agent Skills" in result
    assert "foo" in result


# ── _resolve_permissions ─────────────────────────────────────────── #

def test_resolve_permissions_default():
    result = _resolve_permissions(
        permission_policy=None,
        permission_hook=None,
        permission_mode=None,
        allow_rules=None,
        on_permission_request=None,
    )
    assert isinstance(result, PermissionPolicy)


def test_resolve_permissions_explicit_policy():
    policy = PermissionPolicy()
    result = _resolve_permissions(
        permission_policy=policy,
        permission_hook=None,
        permission_mode=None,
        allow_rules=None,
        on_permission_request=None,
    )
    assert result is policy


def test_resolve_permissions_convenience_mode():
    result = _resolve_permissions(
        permission_policy=None,
        permission_hook=None,
        permission_mode=PermissionMode.ALLOW_ALL,
        allow_rules=None,
        on_permission_request=None,
    )
    assert isinstance(result, PermissionPolicy)


def test_resolve_permissions_convenience_rules():
    result = _resolve_permissions(
        permission_policy=None,
        permission_hook=None,
        permission_mode=None,
        allow_rules=["read_file"],
        on_permission_request=None,
    )
    assert isinstance(result, PermissionPolicy)


def test_resolve_permissions_raw_hook():
    hook = MagicMock()
    result = _resolve_permissions(
        permission_policy=None,
        permission_hook=hook,
        permission_mode=None,
        allow_rules=None,
        on_permission_request=None,
    )
    assert result is hook


def test_resolve_permissions_conflict():
    with pytest.raises(ConfigError, match="at most one"):
        _resolve_permissions(
            permission_policy=PermissionPolicy(),
            permission_hook=MagicMock(),
            permission_mode=None,
            allow_rules=None,
            on_permission_request=None,
        )


def test_resolve_permissions_hook_plus_convenience_conflict():
    with pytest.raises(ConfigError, match="at most one"):
        _resolve_permissions(
            permission_policy=None,
            permission_hook=MagicMock(),
            permission_mode=PermissionMode.ALLOW_ALL,
            allow_rules=None,
            on_permission_request=None,
        )


# ── _sandbox_options ─────────────────────────────────────────────── #

def test_sandbox_options_docker():
    config = Config(
        llm_api_key="k",
        sandbox_image="myimage",
        sandbox_persist=True,
        sandbox_container_name="mycontainer",
    )
    opts = _sandbox_options(config, "docker")
    assert opts["image"] == "myimage"
    assert opts["persist"] is True
    assert opts["container_name"] == "mycontainer"


def test_sandbox_options_non_docker():
    config = Config(llm_api_key="k")
    opts = _sandbox_options(config, "local")
    assert "image" not in opts


def test_sandbox_options_user_overrides():
    config = Config(llm_api_key="k", sandbox_options={"image": "override"})
    opts = _sandbox_options(config, "docker")
    assert opts["image"] == "override"


# ── _wrap_memory_extractor ──────────────────────────────────────── #

def test_wrap_memory_extractor_calls_extract():
    extractor = MagicMock()
    hook = _wrap_memory_extractor(extractor)
    ctx = MagicMock(spec=HookContext)
    ctx.run = None
    ctx.history = ["msg1", "msg2"]
    hook(ctx)
    extractor.extract.assert_called_once_with(["msg1", "msg2"])


def test_wrap_memory_extractor_skips_on_cancel():
    extractor = MagicMock()
    hook = _wrap_memory_extractor(extractor)
    ctx = MagicMock(spec=HookContext)
    ctx.run = MagicMock()
    ctx.run.cancelled = True
    hook(ctx)
    extractor.extract.assert_not_called()


# ── _warn_no_sandbox ─────────────────────────────────────────────── #

def test_warn_no_sandbox_primary_only(caplog):
    with caplog.at_level(logging.DEBUG, logger="terno_agent.agents.terno"):
        _warn_no_sandbox("docker", SandboxError("docker gone"), fallback_tried=None)
    assert "docker" in caplog.text
    assert "docker gone" in caplog.text


def test_warn_no_sandbox_with_fallback(caplog):
    with caplog.at_level(logging.DEBUG, logger="terno_agent.agents.terno"):
        _warn_no_sandbox(
            "docker",
            SandboxError("docker gone"),
            fallback_tried=("local", SandboxError("local fail")),
        )
    assert "docker gone" in caplog.text
    assert "local fail" in caplog.text
    assert "fallback" in caplog.text


# ── TernoAgent constructor validation ────────────────────────────── #

def _make_llm():
    llm = MagicMock()
    llm.format_messages.return_value = []
    return llm


def test_agent_max_parallel_tools_zero():
    with pytest.raises(ConfigError, match="max_parallel_tools"):
        TernoAgent(_make_llm(), max_parallel_tools=0)


def test_agent_max_iterations_zero():
    with pytest.raises(ConfigError, match="max_iterations"):
        TernoAgent(_make_llm(), max_iterations=0)


def test_agent_max_tools_zero():
    with pytest.raises(ConfigError, match="max_tools"):
        TernoAgent(_make_llm(), max_tools=0)


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_basic_construction(_mock_inst):
    llm = _make_llm()
    agent = TernoAgent(llm, system_prompt="test prompt")
    assert agent.name == "terno"
    assert agent.workdir == Path.cwd().resolve()


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_instructions(_mock_inst):
    llm = _make_llm()
    agent = TernoAgent(llm, instructions="custom instructions")
    assert "custom instructions" in agent.system_prompt


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_skills(_mock_inst, tmp_path):
    llm = _make_llm()
    catalog = SkillCatalog(skills={
        "s1": Skill(name="s1", description="d", path=tmp_path / "SKILL.md", body="b"),
    })
    agent = TernoAgent(llm, skill_catalog=catalog)
    assert "s1" in agent.system_prompt
    assert any(t.schema.name == "activate_skill" for t in agent.tools.values())


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_ask_callback(_mock_inst):
    llm = _make_llm()
    callback = MagicMock()
    agent = TernoAgent(llm, ask_callback=callback)
    assert any(t.schema.name == "ask_user" for t in agent.tools.values())


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_permission_policy(_mock_inst):
    llm = _make_llm()
    policy = PermissionPolicy()
    agent = TernoAgent(llm, permission_policy=policy)
    assert agent.permissions is policy


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_memory_store(_mock_inst, tmp_path):
    from terno_agent.memory.store import MemoryStore
    llm = _make_llm()
    store = MemoryStore(workdir=tmp_path)
    agent = TernoAgent(llm, memory_store=store)
    assert any(t.schema.name == "search_memory" for t in agent.tools.values())


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_cancel_and_reset(_mock_inst):
    llm = _make_llm()
    agent = TernoAgent(llm)
    assert not agent.cancel_token.is_cancelled
    agent.cancel()
    assert agent.cancel_token.is_cancelled
    agent.reset_cancel()
    assert not agent.cancel_token.is_cancelled


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_cancel_with_mcp(_mock_inst):
    llm = _make_llm()
    mcp = MagicMock()
    mcp.tools.return_value = []
    agent = TernoAgent(llm, mcp_manager=mcp)
    agent.cancel()
    assert agent.cancel_token.is_cancelled


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_emit_task_update(_mock_inst):
    from terno_agent.tools.tasks import InMemoryTaskStore
    llm = _make_llm()
    store = InMemoryTaskStore()
    agent = TernoAgent(llm, task_store=store, wire_task_events=True)
    events = []
    agent.on_event = lambda e: events.append(e)
    store.create("test task")


# ── TernoAgent with tool_output_limiter ──────────────────────────── #

@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_tool_output_limiter(_mock_inst, tmp_path):
    from terno_agent.core.tool_output import ToolOutputLimiter
    llm = _make_llm()
    limiter = MagicMock(spec=ToolOutputLimiter)
    agent = TernoAgent(llm, tool_output_limiter=limiter)
    assert agent is not None


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_deferred_mcp(_mock_inst):
    from terno_agent.mcp.tool import McpTool
    llm = _make_llm()
    mcp = MagicMock()
    tool = MagicMock(spec=McpTool)
    tool.schema = MagicMock()
    tool.schema.name = "mcp_tool"
    tool.schema.description = "mcp desc"
    tool.schema.to_dict.return_value = {"name": "mcp_tool", "description": "mcp desc", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}
    mcp.tools.return_value = [tool]
    agent = TernoAgent(llm, mcp_manager=mcp, defer_mcp_tools=True, defer_mcp_min_tokens=0)
    assert any(t.schema.name == "tool_search" for t in agent.tools.values())


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_schedule_store(_mock_inst):
    from terno_agent.tools.schedules import ScheduleStore
    llm = _make_llm()
    store = MagicMock(spec=ScheduleStore)
    agent = TernoAgent(llm, schedule_store=store, defer_schedule_tools=False)
    tool_names = [t.schema.name for t in agent.tools.values()]
    assert any("schedule" in n for n in tool_names)


@patch("terno_agent.agents.terno.load_instructions", return_value="")
def test_agent_with_background(_mock_inst):
    llm = _make_llm()
    bg = MagicMock()
    bg.take_notices = MagicMock(return_value=[])
    agent = TernoAgent(llm, background=bg)
    assert agent.background is bg


# ── _init_sandbox ─────────────────────────────────────────────────── #

def test_init_sandbox_none():
    from terno_agent.agents.terno import _init_sandbox
    config = Config(llm_api_key="k", sandbox="none")
    assert _init_sandbox(config) is None


@patch("terno_agent.agents.terno.create_sandbox")
def test_init_sandbox_primary_success(mock_cs):
    from terno_agent.agents.terno import _init_sandbox
    mock_sb = MagicMock()
    mock_cs.return_value = mock_sb
    config = Config(llm_api_key="k", sandbox="local")
    result = _init_sandbox(config)
    assert result is mock_sb


@patch("terno_agent.agents.terno.create_sandbox")
def test_init_sandbox_fallback(mock_cs, caplog):
    from terno_agent.agents.terno import _init_sandbox
    fallback_sb = MagicMock()
    mock_cs.side_effect = [SandboxError("docker fail"), fallback_sb]
    config = Config(llm_api_key="k", sandbox="docker", sandbox_fallback="local")
    with caplog.at_level(logging.DEBUG, logger="terno_agent.agents.terno"):
        result = _init_sandbox(config)
    assert result is fallback_sb
    assert "falling back" in caplog.text


@patch("terno_agent.agents.terno.create_sandbox")
def test_init_sandbox_both_fail(mock_cs, caplog):
    from terno_agent.agents.terno import _init_sandbox
    mock_cs.side_effect = [SandboxError("docker fail"), SandboxError("local fail")]
    config = Config(llm_api_key="k", sandbox="docker", sandbox_fallback="local")
    with caplog.at_level(logging.DEBUG, logger="terno_agent.agents.terno"):
        result = _init_sandbox(config)
    assert result is None
    assert "fallback" in caplog.text


@patch("terno_agent.agents.terno.create_sandbox")
def test_init_sandbox_no_fallback(mock_cs, caplog):
    from terno_agent.agents.terno import _init_sandbox
    mock_cs.side_effect = SandboxError("broken")
    config = Config(llm_api_key="k", sandbox="docker", sandbox_fallback="")
    with caplog.at_level(logging.DEBUG, logger="terno_agent.agents.terno"):
        result = _init_sandbox(config)
    assert result is None


# ── _select_mcp_session_factory ───────────────────────────────────── #

def test_select_mcp_require_sandbox_no_sandbox():
    from terno_agent.agents.terno import _select_mcp_session_factory
    config = Config(llm_api_key="k", mcp_require_sandbox=True)
    assert _select_mcp_session_factory(config, None) is None


@patch("terno_agent.agents.terno.sandbox_mcp_session_factory")
def test_select_mcp_require_sandbox_with_sandbox(mock_factory):
    from terno_agent.agents.terno import _select_mcp_session_factory
    config = Config(llm_api_key="k", mcp_require_sandbox=True)
    sandbox = MagicMock()
    result = _select_mcp_session_factory(config, sandbox)
    mock_factory.assert_called_once()


@patch("terno_agent.agents.terno.sandbox_mcp_supported", return_value=False)
def test_select_mcp_no_require_unsupported(mock_sms):
    from terno_agent.agents.terno import _select_mcp_session_factory
    config = Config(llm_api_key="k", mcp_require_sandbox=False)
    sandbox = MagicMock()
    result = _select_mcp_session_factory(config, sandbox)
    assert result is None


# ── _build_background ─────────────────────────────────────────────── #

def test_build_background_no_sandbox(caplog):
    from terno_agent.agents.terno import _build_background
    config = Config(llm_api_key="k")
    with caplog.at_level(logging.DEBUG, logger="terno_agent.agents.terno"):
        result = _build_background(config, None, workdir=Path("/tmp"))
    assert result is None
    assert "no sandbox" in caplog.text


def test_build_background_with_sandbox():
    from terno_agent.agents.terno import _build_background
    from terno_agent.sandbox.local import LocalSandbox
    config = Config(llm_api_key="k")
    sandbox = MagicMock(spec=LocalSandbox)
    result = _build_background(config, sandbox, workdir=Path("/tmp"))
    assert result is not None


# ── from_config ──────────────────────────────────────────────────── #

def test_from_config_no_api_key():
    config = Config(llm_api_key="")
    with pytest.raises(ConfigError, match="No LLM API key"):
        TernoAgent.from_config(config)


@patch("terno_agent.agents.terno.load_instructions", return_value="")
@patch("terno_agent.agents.terno.create_llm_client")
@patch("terno_agent.agents.terno._init_sandbox", return_value=None)
@patch("terno_agent.agents.terno._build_memory", return_value=(None, None, None))
@patch("terno_agent.agents.terno._build_memory_context", return_value=None)
@patch("terno_agent.agents.terno.discover_skills", return_value=MagicMock(skills={}, prompt_section=MagicMock(return_value="")))
def test_from_config_basic_success(_sk, _mc, _bm, _is, mock_llm, _inst):
    mock_llm.return_value = _make_llm()
    config = Config(llm_api_key="test-key", skills_enabled=False)
    agent = TernoAgent.from_config(config)
    assert agent is not None


@patch("terno_agent.agents.terno.load_instructions", return_value="")
@patch("terno_agent.agents.terno.create_llm_client")
@patch("terno_agent.agents.terno._init_sandbox", return_value=None)
@patch("terno_agent.agents.terno._build_memory", return_value=(None, None, None))
@patch("terno_agent.agents.terno._build_memory_context", return_value=None)
@patch("terno_agent.agents.terno.discover_skills", return_value=MagicMock(skills={}, prompt_section=MagicMock(return_value="")))
def test_from_config_with_compaction(_sk, _mc, _bm, _is, mock_llm, _inst):
    mock_llm.return_value = _make_llm()
    config = Config(
        llm_api_key="test-key",
        skills_enabled=False,
        compaction_enabled=True,
        compaction_model="claude-haiku-3-5",
    )
    agent = TernoAgent.from_config(config)
    assert agent is not None
