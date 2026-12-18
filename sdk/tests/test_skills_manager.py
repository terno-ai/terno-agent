"""Tests for skills.manager and skills.tool — focusing on uncovered lines."""

from __future__ import annotations

from pathlib import Path

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.skills.manager import (
    Skill,
    SkillCatalog,
    SkillDiagnostic,
    _parse_simple_yaml,
    _parse_skill_file,
    _split_frontmatter,
    _unquote,
    discover_skills,
)
from terno_agent.skills.tool import ActivateSkillTool, _format_skill_content, _list_resources


# ── _unquote ─────────────────────────────────────────────────────── #

def test_unquote_single_quotes():
    assert _unquote("'hello'") == "hello"


def test_unquote_double_quotes():
    assert _unquote('"hello"') == "hello"


def test_unquote_no_quotes():
    assert _unquote("hello") == "hello"


def test_unquote_mixed_quotes():
    assert _unquote("'hello\"") == "'hello\""


# ── _split_frontmatter ──────────────────────────────────────────── #

def test_split_frontmatter_valid():
    raw = "---\nname: foo\n---\nbody text"
    fm, body = _split_frontmatter(raw)
    assert "name: foo" in fm
    assert "body text" in body


def test_split_frontmatter_no_leading_delimiter():
    assert _split_frontmatter("no delimiters") is None


def test_split_frontmatter_no_closing():
    assert _split_frontmatter("---\nfoo\nbar") is None


def test_split_frontmatter_empty():
    assert _split_frontmatter("") is None


# ── _parse_simple_yaml ──────────────────────────────────────────── #

def test_parse_yaml_basic():
    text = "name: my-skill\ndescription: does stuff"
    data = _parse_simple_yaml(text)
    assert data["name"] == "my-skill"
    assert data["description"] == "does stuff"


def test_parse_yaml_nested():
    text = "metadata:\n  key1: val1\n  key2: val2"
    data = _parse_simple_yaml(text)
    assert data["metadata"] == {"key1": "val1", "key2": "val2"}


def test_parse_yaml_comment_lines():
    text = "# comment\nname: foo"
    data = _parse_simple_yaml(text)
    assert data["name"] == "foo"


def test_parse_yaml_empty_value():
    text = "group:\n  sub: value"
    data = _parse_simple_yaml(text)
    assert isinstance(data["group"], dict)
    assert data["group"]["sub"] == "value"


def test_parse_yaml_no_colon():
    text = "just some text\nname: foo"
    data = _parse_simple_yaml(text)
    assert data.get("name") == "foo"


def test_parse_yaml_quoted_values():
    text = "name: 'my-skill'\ndescription: \"does stuff\""
    data = _parse_simple_yaml(text)
    assert data["name"] == "my-skill"
    assert data["description"] == "does stuff"


# ── _parse_skill_file ───────────────────────────────────────────── #

def test_parse_skill_file_valid(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("---\nname: my-skill\ndescription: does things\n---\nBody content")
    result = _parse_skill_file(skill_file)
    assert isinstance(result, Skill)
    assert result.name == "my-skill"
    assert result.description == "does things"


def test_parse_skill_file_missing_name(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("---\ndescription: does things\n---\nBody")
    result = _parse_skill_file(skill_file)
    assert isinstance(result, SkillDiagnostic)
    assert "missing required `name`" in result.message


def test_parse_skill_file_missing_description(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("---\nname: my-skill\n---\nBody")
    result = _parse_skill_file(skill_file)
    assert isinstance(result, SkillDiagnostic)
    assert "missing required `description`" in result.message


def test_parse_skill_file_long_description(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(f"---\nname: my-skill\ndescription: {'x' * 1025}\n---\nBody")
    result = _parse_skill_file(skill_file)
    assert isinstance(result, SkillDiagnostic)
    assert "1024" in result.message


def test_parse_skill_file_no_frontmatter(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("No frontmatter here")
    result = _parse_skill_file(skill_file)
    assert isinstance(result, SkillDiagnostic)
    assert "missing YAML frontmatter" in result.message


def test_parse_skill_file_unreadable(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("placeholder")
    skill_file.chmod(0o000)
    try:
        result = _parse_skill_file(skill_file)
        assert isinstance(result, SkillDiagnostic)
        assert "could not read" in result.message
    finally:
        skill_file.chmod(0o644)


def test_parse_skill_file_name_warnings(tmp_path):
    # name != parent dir name → triggers warning
    skill_dir = tmp_path / "wrong-dir"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("---\nname: other-name\ndescription: desc\n---\nBody")
    result = _parse_skill_file(skill_file)
    assert isinstance(result, Skill)
    assert "_warnings" in result.metadata


def test_parse_skill_file_bad_name_format(tmp_path):
    # name with uppercase → doesn't match _NAME_RE
    skill_dir = tmp_path / "Bad-Name"
    skill_dir.mkdir()
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("---\nname: Bad-Name\ndescription: desc\n---\nBody")
    result = _parse_skill_file(skill_file)
    assert isinstance(result, Skill)
    assert "_warnings" in result.metadata


# ── discover_skills ──────────────────────────────────────────────── #

def test_discover_no_skills(tmp_path):
    catalog = discover_skills(tmp_path, include_builtin=False, include_user=False)
    assert len(catalog.skills) == 0


def test_discover_with_allowlist(tmp_path):
    # Create two skills; only one allowed
    for name in ["allowed-skill", "blocked-skill"]:
        skill_dir = tmp_path / ".terno" / "skills" / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: desc\n---\nBody"
        )
    catalog = discover_skills(
        tmp_path,
        include_builtin=False,
        include_user=False,
        allowlist=["allowed-skill"],
    )
    assert "allowed-skill" in catalog.skills
    assert "blocked-skill" not in catalog.skills


def test_discover_shadowing(tmp_path):
    # Skill in two roots → later wins and diagnostic is emitted
    root1 = tmp_path / "root1"
    root2 = tmp_path / "root2"
    for root in [root1, root2]:
        skill_dir = root / "my-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: my-skill\ndescription: desc\n---\nBody"
        )
    catalog = discover_skills(
        tmp_path,
        include_builtin=False,
        include_user=False,
        extra_roots=[root1, root2],
    )
    assert "my-skill" in catalog.skills
    assert any("shadows" in d.message for d in catalog.diagnostics)


def test_discover_diagnostic_on_parse_error(tmp_path):
    skill_dir = tmp_path / ".terno" / "skills" / "bad-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("No frontmatter")
    catalog = discover_skills(tmp_path, include_builtin=False, include_user=False)
    assert len(catalog.diagnostics) > 0


def test_discover_nonexistent_root(tmp_path):
    catalog = discover_skills(
        tmp_path,
        include_builtin=False,
        include_user=False,
        extra_roots=[tmp_path / "nonexistent"],
    )
    assert len(catalog.skills) == 0


# ── SkillCatalog ─────────────────────────────────────────────────── #

def test_catalog_prompt_section_empty():
    catalog = SkillCatalog()
    assert catalog.prompt_section() == ""


def test_catalog_prompt_section_with_skills():
    catalog = SkillCatalog(
        skills={
            "foo": Skill(name="foo", description="does foo", path=Path("/s/foo"), body="b"),
        }
    )
    section = catalog.prompt_section()
    assert "Agent Skills" in section
    assert "foo" in section
    assert "does foo" in section


# ── ActivateSkillTool ────────────────────────────────────────────── #

def test_activate_skill_schema():
    catalog = SkillCatalog(
        skills={
            "s1": Skill(name="s1", description="d1", path=Path("/s1"), body="body"),
        }
    )
    tool = ActivateSkillTool(catalog)
    schema = tool.schema
    assert schema.name == "activate_skill"
    assert "s1" in schema.parameters["properties"]["name"]["enum"]


def test_activate_skill_success(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    catalog = SkillCatalog(
        skills={
            "my-skill": Skill(
                name="my-skill",
                description="d1",
                path=skill_dir / "SKILL.md",
                body="Do these things",
            ),
        }
    )
    tool = ActivateSkillTool(catalog)
    result = tool.run(name="my-skill")
    assert "Do these things" in result
    assert "my-skill" in result


def test_activate_skill_unknown():
    catalog = SkillCatalog()
    tool = ActivateSkillTool(catalog)
    with pytest.raises(ToolError, match="Unknown skill"):
        tool.run(name="nonexistent")


def test_activate_skill_empty_name():
    catalog = SkillCatalog()
    tool = ActivateSkillTool(catalog)
    with pytest.raises(ToolError):
        tool.run(name="")


# ── _list_resources ──────────────────────────────────────────────── #

def test_list_resources_basic(tmp_path):
    (tmp_path / "SKILL.md").write_text("ignored")
    (tmp_path / "helper.py").write_text("code")
    (tmp_path / "data.json").write_text("{}")
    resources = _list_resources(tmp_path, max_resources=50)
    assert "helper.py" in resources
    assert "data.json" in resources
    # SKILL.md should be excluded
    assert "SKILL.md" not in resources


def test_list_resources_cap(tmp_path):
    for i in range(10):
        (tmp_path / f"file{i}.txt").write_text("")
    resources = _list_resources(tmp_path, max_resources=3)
    assert len(resources) == 4  # 3 files + 1 "... capped" message
    assert "capped" in resources[-1]


def test_list_resources_skips_pycache(tmp_path):
    pycache = tmp_path / "__pycache__"
    pycache.mkdir()
    (pycache / "mod.pyc").write_text("")
    (tmp_path / "code.py").write_text("")
    resources = _list_resources(tmp_path, max_resources=50)
    assert all("__pycache__" not in r for r in resources)


# ── _format_skill_content ────────────────────────────────────────── #

def test_format_skill_content_with_resources(tmp_path):
    (tmp_path / "helper.py").write_text("code")
    skill = Skill(name="s", description="d", path=tmp_path / "SKILL.md", body="instructions")
    result = _format_skill_content(skill, max_resources=50)
    assert "<skill_content" in result
    assert "helper.py" in result
    assert "<skill_resources>" in result


def test_format_skill_content_no_resources(tmp_path):
    skill = Skill(name="s", description="d", path=tmp_path / "SKILL.md", body="instructions")
    result = _format_skill_content(skill, max_resources=50)
    assert "<skill_resources>" not in result
