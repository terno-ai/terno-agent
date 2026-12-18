"""Tests for wiki modules: paths, builder, agent, concept, bundle, frontmatter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.wiki.concept import Concept, ConceptError
from terno_agent.wiki.bundle import KnowledgeBundle


# ===========================================================================
# wiki/paths.py
# ===========================================================================


def test_slugify_basic():
    from terno_agent.wiki.paths import slugify

    assert slugify("Users") == "users"
    assert slugify("user_accounts") == "user_accounts"


def test_slugify_special_chars():
    from terno_agent.wiki.paths import slugify

    assert slugify("My Table (v2)") == "my-table-v2"
    assert slugify("foo--bar") == "foo-bar"


def test_slugify_empty():
    from terno_agent.wiki.paths import slugify

    assert slugify("") == "datasource"
    assert slugify("   ") == "datasource"


def test_slugify_long():
    from terno_agent.wiki.paths import slugify

    result = slugify("a" * 100)
    assert len(result) <= 64


def test_knowledge_root_default(tmp_path):
    from terno_agent.wiki.paths import knowledge_root

    with patch.dict("os.environ", {}, clear=False):
        if "TERNO_KNOWLEDGE_HOME" in __import__("os").environ:
            del __import__("os").environ["TERNO_KNOWLEDGE_HOME"]
        result = knowledge_root(tmp_path)
        assert result == (tmp_path / ".terno" / "knowledge").resolve()


def test_knowledge_root_env_override(tmp_path, monkeypatch):
    from terno_agent.wiki.paths import knowledge_root

    monkeypatch.setenv("TERNO_KNOWLEDGE_HOME", str(tmp_path / "custom"))
    result = knowledge_root(tmp_path)
    assert result == (tmp_path / "custom").resolve()


def test_bundle_dir(tmp_path, monkeypatch):
    from terno_agent.wiki.paths import bundle_dir

    monkeypatch.delenv("TERNO_KNOWLEDGE_HOME", raising=False)
    result = bundle_dir(tmp_path, "Sales DB")
    assert result == (tmp_path / ".terno" / "knowledge" / "sales-db").resolve()


def test_user_memory_dir(tmp_path):
    from terno_agent.wiki.paths import user_memory_dir

    result = user_memory_dir(tmp_path, "acme", "alice")
    assert result == (tmp_path / "acme" / "alice" / "memory").resolve()


def test_org_memory_dir(tmp_path):
    from terno_agent.wiki.paths import org_memory_dir

    result = org_memory_dir(tmp_path, "acme")
    assert result == (tmp_path / "acme" / "memory").resolve()


def test_workspace_memory_dirs_full(tmp_path):
    from terno_agent.wiki.paths import workspace_memory_dirs

    user_dir, org_dir = workspace_memory_dirs(
        user_workspace_root=tmp_path / "user",
        org_workspace_root=tmp_path / "org",
        org="acme",
        username="bob",
    )
    assert user_dir is not None
    assert org_dir is not None
    assert "memory" in str(user_dir)
    assert "memory" in str(org_dir)


def test_workspace_memory_dirs_partial():
    from terno_agent.wiki.paths import workspace_memory_dirs

    user_dir, org_dir = workspace_memory_dirs(
        user_workspace_root=None,
        org_workspace_root=None,
        org="acme",
        username="bob",
    )
    assert user_dir is None
    assert org_dir is None


def test_workspace_memory_dirs_missing_username():
    from terno_agent.wiki.paths import workspace_memory_dirs

    user_dir, org_dir = workspace_memory_dirs(
        user_workspace_root="/some/root",
        org_workspace_root="/some/org",
        org="acme",
        username="",
    )
    assert user_dir is None
    assert org_dir is not None


def test_workspace_memory_dirs_missing_org():
    from terno_agent.wiki.paths import workspace_memory_dirs

    user_dir, org_dir = workspace_memory_dirs(
        user_workspace_root="/some/root",
        org_workspace_root="/some/org",
        org="",
        username="bob",
    )
    assert user_dir is None
    assert org_dir is None


# ===========================================================================
# wiki/builder.py
# ===========================================================================


class _FakeDB:
    dialect = "postgresql"

    def __init__(self, tables=None, table_info=None, sample_data=None):
        self._tables = tables or []
        self._info = table_info or {}
        self._sample = sample_data or {}

    def list_tables(self):
        return self._tables

    def describe_table(self, name):
        return self._info.get(name, {"columns": [], "primary_key": [], "foreign_keys": []})


def test_build_report_to_dict():
    from terno_agent.wiki.builder import BuildReport

    r = BuildReport(datasource="test", tables_written=["a"], enriched=True)
    d = r.to_dict()
    assert d["datasource"] == "test"
    assert d["tables_written"] == ["a"]
    assert d["enriched"] is True


def test_builder_no_llm(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    db = _FakeDB(
        tables=["users"],
        table_info={
            "users": {
                "columns": [
                    {"name": "id", "type": "integer", "nullable": False},
                    {"name": "name", "type": "text", "nullable": True},
                ],
                "primary_key": ["id"],
                "foreign_keys": [],
            }
        },
    )
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, today="2024-01-01")
    report = agent.build()
    assert "users" in report.tables_written
    assert report.enriched is False
    assert bundle.exists()
    concept = bundle.read_concept("tables/users")
    assert concept is not None
    assert "id" in concept.body


def test_builder_skips_existing(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    db = _FakeDB(
        tables=["users"],
        table_info={"users": {"columns": [], "primary_key": [], "foreign_keys": []}},
    )
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, today="2024-01-01")
    agent.build()
    report2 = agent.build(refresh=False)
    assert "users" in report2.tables_skipped
    assert report2.tables_written == []


def test_builder_refresh_overwrites(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    db = _FakeDB(
        tables=["t1"],
        table_info={"t1": {"columns": [], "primary_key": [], "foreign_keys": []}},
    )
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, today="2024-01-01")
    agent.build()
    report2 = agent.build(refresh=True)
    assert "t1" in report2.tables_written


def test_builder_max_tables_truncation(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    tables = [f"t{i}" for i in range(10)]
    db = _FakeDB(
        tables=tables,
        table_info={t: {"columns": [], "primary_key": [], "foreign_keys": []} for t in tables},
    )
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, max_tables=3, today="2024-01-01")
    report = agent.build()
    assert len(report.tables_written) == 3
    assert len(report.tables_truncated) == 7


def test_builder_filter_tables(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    db = _FakeDB(
        tables=["a", "b", "c"],
        table_info={t: {"columns": [], "primary_key": [], "foreign_keys": []} for t in "abc"},
    )
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, today="2024-01-01")
    report = agent.build(tables=["b"])
    assert report.tables_written == ["b"]


def test_columns_section():
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    cols = [{"name": "id", "type": "int", "nullable": False}]
    section = DatasourceKnowledgeAgent._columns_section(cols, ["id"], {"id": "primary key"})
    assert "| `id` |" in section
    assert "PK" in section
    assert "primary key" in section


def test_relationships_section_empty():
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    assert DatasourceKnowledgeAgent._relationships_section([]) == ""


def test_relationships_section_with_fks():
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    fks = [{"columns": ["user_id"], "references": {"table": "users", "columns": ["id"]}}]
    section = DatasourceKnowledgeAgent._relationships_section(fks)
    assert "users" in section
    assert "`user_id`" in section


def test_parse_enrichment_valid():
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    text = '{"summary": "test", "overview": "desc", "columns": {"id": "pk"}, "notes": ["note1"]}'
    result = DatasourceKnowledgeAgent._parse_enrichment(text)
    assert result["summary"] == "test"
    assert result["columns"]["id"] == "pk"


def test_parse_enrichment_code_fence():
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    text = '```json\n{"summary": "test"}\n```'
    result = DatasourceKnowledgeAgent._parse_enrichment(text)
    assert result["summary"] == "test"


def test_parse_enrichment_invalid():
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    assert DatasourceKnowledgeAgent._parse_enrichment("not json") == {}
    assert DatasourceKnowledgeAgent._parse_enrichment("") == {}
    assert DatasourceKnowledgeAgent._parse_enrichment(None) == {}


def test_parse_enrichment_non_dict():
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    assert DatasourceKnowledgeAgent._parse_enrichment("[1, 2, 3]") == {}


def test_builder_with_llm_enrichment(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent
    from terno_agent.core.messages import AssistantMessage

    mock_llm = MagicMock()
    response = MagicMock()
    response.message = AssistantMessage(
        content='{"summary": "User table", "overview": "Stores users", "columns": {"id": "pk"}, "notes": ["watch nulls"]}'
    )
    mock_llm.complete.return_value = response

    db = _FakeDB(
        tables=["users"],
        table_info={
            "users": {
                "columns": [{"name": "id", "type": "int", "nullable": False}],
                "primary_key": ["id"],
                "foreign_keys": [],
            }
        },
    )
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=mock_llm, today="2024-01-01")
    report = agent.build()
    assert report.enriched is True
    concept = bundle.read_concept("tables/users")
    assert "User table" in concept.body or "User table" in concept.summary


def test_builder_llm_enrichment_failure(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    mock_llm = MagicMock()
    mock_llm.complete.side_effect = RuntimeError("LLM error")

    db = _FakeDB(
        tables=["users"],
        table_info={
            "users": {"columns": [], "primary_key": [], "foreign_keys": []},
        },
    )
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=mock_llm, today="2024-01-01")
    report = agent.build()
    assert "users" in report.tables_written


def test_overview_concept(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    db = _FakeDB(tables=["a", "b"])
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, today="2024-01-01")
    concept = agent._overview_concept(["a", "b", "c"], ["a", "b"])
    assert concept.type == "datasource"
    assert "3 tables" in concept.summary
    assert "2 documented" in concept.body


def test_enrich_payload(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    db = _FakeDB(tables=[])
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, today="2024-01-01")
    info = {
        "columns": [{"name": "id", "type": "int"}],
        "primary_key": ["id"],
        "foreign_keys": [],
    }
    payload = agent._enrich_payload("users", info)
    assert "Table: users" in payload
    assert "Primary key" in payload


def test_jsonable():
    from terno_agent.wiki.builder import _jsonable

    assert _jsonable("hello") == "hello"
    assert _jsonable(42) == 42
    assert _jsonable(3.14) == 3.14
    assert _jsonable(True) is True
    assert _jsonable(None) is None
    from datetime import date
    assert isinstance(_jsonable(date(2024, 1, 1)), str)


def test_table_concept_with_enrichment(tmp_path):
    from terno_agent.wiki.builder import DatasourceKnowledgeAgent

    db = _FakeDB(tables=[])
    bundle = KnowledgeBundle(tmp_path / "bundle", name="testdb")
    agent = DatasourceKnowledgeAgent(db=db, bundle=bundle, llm=None, today="2024-01-01")
    info = {
        "columns": [{"name": "id", "type": "int", "nullable": False}],
        "primary_key": ["id"],
        "foreign_keys": [{"columns": ["dept_id"], "references": {"table": "depts", "columns": ["id"]}}],
    }
    enrichment = {
        "summary": "Main user table",
        "overview": "Overview paragraph",
        "columns": {"id": "auto-increment pk"},
        "notes": ["Watch for nulls", ""],
    }
    concept = agent._table_concept("tables/users", "users", info, enrichment)
    assert concept.summary == "Main user table"
    assert "Overview" in concept.body
    assert "Notes & Gotchas" in concept.body
    assert "Relationships" in concept.body
    assert concept.metadata["source"] == "introspection+llm"


# ===========================================================================
# wiki/agent.py — latest_exchange
# ===========================================================================


def test_latest_exchange_empty():
    from terno_agent.wiki.agent import latest_exchange

    u, a = latest_exchange([])
    assert u == ""
    assert a == ""


def test_latest_exchange_with_messages():
    from terno_agent.core.messages import AssistantMessage, SystemMessage, UserMessage
    from terno_agent.wiki.agent import latest_exchange

    trace = [
        SystemMessage("system"),
        UserMessage("hello"),
        AssistantMessage(content="hi"),
        UserMessage("goodbye"),
        AssistantMessage(content="bye"),
    ]
    u, a = latest_exchange(trace)
    assert u == "goodbye"
    assert a == "bye"


def test_latest_exchange_empty_assistant():
    from terno_agent.core.messages import AssistantMessage, UserMessage
    from terno_agent.wiki.agent import latest_exchange

    trace = [
        UserMessage("hello"),
        AssistantMessage(content=""),
    ]
    u, a = latest_exchange(trace)
    assert u == "hello"
    assert a == ""


def test_latest_exchange_multipart_user():
    from terno_agent.core.messages import UserMessage
    from terno_agent.wiki.agent import latest_exchange

    part = MagicMock()
    part.text = "part1"
    part2 = MagicMock()
    part2.text = "part2"
    trace = [UserMessage([part, part2])]
    u, a = latest_exchange(trace)
    assert "part1" in u
    assert "part2" in u


# ===========================================================================
# wiki/agent.py — MemoryAgent
# ===========================================================================


def test_memory_agent_init(tmp_path):
    from terno_agent.wiki.agent import MemoryAgent

    mock_llm = MagicMock()
    agent = MemoryAgent(
        llm=mock_llm,
        user_root=tmp_path / "user",
        datasource="testdb",
    )
    assert agent.datasource == "testdb"
    assert agent.user_root == (tmp_path / "user").resolve()
    assert agent.org_root is None


def test_memory_agent_init_with_org(tmp_path):
    from terno_agent.wiki.agent import MemoryAgent

    mock_llm = MagicMock()
    agent = MemoryAgent(
        llm=mock_llm,
        user_root=tmp_path / "user",
        datasource="testdb",
        org_root=tmp_path / "org",
        is_org_admin=True,
    )
    assert agent.org_root == (tmp_path / "org").resolve()
    assert agent.is_org_admin is True


def test_memory_agent_usage(tmp_path):
    from terno_agent.wiki.agent import MemoryAgent

    mock_llm = MagicMock()
    agent = MemoryAgent(
        llm=mock_llm,
        user_root=tmp_path / "user",
        datasource="testdb",
    )
    assert agent.usage is agent._agent.usage


# ===========================================================================
# wiki/concept.py
# ===========================================================================


def test_concept_basic():
    c = Concept(concept_id="tables/users", title="Users", type="table")
    assert c.concept_id == "tables/users"


def test_concept_strips_slashes():
    c = Concept(concept_id="/tables/users/", title="Users", type="table")
    assert c.concept_id == "tables/users"


def test_concept_empty_id_raises():
    with pytest.raises(ConceptError, match="non-empty"):
        Concept(concept_id="", title="Users", type="table")


def test_concept_empty_title_raises():
    with pytest.raises(ConceptError, match="missing a title"):
        Concept(concept_id="x", title="  ", type="table")


def test_concept_empty_type_raises():
    with pytest.raises(ConceptError, match="missing a type"):
        Concept(concept_id="x", title="Users", type="")


def test_concept_frontmatter():
    c = Concept(
        concept_id="x", title="Users", type="table",
        summary="A table", metadata={"updated": "2024-01-01"},
    )
    fm = c.frontmatter()
    assert fm["title"] == "Users"
    assert fm["type"] == "table"
    assert fm["summary"] == "A table"
    assert fm["updated"] == "2024-01-01"


def test_concept_frontmatter_no_summary():
    c = Concept(concept_id="x", title="Users", type="table")
    fm = c.frontmatter()
    assert "summary" not in fm


def test_concept_render_parse_roundtrip():
    c = Concept(
        concept_id="tables/users", title="Users", type="table",
        summary="User table", body="## Columns\n\n| col | type |",
        metadata={"updated": "2024-01-01"},
    )
    text = c.render()
    parsed = Concept.parse("tables/users", text)
    assert parsed.title == c.title
    assert parsed.type == c.type
    assert parsed.summary == c.summary


def test_concept_parse_missing_title():
    with pytest.raises(ConceptError, match="missing required"):
        Concept.parse("x", "---\ntype: table\n---\nbody")


def test_concept_parse_missing_type():
    with pytest.raises(ConceptError, match="missing required"):
        Concept.parse("x", "---\ntitle: Users\n---\nbody")


# ===========================================================================
# wiki/bundle.py
# ===========================================================================


def test_bundle_exists_false(tmp_path):
    b = KnowledgeBundle(tmp_path / "empty", name="test")
    assert b.exists() is False


def test_bundle_write_and_read(tmp_path):
    b = KnowledgeBundle(tmp_path / "b", name="test")
    c = Concept(concept_id="tables/users", title="Users", type="table", body="body")
    b.write_concept(c)
    read_back = b.read_concept("tables/users")
    assert read_back is not None
    assert read_back.title == "Users"


def test_bundle_read_nonexistent(tmp_path):
    b = KnowledgeBundle(tmp_path / "b", name="test")
    assert b.read_concept("does/not/exist") is None


def test_bundle_list_concepts(tmp_path):
    b = KnowledgeBundle(tmp_path / "b", name="test")
    b.write_concept(Concept(concept_id="a", title="A", type="t"))
    b.write_concept(Concept(concept_id="b", title="B", type="t"))
    concepts = b.list_concepts()
    assert len(concepts) == 2


def test_bundle_rebuild_index(tmp_path):
    b = KnowledgeBundle(tmp_path / "b", name="test")
    b.write_concept(Concept(concept_id="tables/users", title="Users", type="table", summary="User table"))
    b.write_concept(Concept(concept_id="overview", title="Overview", type="datasource"))
    path = b.rebuild_index()
    assert path.exists()
    assert b.exists()
    text = b.index_text()
    assert "Users" in text


def test_bundle_rebuild_index_empty(tmp_path):
    b = KnowledgeBundle(tmp_path / "b", name="test")
    path = b.rebuild_index()
    assert path.exists()


def test_bundle_name_default(tmp_path):
    b = KnowledgeBundle(tmp_path / "mydir")
    assert b.name == "mydir"


def test_bundle_index_text_no_index(tmp_path):
    b = KnowledgeBundle(tmp_path / "empty")
    assert b.index_text() == ""


# ===========================================================================
# wiki/frontmatter.py
# ===========================================================================


def test_frontmatter_parse_and_render():
    from terno_agent.wiki.frontmatter import parse, render

    text = "---\ntitle: Test\ntype: table\n---\n\nBody text."
    fm, body = parse(text)
    assert fm["title"] == "Test"
    assert "Body text." in body

    rendered = render(fm, body)
    assert "---" in rendered
    assert "title: Test" in rendered


def test_frontmatter_parse_no_frontmatter():
    from terno_agent.wiki.frontmatter import parse

    fm, body = parse("Just body text.")
    assert fm == {}
    assert body == "Just body text."


def test_frontmatter_parse_empty():
    from terno_agent.wiki.frontmatter import parse

    fm, body = parse("")
    assert fm == {}
    assert body == ""


def test_frontmatter_render_empty_body():
    from terno_agent.wiki.frontmatter import render

    text = render({"title": "X"}, "")
    assert "title: X" in text
