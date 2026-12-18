"""Tests for the sql_query tool."""

from __future__ import annotations

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.tools.sql_query import SqlQueryTool, _format_table


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_schema():
    tool = SqlQueryTool("sqlite:///:memory:")
    s = tool.schema
    assert s.name == "sql_query"
    assert "query" in s.parameters["properties"]
    assert "read-only" in s.description.lower() or "Read-only" in s.description


def test_schema_allow_writes():
    tool = SqlQueryTool("sqlite:///:memory:", allow_writes=True)
    s = tool.schema
    assert "allowed" in s.description.lower()


# ---------------------------------------------------------------------------
# Read queries against a real SQLite database
# ---------------------------------------------------------------------------


@pytest.fixture
def tool_with_data(tmp_path):
    """Create a SQLite database with test data."""
    db_path = tmp_path / "test.db"
    url = f"sqlite:///{db_path}"
    tool = SqlQueryTool(url)
    # Create table and insert data using the engine directly
    from sqlalchemy import text
    engine = tool._get_engine()
    with engine.connect() as conn:
        conn.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)"))
        conn.execute(text("INSERT INTO users VALUES (1, 'Alice', 30)"))
        conn.execute(text("INSERT INTO users VALUES (2, 'Bob', 25)"))
        conn.execute(text("INSERT INTO users VALUES (3, 'Charlie', 35)"))
        conn.commit()
    yield tool
    tool.close()


def test_select_all(tool_with_data):
    result = tool_with_data.run(query="SELECT * FROM users")
    assert "Alice" in result
    assert "Bob" in result
    assert "Charlie" in result
    assert "3 rows" in result


def test_select_with_where(tool_with_data):
    result = tool_with_data.run(query="SELECT name FROM users WHERE age > 28")
    assert "Alice" in result
    assert "Charlie" in result
    assert "Bob" not in result


def test_select_count(tool_with_data):
    result = tool_with_data.run(query="SELECT COUNT(*) FROM users")
    assert "3" in result


def test_empty_result(tool_with_data):
    result = tool_with_data.run(query="SELECT * FROM users WHERE age > 100")
    assert "0 rows" in result


def test_max_rows_truncation(tool_with_data):
    result = tool_with_data.run(query="SELECT * FROM users", max_rows=2)
    assert "truncated at 2" in result


# ---------------------------------------------------------------------------
# Write blocking
# ---------------------------------------------------------------------------


def test_insert_blocked(tool_with_data):
    with pytest.raises(ToolError, match="not allowed"):
        tool_with_data.run(query="INSERT INTO users VALUES (4, 'Dave', 40)")


def test_update_blocked(tool_with_data):
    with pytest.raises(ToolError, match="not allowed"):
        tool_with_data.run(query="UPDATE users SET age = 99 WHERE name = 'Alice'")


def test_delete_blocked(tool_with_data):
    with pytest.raises(ToolError, match="not allowed"):
        tool_with_data.run(query="DELETE FROM users WHERE id = 1")


def test_drop_blocked(tool_with_data):
    with pytest.raises(ToolError, match="not allowed"):
        tool_with_data.run(query="DROP TABLE users")


def test_create_blocked(tool_with_data):
    with pytest.raises(ToolError, match="not allowed"):
        tool_with_data.run(query="CREATE TABLE evil (id INTEGER)")


def test_writes_allowed_when_enabled(tmp_path):
    url = f"sqlite:///{tmp_path / 'write.db'}"
    tool = SqlQueryTool(url, allow_writes=True)
    try:
        tool.run(query="CREATE TABLE t (id INTEGER)")
        result = tool.run(query="INSERT INTO t VALUES (1)")
        assert "executed successfully" in result
    finally:
        tool.close()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_empty_query():
    tool = SqlQueryTool("sqlite:///:memory:")
    with pytest.raises(ToolError, match="requires"):
        tool.run(query="")


def test_negative_max_rows():
    tool = SqlQueryTool("sqlite:///:memory:")
    with pytest.raises(ToolError, match="positive"):
        tool.run(query="SELECT 1", max_rows=-1)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_bad_sql(tool_with_data):
    result = tool_with_data.run(query="SELECT * FROM nonexistent_table")
    assert "Error" in result or "error" in result


def test_syntax_error(tool_with_data):
    result = tool_with_data.run(query="SELEC * FORM users")
    assert "Error" in result or "error" in result


# ---------------------------------------------------------------------------
# Close
# ---------------------------------------------------------------------------


def test_close_idempotent(tmp_path):
    tool = SqlQueryTool(f"sqlite:///{tmp_path / 'close.db'}")
    tool._get_engine()
    tool.close()
    tool.close()  # should not raise


def test_close_before_engine():
    tool = SqlQueryTool("sqlite:///:memory:")
    tool.close()  # no engine to dispose


# ---------------------------------------------------------------------------
# _format_table helper
# ---------------------------------------------------------------------------


def test_format_table_basic():
    result = _format_table(
        columns=["name", "age"],
        rows=[("Alice", 30), ("Bob", 25)],
        elapsed=0.01,
        truncated=False,
        max_rows=100,
        max_chars=10000,
    )
    assert "name" in result
    assert "age" in result
    assert "Alice" in result
    assert "2 rows" in result


def test_format_table_empty():
    result = _format_table(
        columns=["id"], rows=[], elapsed=0.005,
        truncated=False, max_rows=100, max_chars=10000,
    )
    assert "0 rows" in result


def test_format_table_null_values():
    result = _format_table(
        columns=["val"], rows=[(None,)], elapsed=0.001,
        truncated=False, max_rows=100, max_chars=10000,
    )
    assert "NULL" in result


def test_format_table_long_value():
    long_val = "x" * 100
    result = _format_table(
        columns=["data"], rows=[(long_val,)], elapsed=0.001,
        truncated=False, max_rows=100, max_chars=10000,
    )
    assert "…" in result  # truncated at 50 chars


def test_format_table_truncated():
    result = _format_table(
        columns=["id"], rows=[(1,), (2,)], elapsed=0.001,
        truncated=True, max_rows=2, max_chars=10000,
    )
    assert "truncated at 2" in result
