"""Tests for GlobTool, GrepTool and search helpers."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.tools.search import (
    GlobTool,
    GrepTool,
    _is_sandbox_absolute,
    _resolve_root,
    _use_sandbox,
)


# ── helpers ────────────────────────────────────────────────────────────────── #


class TestIsSandboxAbsolute:
    def test_absolute_posix(self):
        assert _is_sandbox_absolute(Path("/usr/bin")) is True

    def test_relative(self):
        assert _is_sandbox_absolute(Path("some/relative")) is False

    def test_dot(self):
        assert _is_sandbox_absolute(Path(".")) is False

    def test_home_expanded(self):
        assert _is_sandbox_absolute(Path.home()) is True


class TestResolveRoot:
    def test_empty_returns_workdir(self, tmp_path: Path):
        assert _resolve_root("", tmp_path) == tmp_path
        assert _resolve_root(None, tmp_path) == tmp_path

    def test_relative_resolved_against_workdir(self, tmp_path: Path):
        result = _resolve_root("sub/dir", tmp_path)
        assert result == (tmp_path / "sub" / "dir").resolve()

    def test_absolute_used_as_is(self, tmp_path: Path):
        result = _resolve_root("/some/abs/path", tmp_path)
        assert result == Path("/some/abs/path")


class TestUseSandbox:
    def test_no_sandbox_returns_false(self, tmp_path: Path):
        assert _use_sandbox(Path("/outside"), tmp_path, None) is False

    def test_relative_path_returns_false(self, tmp_path: Path):
        sandbox = object()
        assert _use_sandbox(Path("relative"), tmp_path, sandbox) is False

    def test_absolute_inside_workdir_returns_false(self, tmp_path: Path):
        sandbox = object()
        inside = tmp_path / "child"
        assert _use_sandbox(inside, tmp_path, sandbox) is False

    def test_absolute_outside_workdir_returns_true(self, tmp_path: Path):
        sandbox = object()
        outside = Path("/completely/elsewhere")
        assert _use_sandbox(outside, tmp_path, sandbox) is True

    def test_no_workdir_absolute_returns_true(self):
        sandbox = object()
        assert _use_sandbox(Path("/abs"), None, sandbox) is True


# ── GlobTool ───────────────────────────────────────────────────────────────── #


@pytest.fixture()
def populated(tmp_path: Path):
    """Create a small file tree for glob/grep tests."""
    (tmp_path / "a.py").write_text("hello = 1\n")
    (tmp_path / "b.py").write_text("world = 2\n")
    (tmp_path / "c.txt").write_text("plain text\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.py").write_text("nested = True\n")
    return tmp_path


class TestGlobTool:
    def test_find_py_files(self, populated: Path):
        tool = GlobTool(workdir=populated)
        result = tool.run(pattern="**/*.py")
        assert "a.py" in result
        assert "b.py" in result
        assert "d.py" in result
        assert "c.txt" not in result

    def test_no_matches(self, populated: Path):
        tool = GlobTool(workdir=populated)
        result = tool.run(pattern="**/*.rs")
        assert "(no files matched" in result

    def test_limit_truncation(self, populated: Path):
        tool = GlobTool(workdir=populated)
        result = tool.run(pattern="**/*.py", limit=1)
        assert "more matches truncated" in result

    def test_path_not_found(self, tmp_path: Path):
        tool = GlobTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="Path not found"):
            tool.run(pattern="*.py", path=str(tmp_path / "nonexistent"))

    def test_path_is_file_not_dir(self, populated: Path):
        tool = GlobTool(workdir=populated)
        with pytest.raises(ToolError, match="not a directory"):
            tool.run(pattern="*.py", path=str(populated / "a.py"))

    def test_empty_pattern(self, tmp_path: Path):
        tool = GlobTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="requires a 'pattern'"):
            tool.run(pattern="")

    def test_negative_limit(self, tmp_path: Path):
        tool = GlobTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="limit must be positive"):
            tool.run(pattern="*.py", limit=-1)

    def test_relative_path(self, populated: Path):
        tool = GlobTool(workdir=populated)
        result = tool.run(pattern="*.py", path="sub")
        assert "d.py" in result
        assert "a.py" not in result

    def test_sorted_by_mtime(self, tmp_path: Path):
        # Create files with distinct mtimes
        older = tmp_path / "older.py"
        older.write_text("old\n")
        time.sleep(0.05)
        newer = tmp_path / "newer.py"
        newer.write_text("new\n")
        tool = GlobTool(workdir=tmp_path)
        result = tool.run(pattern="*.py")
        lines = result.strip().splitlines()
        assert lines[0].endswith("newer.py")
        assert lines[1].endswith("older.py")

    def test_schema_has_name_and_description(self, tmp_path: Path):
        tool = GlobTool(workdir=tmp_path)
        assert tool.schema.name == "glob"
        assert "glob" in tool.schema.description.lower()

    def test_exact_limit_no_truncation(self, populated: Path):
        tool = GlobTool(workdir=populated)
        result = tool.run(pattern="*.py", path=str(populated))
        # 2 .py files in root (a.py, b.py), limit defaults to 200 — no truncation
        assert "truncated" not in result


# ── GrepTool ───────────────────────────────────────────────────────────────── #


class TestGrepTool:
    def test_find_pattern(self, populated: Path):
        tool = GrepTool(workdir=populated)
        result = tool.run(pattern="hello", path=str(populated))
        assert "a.py" in result
        assert "hello" in result

    def test_no_matches(self, populated: Path):
        tool = GrepTool(workdir=populated)
        result = tool.run(pattern="ZZZZZ_NONEXISTENT", path=str(populated))
        assert "(no matches" in result

    def test_case_insensitive(self, populated: Path):
        (populated / "caps.py").write_text("HELLO_THERE = True\n")
        tool = GrepTool(workdir=populated)
        # Case-sensitive should miss it when searching "hello_there"
        result_sensitive = tool.run(
            pattern="hello_there", path=str(populated), case_insensitive=False
        )
        assert "caps.py" not in result_sensitive
        # Case-insensitive should find it
        result_insensitive = tool.run(
            pattern="hello_there", path=str(populated), case_insensitive=True
        )
        assert "caps.py" in result_insensitive

    def test_glob_filter(self, populated: Path):
        tool = GrepTool(workdir=populated)
        # "plain" is only in c.txt, not in .py files
        result_py = tool.run(pattern="plain", path=str(populated), glob="*.py")
        assert "(no matches" in result_py
        result_txt = tool.run(pattern="plain", path=str(populated), glob="*.txt")
        assert "c.txt" in result_txt

    def test_limit_truncation(self, tmp_path: Path):
        # Create a file with many matching lines
        lines = [f"match_{i}\n" for i in range(10)]
        (tmp_path / "many.txt").write_text("".join(lines))
        tool = GrepTool(workdir=tmp_path)
        result = tool.run(pattern="match_", path=str(tmp_path), limit=3)
        assert "more matches truncated" in result

    def test_empty_pattern(self, tmp_path: Path):
        tool = GrepTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="requires a 'pattern'"):
            tool.run(pattern="")

    def test_negative_limit(self, tmp_path: Path):
        tool = GrepTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="limit must be positive"):
            tool.run(pattern="x", limit=-1)

    def test_path_not_found(self, tmp_path: Path):
        tool = GrepTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="Path not found"):
            tool.run(pattern="x", path=str(tmp_path / "nope"))

    def test_search_single_file(self, populated: Path):
        tool = GrepTool(workdir=populated)
        result = tool.run(pattern="world", path=str(populated / "b.py"))
        assert "b.py" in result
        assert "world" in result

    def test_schema_has_name(self, tmp_path: Path):
        tool = GrepTool(workdir=tmp_path)
        assert tool.schema.name == "grep"

    def test_default_path_uses_workdir(self, populated: Path):
        tool = GrepTool(workdir=populated)
        # Omit path — should search in workdir (passed as cwd to sandbox)
        result = tool.run(pattern="hello")
        assert "a.py" in result

    def test_parallel_safe(self, tmp_path: Path):
        assert GlobTool.parallel_safe is True
        assert GrepTool.parallel_safe is True
