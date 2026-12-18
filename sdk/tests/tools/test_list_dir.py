"""Tests for the list_directory tool."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.tools.list_dir import ListDirectoryTool, _human_size


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_schema():
    tool = ListDirectoryTool()
    s = tool.schema
    assert s.name == "list_directory"
    assert "path" in s.parameters["properties"]
    assert "recursive" in s.parameters["properties"]


# ---------------------------------------------------------------------------
# Basic listing
# ---------------------------------------------------------------------------


def test_list_empty_directory(tmp_path):
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run()
    assert "empty directory" in result


def test_list_files_and_dirs(tmp_path):
    (tmp_path / "file.txt").write_text("hello")
    (tmp_path / "subdir").mkdir()
    (tmp_path / "another.py").write_text("x = 1")
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run()
    assert "subdir/" in result
    assert "file.txt" in result
    assert "another.py" in result
    assert "3 entries" in result


def test_dirs_listed_before_files(tmp_path):
    (tmp_path / "z_file.txt").write_text("")
    (tmp_path / "a_dir").mkdir()
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run()
    lines = result.strip().split("\n")
    dir_line = next(i for i, l in enumerate(lines) if "a_dir/" in l)
    file_line = next(i for i, l in enumerate(lines) if "z_file.txt" in l)
    assert dir_line < file_line


def test_shows_file_size(tmp_path):
    (tmp_path / "data.bin").write_bytes(b"x" * 2048)
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run()
    assert "KB" in result or "2048" in result


# ---------------------------------------------------------------------------
# Path handling
# ---------------------------------------------------------------------------


def test_explicit_path(tmp_path):
    sub = tmp_path / "inner"
    sub.mkdir()
    (sub / "nested.txt").write_text("hi")
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run(path=str(sub))
    assert "nested.txt" in result


def test_relative_path(tmp_path):
    sub = tmp_path / "rel"
    sub.mkdir()
    (sub / "item.txt").write_text("x")
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run(path="rel")
    assert "item.txt" in result


def test_defaults_to_workdir(tmp_path):
    (tmp_path / "default.txt").write_text("x")
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run()
    assert "default.txt" in result


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_nonexistent_path(tmp_path):
    tool = ListDirectoryTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="does not exist"):
        tool.run(path=str(tmp_path / "nope"))


def test_file_not_directory(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("x")
    tool = ListDirectoryTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="Not a directory"):
        tool.run(path=str(f))


def test_negative_max_entries(tmp_path):
    tool = ListDirectoryTool(workdir=tmp_path)
    with pytest.raises(ToolError, match="positive"):
        tool.run(max_entries=-1)


# ---------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------


def test_max_entries_truncation(tmp_path):
    for i in range(20):
        (tmp_path / f"file_{i:02d}.txt").write_text(str(i))
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run(max_entries=5)
    assert "showing first 5" in result


# ---------------------------------------------------------------------------
# Recursive listing
# ---------------------------------------------------------------------------


def test_recursive_listing(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b").mkdir()
    (tmp_path / "a" / "b" / "deep.txt").write_text("x")
    (tmp_path / "top.txt").write_text("x")
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run(recursive=True)
    assert "a/" in result
    assert "b/" in result
    assert "deep.txt" in result
    assert "top.txt" in result


def test_recursive_truncation(tmp_path):
    for i in range(20):
        (tmp_path / f"f{i}.txt").write_text(str(i))
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run(recursive=True, max_entries=5)
    assert "truncated" in result


# ---------------------------------------------------------------------------
# Symlinks
# ---------------------------------------------------------------------------


def test_symlink_shown(tmp_path):
    target = tmp_path / "real.txt"
    target.write_text("x")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    tool = ListDirectoryTool(workdir=tmp_path)
    result = tool.run()
    assert "symlink" in result
    assert "link.txt" in result


# ---------------------------------------------------------------------------
# _human_size helper
# ---------------------------------------------------------------------------


def test_human_size_bytes():
    assert _human_size(0) == "0B"
    assert _human_size(512) == "512B"


def test_human_size_kb():
    assert "KB" in _human_size(2048)


def test_human_size_mb():
    assert "MB" in _human_size(5 * 1024 * 1024)


def test_human_size_gb():
    assert "GB" in _human_size(2 * 1024 * 1024 * 1024)
