"""Tests for file tools: ReadFileTool, WriteFileTool, EditFileTool."""

from __future__ import annotations

from pathlib import Path

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.tools.files import (
    EditFileTool,
    ReadFileTool,
    WriteFileTool,
    _is_sandbox_absolute,
    _native_result,
    _resolve,
    _use_sandbox,
)


# ---- helper: _resolve --------------------------------------------------- #


def test_resolve_empty_path_raises():
    with pytest.raises(ToolError, match="path is required"):
        _resolve("")


def test_resolve_relative_with_workdir(tmp_path: Path):
    result = _resolve("sub/file.txt", tmp_path)
    assert result == tmp_path / "sub" / "file.txt"


def test_resolve_absolute_ignores_workdir(tmp_path: Path):
    result = _resolve("/absolute/path.txt", tmp_path)
    assert str(result) == "/absolute/path.txt"


def test_resolve_relative_no_workdir():
    result = _resolve("file.txt")
    assert result == Path("file.txt")


# ---- helper: _is_sandbox_absolute --------------------------------------- #


def test_is_sandbox_absolute_posix():
    assert _is_sandbox_absolute(Path("/home/runner"))


def test_is_sandbox_absolute_relative():
    assert not _is_sandbox_absolute(Path("relative/path"))


# ---- helper: _use_sandbox ----------------------------------------------- #


class _FakeSandbox:
    pass


def test_use_sandbox_no_sandbox():
    assert not _use_sandbox(Path("/outside"), Path("/workdir"), None)


def test_use_sandbox_relative_path():
    assert not _use_sandbox(Path("relative"), Path("/workdir"), _FakeSandbox())


def test_use_sandbox_path_under_workdir(tmp_path: Path):
    assert not _use_sandbox(tmp_path / "file.txt", tmp_path, _FakeSandbox())


def test_use_sandbox_path_outside_workdir():
    assert _use_sandbox(Path("/outside/file.txt"), Path("/workdir"), _FakeSandbox())


def test_use_sandbox_no_workdir():
    assert _use_sandbox(Path("/absolute/file.txt"), None, _FakeSandbox())


# ---- helper: _native_result --------------------------------------------- #


def test_native_result_ok():
    assert _native_result({"ok": True, "output": "done"}) == "done"


def test_native_result_ok_empty_output():
    assert _native_result({"ok": True}) == ""


def test_native_result_error():
    with pytest.raises(ToolError, match="something went wrong"):
        _native_result({"ok": False, "error": "something went wrong"})


def test_native_result_error_no_message():
    with pytest.raises(ToolError, match="sandbox file operation failed"):
        _native_result({"ok": False})


def test_native_result_non_dict():
    with pytest.raises(ToolError, match="unexpected result"):
        _native_result("not a dict")


# ---- ReadFileTool -------------------------------------------------------- #


class TestReadFileTool:
    def test_read_normal_file(self, tmp_path: Path):
        f = tmp_path / "hello.txt"
        f.write_text("line1\nline2\nline3\n", encoding="utf-8")
        tool = ReadFileTool(workdir=tmp_path)
        result = tool.run(path=str(f))
        assert "1\tline1" in result
        assert "2\tline2" in result
        assert "3\tline3" in result

    def test_read_with_offset_and_limit(self, tmp_path: Path):
        f = tmp_path / "data.txt"
        f.write_text("\n".join(f"line{i}" for i in range(1, 11)), encoding="utf-8")
        tool = ReadFileTool(workdir=tmp_path)
        result = tool.run(path=str(f), offset=3, limit=2)
        assert "3\tline3" in result
        assert "4\tline4" in result
        assert "line2" not in result
        assert "line5" not in result

    def test_read_offset_past_end(self, tmp_path: Path):
        f = tmp_path / "short.txt"
        f.write_text("one\ntwo\n", encoding="utf-8")
        tool = ReadFileTool(workdir=tmp_path)
        result = tool.run(path=str(f), offset=100)
        assert "offset 100 is past the end" in result

    def test_read_truncation_suffix(self, tmp_path: Path):
        f = tmp_path / "big.txt"
        f.write_text("\n".join(f"line{i}" for i in range(1, 21)), encoding="utf-8")
        tool = ReadFileTool(workdir=tmp_path)
        result = tool.run(path=str(f), limit=5)
        assert "... (" in result
        assert "more lines)" in result

    def test_read_file_not_found(self, tmp_path: Path):
        tool = ReadFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="File not found"):
            tool.run(path=str(tmp_path / "nope.txt"))

    def test_read_path_is_directory(self, tmp_path: Path):
        d = tmp_path / "adir"
        d.mkdir()
        tool = ReadFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="directory"):
            tool.run(path=str(d))

    def test_read_empty_path(self, tmp_path: Path):
        tool = ReadFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="path is required"):
            tool.run(path="")

    def test_read_limit_negative(self, tmp_path: Path):
        f = tmp_path / "f.txt"
        f.write_text("x", encoding="utf-8")
        tool = ReadFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="limit must be positive"):
            tool.run(path=str(f), limit=-5)

    def test_read_relative_path(self, tmp_path: Path):
        f = tmp_path / "rel.txt"
        f.write_text("hello\n", encoding="utf-8")
        tool = ReadFileTool(workdir=tmp_path)
        result = tool.run(path="rel.txt")
        assert "1\thello" in result

    def test_schema(self):
        tool = ReadFileTool()
        s = tool.schema
        assert s.name == "read_file"
        assert "path" in s.parameters["required"]


# ---- WriteFileTool ------------------------------------------------------- #


class TestWriteFileTool:
    def test_write_new_file(self, tmp_path: Path):
        tool = WriteFileTool(workdir=tmp_path)
        result = tool.run(path=str(tmp_path / "new.txt"), content="hello world")
        assert "Wrote" in result
        assert (tmp_path / "new.txt").read_text() == "hello world"

    def test_write_creates_parent_dirs(self, tmp_path: Path):
        tool = WriteFileTool(workdir=tmp_path)
        target = tmp_path / "a" / "b" / "c.txt"
        tool.run(path=str(target), content="nested")
        assert target.read_text() == "nested"

    def test_write_existing_no_overwrite(self, tmp_path: Path):
        f = tmp_path / "exists.txt"
        f.write_text("old", encoding="utf-8")
        tool = WriteFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="already exists"):
            tool.run(path=str(f), content="new")

    def test_write_existing_with_overwrite(self, tmp_path: Path):
        f = tmp_path / "exists.txt"
        f.write_text("old", encoding="utf-8")
        tool = WriteFileTool(workdir=tmp_path)
        result = tool.run(path=str(f), content="new", overwrite=True)
        assert "Wrote" in result
        assert f.read_text() == "new"

    def test_write_path_is_directory(self, tmp_path: Path):
        d = tmp_path / "adir"
        d.mkdir()
        tool = WriteFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="directory"):
            tool.run(path=str(d), content="x")

    def test_write_missing_content(self, tmp_path: Path):
        tool = WriteFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="content"):
            tool.run(path=str(tmp_path / "f.txt"))

    def test_write_empty_path(self, tmp_path: Path):
        tool = WriteFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="path is required"):
            tool.run(path="", content="x")

    def test_schema(self):
        tool = WriteFileTool()
        s = tool.schema
        assert s.name == "write_file"
        assert "path" in s.parameters["required"]
        assert "content" in s.parameters["required"]


# ---- EditFileTool -------------------------------------------------------- #


class TestEditFileTool:
    def test_edit_unique_match(self, tmp_path: Path):
        f = tmp_path / "code.py"
        f.write_text("def foo():\n    pass\n", encoding="utf-8")
        tool = EditFileTool(workdir=tmp_path)
        result = tool.run(path=str(f), old_string="pass", new_string="return 42")
        assert "Replaced 1" in result
        assert "return 42" in f.read_text()

    def test_edit_replace_all(self, tmp_path: Path):
        f = tmp_path / "data.txt"
        f.write_text("aaa bbb aaa ccc aaa", encoding="utf-8")
        tool = EditFileTool(workdir=tmp_path)
        result = tool.run(
            path=str(f), old_string="aaa", new_string="xxx", replace_all=True
        )
        assert "Replaced 3" in result
        assert f.read_text() == "xxx bbb xxx ccc xxx"

    def test_edit_not_found(self, tmp_path: Path):
        f = tmp_path / "code.py"
        f.write_text("hello world", encoding="utf-8")
        tool = EditFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="not found"):
            tool.run(path=str(f), old_string="missing", new_string="x")

    def test_edit_not_unique(self, tmp_path: Path):
        f = tmp_path / "code.py"
        f.write_text("aaa bbb aaa", encoding="utf-8")
        tool = EditFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="not unique"):
            tool.run(path=str(f), old_string="aaa", new_string="x")

    def test_edit_identical_strings(self, tmp_path: Path):
        f = tmp_path / "code.py"
        f.write_text("hello", encoding="utf-8")
        tool = EditFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="identical"):
            tool.run(path=str(f), old_string="hello", new_string="hello")

    def test_edit_file_not_found(self, tmp_path: Path):
        tool = EditFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="File not found"):
            tool.run(
                path=str(tmp_path / "nope.txt"),
                old_string="a",
                new_string="b",
            )

    def test_edit_missing_old_string(self, tmp_path: Path):
        f = tmp_path / "code.py"
        f.write_text("hello", encoding="utf-8")
        tool = EditFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="requires"):
            tool.run(path=str(f), new_string="b")

    def test_edit_missing_new_string(self, tmp_path: Path):
        f = tmp_path / "code.py"
        f.write_text("hello", encoding="utf-8")
        tool = EditFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="requires"):
            tool.run(path=str(f), old_string="hello")

    def test_edit_empty_path(self, tmp_path: Path):
        tool = EditFileTool(workdir=tmp_path)
        with pytest.raises(ToolError, match="path is required"):
            tool.run(path="", old_string="a", new_string="b")

    def test_schema(self):
        tool = EditFileTool()
        s = tool.schema
        assert s.name == "edit_file"
        assert "path" in s.parameters["required"]
