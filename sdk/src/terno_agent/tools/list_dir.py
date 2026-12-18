"""List directory contents tool."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from terno_agent.core.exceptions import ToolError
from terno_agent.core.tool import ToolSchema


_MAX_ENTRIES = 1000


class ListDirectoryTool:
    """List files and directories at a given path."""

    parallel_safe = True

    def __init__(self, *, workdir: Path | None = None) -> None:
        self.workdir = workdir or Path.cwd()

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="list_directory",
            description=(
                "List the contents of a directory. Returns file and "
                "directory names with type indicators (file/dir/symlink) "
                "and sizes. Defaults to the working directory."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory path to list. Relative paths are "
                            "resolved from the working directory. Defaults "
                            "to the working directory if omitted."
                        ),
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": (
                            "If true, list contents recursively (like tree). "
                            "Default false."
                        ),
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": f"Maximum entries to return (default {_MAX_ENTRIES}).",
                    },
                },
                "required": [],
            },
        )

    def run(self, **kwargs: Any) -> str:
        raw_path = kwargs.get("path", "")
        recursive = kwargs.get("recursive", False)
        max_entries = int(kwargs.get("max_entries") or _MAX_ENTRIES)
        if max_entries <= 0:
            raise ToolError("max_entries must be positive.")

        if raw_path:
            target = Path(raw_path)
            if not target.is_absolute():
                target = self.workdir / target
        else:
            target = self.workdir

        target = target.resolve()

        if not target.exists():
            raise ToolError(f"Path does not exist: {target}")
        if not target.is_dir():
            raise ToolError(f"Not a directory: {target}")

        try:
            if recursive:
                return _list_recursive(target, max_entries)
            return _list_flat(target, max_entries)
        except PermissionError:
            raise ToolError(f"Permission denied: {target}")


def _list_flat(directory: Path, max_entries: int) -> str:
    entries: list[str] = []
    try:
        items = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError:
        raise ToolError(f"Permission denied: {directory}")

    for item in items[:max_entries]:
        entries.append(_format_entry(item))

    total = len(list(directory.iterdir()))
    header = f"{directory}/  ({total} entries)"
    if total > max_entries:
        header += f" — showing first {max_entries}"

    if not entries:
        return f"{header}\n(empty directory)"
    return header + "\n" + "\n".join(entries)


def _list_recursive(root: Path, max_entries: int) -> str:
    lines: list[str] = [f"{root}/"]
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort(key=str.lower)
        filenames.sort(key=str.lower)
        rel = Path(dirpath).relative_to(root)
        depth = len(rel.parts)
        indent = "  " * depth
        for d in dirnames:
            if count >= max_entries:
                break
            lines.append(f"{indent}{d}/")
            count += 1
        for f in filenames:
            if count >= max_entries:
                break
            full = Path(dirpath) / f
            size = _human_size(full.stat().st_size) if full.exists() else "?"
            lines.append(f"{indent}{f}  ({size})")
            count += 1
        if count >= max_entries:
            lines.append(f"... truncated at {max_entries} entries")
            break

    return "\n".join(lines)


def _format_entry(path: Path) -> str:
    try:
        st = path.lstat()
    except OSError:
        return f"  {path.name}  [unreadable]"

    if stat.S_ISLNK(st.st_mode):
        try:
            target = os.readlink(path)
            return f"  {path.name} -> {target}  (symlink)"
        except OSError:
            return f"  {path.name}  (broken symlink)"
    elif stat.S_ISDIR(st.st_mode):
        return f"  {path.name}/"
    else:
        size = _human_size(st.st_size)
        return f"  {path.name}  ({size})"


def _human_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.0f}{unit}" if unit == "B" else f"{nbytes:.1f}{unit}"
        nbytes /= 1024
    return f"{nbytes:.1f}TB"


__all__ = ["ListDirectoryTool"]
