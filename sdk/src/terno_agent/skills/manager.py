"""Filesystem-backed Agent Skills discovery.

The implementation follows the Agent Skills progressive-disclosure model:
discover only `name` and `description` up front, then let the model load a
skill's full instructions through a tool when the current task needs them.
"""

from __future__ import annotations

import html
import os
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

_SKILL_FILE = "SKILL.md"
_DOMAIN_SKILLS_DIR = "skills"
_IGNORED_DIRS = {".git", "node_modules", "__pycache__"}
_BLOCK_SCALAR_RE = re.compile(r"^([>|])[+-]?$")
_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_DEFAULT_PROJECT_DIRS = (".terno/skills", ".agents/skills", ".claude/skills")
_DEFAULT_USER_DIRS = (".terno/skills", ".agents/skills", ".claude/skills")
_BUILTIN_SKILLS_DIR = Path(__file__).parent / "builtin"
_BUILTIN_SOURCE = "terno"
_USER_SOURCE = "user"
_WORKSPACE_SOURCE = "workspace"
_PERSONAL_SOURCES = frozenset({_USER_SOURCE, _WORKSPACE_SOURCE})


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    path: Path
    body: str
    metadata: dict[str, Any] = field(default_factory=dict)
    domain: str = ""
    source: str = ""

    @property
    def directory(self) -> Path:
        return self.path.parent

    @property
    def id(self) -> str:
        if not self.source:
            return self.name
        return "/".join(part for part in (self.source, self.domain, self.directory.name) if part)

    @property
    def in_library(self) -> bool:
        return bool(self.source) and self.source not in _PERSONAL_SOURCES


@dataclass(frozen=True, slots=True)
class SkillDiagnostic:
    path: Path
    message: str


@dataclass(slots=True)
class SkillCatalog:
    skills: dict[str, Skill] = field(default_factory=dict)
    diagnostics: list[SkillDiagnostic] = field(default_factory=list)

    def prompt_section(self) -> str:
        """Return the compact system-prompt catalog for discovered skills."""
        if not self.skills:
            return ""
        lines = [
            "# Agent Skills",
            "",
            "The following skills provide specialized instructions for specific tasks.",
            "When a task matches a skill's description, call `activate_skill` with the",
            "skill name before proceeding. After activation, follow the skill instructions",
            "and load any referenced files only when needed.",
            "",
            self.listing(),
        ]
        return "\n".join(lines)

    def listing(self) -> str:
        lines = ["<available_skills>"]
        for name, skill in sorted(self.skills.items()):
            lines.extend(
                [
                    "  <skill>",
                    f"    <name>{html.escape(name)}</name>",
                    f"    <description>{html.escape(skill.description)}</description>",
                    "  </skill>",
                ]
            )
        lines.append("</available_skills>")
        return "\n".join(lines)

    def matches(self, name: str) -> list[str]:
        if name in self.skills:
            return [name]
        return sorted(
            key
            for key, skill in self.skills.items()
            if name in (skill.name, f"{skill.domain}/{skill.name}")
        )


def discover_skills(
    workdir: Path,
    *,
    include_builtin: bool = True,
    include_user: bool = True,
    include_project: bool = True,
    extra_roots: list[Path] | None = None,
    allowlist: list[str] | set[str] | None = None,
    unique_ids: bool = False,
) -> SkillCatalog:
    """Discover skills from built-in, user, project, and configured roots.

    A root holds skills directly (``<skill>/SKILL.md``) or grouped by domain
    (``<domain>/skills/<skill>/SKILL.md``). When two domains of one root use the
    same skill name, both are named ``<domain>/<skill>``.

    Later roots override earlier roots, so project skills naturally shadow
    built-in and user skills with the same name.

    With ``unique_ids`` the catalog is keyed by :attr:`Skill.id` instead, so
    skills from different sources never shadow each other.

    If ``allowlist`` is provided (a non-empty collection of skill names, with or
    without the domain, or ids), only skills whose name appears in it are kept; every
    other discovered skill is dropped so it never reaches the model. An
    empty/``None`` allowlist keeps all discovered skills.
    """
    diagnostics: list[SkillDiagnostic] = []
    skills: dict[str, Skill] = {}
    allowed = {name for name in (allowlist or ()) if name}

    for root, source in _ordered_skill_roots(
        workdir,
        include_builtin=include_builtin,
        include_user=include_user,
        include_project=include_project,
        extra_roots=extra_roots,
    ):
        if not root.is_dir():
            continue
        found: list[Skill] = []
        for skill_file, domain in _iter_skill_files(root):
            parsed = parse_skill_file(skill_file)
            if isinstance(parsed, SkillDiagnostic):
                diagnostics.append(parsed)
                continue
            skill = replace(parsed, domain=domain, source=source)
            if allowed and allowed.isdisjoint({skill.name, f"{domain}/{skill.name}", skill.id}):
                continue
            found.append(skill)
        for skill in found if unique_ids else _qualify_shared_names(found):
            key = skill.id if unique_ids else skill.name
            if key in skills:
                diagnostics.append(
                    SkillDiagnostic(skill.path, f"skill {key!r} shadows {skills[key].path}")
                )
            skills[key] = skill

    return SkillCatalog(skills=skills, diagnostics=diagnostics)


def _ordered_skill_roots(
    workdir: Path,
    *,
    include_builtin: bool,
    include_user: bool,
    include_project: bool,
    extra_roots: list[Path] | None,
) -> list[tuple[Path, str]]:
    roots: list[tuple[Path, str]] = []
    if include_builtin:
        roots.append((_BUILTIN_SKILLS_DIR, _BUILTIN_SOURCE))
    if include_user:
        home = Path.home()
        roots.extend((home / rel, _USER_SOURCE) for rel in _DEFAULT_USER_DIRS)

    if include_project:
        for base in reversed(_project_ancestors(workdir.resolve())):
            roots.extend((base / rel, _WORKSPACE_SOURCE) for rel in _DEFAULT_PROJECT_DIRS)

    taken = {_BUILTIN_SOURCE, *_PERSONAL_SOURCES}
    for root in extra_roots or []:
        source = _source_name(root, taken)
        taken.add(source)
        roots.append((root, source))
    return _dedupe_roots(roots)


def _source_name(root: Path, taken: set[str]) -> str:
    resolved = root.expanduser().resolve()
    folder = resolved.parent if resolved.name == _DOMAIN_SKILLS_DIR else resolved
    base = re.sub(r"[^a-z0-9]+", "-", folder.name.lower()).strip("-") or "extra"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


def _project_ancestors(workdir: Path) -> list[Path]:
    ancestors = [workdir]
    current = workdir
    while current.parent != current:
        if (current / ".git").exists():
            break
        current = current.parent
        ancestors.append(current)
    return ancestors


def _dedupe_roots(roots: list[tuple[Path, str]]) -> list[tuple[Path, str]]:
    deduped: dict[Path, str] = {}
    for path, source in roots:
        deduped.setdefault(path.expanduser().resolve(), source)
    return list(deduped.items())


def _iter_skill_files(root: Path) -> list[tuple[Path, str]]:
    skill_files: list[tuple[Path, str]] = []
    for child in _skill_dirs(root):
        if (child / _SKILL_FILE).is_file():
            skill_files.append((child / _SKILL_FILE, ""))
            continue
        skill_files.extend(
            (skill_dir / _SKILL_FILE, child.name)
            for skill_dir in _skill_dirs(child / _DOMAIN_SKILLS_DIR)
            if (skill_dir / _SKILL_FILE).is_file()
        )
    return skill_files


def _skill_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name not in _IGNORED_DIRS),
        key=lambda p: p.name,
    )


def _qualify_shared_names(skills: list[Skill]) -> list[Skill]:
    domains: dict[str, set[str]] = defaultdict(set)
    for skill in skills:
        domains[skill.name].add(skill.domain)
    return [
        replace(skill, name=f"{skill.domain}/{skill.name}")
        if skill.domain and len(domains[skill.name]) > 1
        else skill
        for skill in skills
    ]


def parse_skill_file(path: Path) -> Skill | SkillDiagnostic:
    """Parse one SKILL.md (frontmatter ``name``/``description`` plus body)."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return SkillDiagnostic(path, f"could not read skill: {exc}")

    parsed = _split_frontmatter(raw)
    if parsed is None:
        return SkillDiagnostic(path, "missing YAML frontmatter")
    frontmatter, body = parsed

    metadata = _parse_simple_yaml(frontmatter)
    name = str(metadata.get("name") or "").strip()
    description = str(metadata.get("description") or "").strip()
    if not name:
        return SkillDiagnostic(path, "missing required `name` field")
    if not description:
        return SkillDiagnostic(path, "missing required `description` field")
    if len(description) > 1024:
        return SkillDiagnostic(path, "`description` exceeds 1024 characters")

    diagnostics: list[str] = []
    if len(name) > 64 or not _NAME_RE.fullmatch(name) or "--" in name:
        diagnostics.append("`name` does not match Agent Skills naming constraints")
    if name != path.parent.name:
        diagnostics.append("`name` does not match parent directory name")
    if diagnostics:
        metadata["_warnings"] = diagnostics

    return Skill(
        name=name,
        description=description,
        path=path.resolve(),
        body=body.strip(),
        metadata=metadata,
    )


def _split_frontmatter(raw: str) -> tuple[str, str] | None:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            frontmatter = "\n".join(lines[1:index])
            body = "\n".join(lines[index + 1 :])
            return frontmatter, body
    return None


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse the small YAML subset used by SKILL.md frontmatter.

    This deliberately avoids a new dependency. It supports top-level scalar
    fields, block scalars (``>`` and ``|``) and one-level mappings, which covers
    the required fields and common `metadata` usage.
    """
    data: dict[str, Any] = {}
    current_map: str | None = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        raw_line = lines[index]
        index += 1
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if indent and current_map and ":" in line:
            key, value = line.split(":", 1)
            nested = data.setdefault(current_map, {})
            if isinstance(nested, dict):
                nested[key.strip()] = _unquote(value.strip())
            continue
        current_map = None
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        block = _BLOCK_SCALAR_RE.match(value)
        if block:
            start = index
            while index < len(lines) and (not lines[index].strip() or lines[index][0] in " \t"):
                index += 1
            data[key] = _read_block_scalar(lines[start:index], folded=block[1] == ">")
        elif value == "":
            data[key] = {}
            current_map = key
        else:
            data[key] = _unquote(value)
    return data


def _read_block_scalar(lines: list[str], *, folded: bool) -> str:
    text = textwrap.dedent("\n".join(lines)).strip()
    return " ".join(text.split()) if folded else text


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return os.path.expandvars(value)
