"""Tool for activating discovered Agent Skills."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from terno_agent.core.exceptions import ToolError
from terno_agent.core.tool import ToolSchema
from terno_agent.skills.manager import Skill, SkillCatalog

logger = logging.getLogger(__name__)


class ActivateSkillTool:
    def __init__(
        self,
        catalog: SkillCatalog,
        *,
        max_resources: int = 50,
        searchable: bool = False,
    ) -> None:
        self.catalog = catalog
        self.searchable = searchable
        self.max_resources = max_resources
        # Set by the agent after construction (as for ``tool_search``), so a
        # skill whose frontmatter has ``tools: server:<name>`` loads those
        # deferred tools when activated.
        self.agent: Any = None

    @property
    def schema(self) -> ToolSchema:
        if self.searchable:
            return ToolSchema(
                name="activate_skill",
                description=(
                    "Load the full instructions of an Agent Skill. Pass the id "
                    "exactly as it was shown to you."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Id of the skill."}
                    },
                    "required": ["name"],
                },
            )
        names = sorted(self.catalog.skills)
        return ToolSchema(
            name="activate_skill",
            description=(
                "Load full instructions for an available Agent Skill. Use this when "
                "the user's task matches a skill description from the system prompt."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the skill to activate.",
                        "enum": names,
                    }
                },
                "required": ["name"],
            },
        )

    def run(self, **kwargs: Any) -> str:
        name = str(kwargs.get("name") or "").strip()
        matches = self.catalog.matches(name)
        if len(matches) > 1:
            options = "\n".join(
                f"- {key}: {self.catalog.skills[key].description}" for key in matches
            )
            raise ToolError(f"Several skills are called {name}. Pass one of these ids:\n{options}")
        if not matches:
            if self.searchable:
                raise ToolError(f"Unknown skill: {name}. Use search_skills to find one.")
            available = ", ".join(sorted(self.catalog.skills)) or "(none)"
            raise ToolError(f"Unknown skill: {name}. Available skills: {available}")
        skill = self.catalog.skills[matches[0]]

        logger.info("activate_skill tool called: name=%r", matches[0])

        content = _format_skill_content(
            matches[0], skill, max_resources=self.max_resources
        )
        loaded = self._load_skill_tools(skill)
        if loaded:
            content += f"\nTools now available: {', '.join(loaded)}"
        return content

    def _load_skill_tools(self, skill: Skill) -> list[str]:
        spec = str(skill.metadata.get("tools") or "").strip()
        if self.agent is None or not spec.startswith("server:"):
            return []
        server = spec[len("server:"):].strip()
        names = [
            name for name, tool in self.agent.deferred_tools.items()
            if getattr(tool, "server", None) == server
        ]
        return [tool.schema.name for tool in self.agent.load_tools(names)]


def _format_skill_content(name: str, skill: Skill, *, max_resources: int) -> str:
    resources = _list_resources(skill.directory, max_resources=max_resources)
    lines = [
        f'<skill_content name="{name}">',
        skill.body,
        "",
        f"Skill directory: {skill.directory}",
        "Relative paths in this skill are relative to the skill directory.",
    ]
    if resources:
        lines.append("<skill_resources>")
        lines.extend(f"  <file>{path}</file>" for path in resources)
        lines.append("</skill_resources>")
    lines.append("</skill_content>")
    return "\n".join(lines)


def _list_resources(directory: Path, *, max_resources: int) -> list[str]:
    resources: list[str] = []
    for path in sorted(directory.rglob("*"), key=lambda p: p.as_posix()):
        if len(resources) >= max_resources:
            resources.append(f"... resource list capped at {max_resources} files")
            break
        if not path.is_file() or path.name == "SKILL.md":
            continue
        if any(part in {".git", "node_modules", "__pycache__"} for part in path.parts):
            continue
        resources.append(path.relative_to(directory).as_posix())
    return resources


__all__ = ["ActivateSkillTool"]
