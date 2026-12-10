"""
framework/skills.py - Agent Skills (week 12, 12f): SKILL.md files loaded with progressive disclosure

A skill is a directory with a SKILL.md (front matter `name` + `description`, then the instructions)
and optional files under it (references, templates). Three levels of loading:
1. catalogue(): one line per skill (name + description) that always sits in the system prompt
2. body(name): the instructions, loaded when the model decides the skill applies
3. read_file(name, path): a referenced file, loaded only when the instructions point to it

as_tools() exposes levels 2 and 3 to an agent as load_skill / read_skill_file.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import StructuredTool, ToolException

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


@dataclass
class Skill:
    name: str
    description: str
    body: str
    root: Path


def parse_skill(path: Path) -> Skill:
    match = FRONT_MATTER.match(path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"{path}: missing --- front matter ---")
    fields = dict(
        line.split(":", 1) for line in match.group(1).splitlines() if ":" in line
    )
    fields = {k.strip(): v.strip() for k, v in fields.items()}
    if not fields.get("name") or not fields.get("description"):
        raise ValueError(f"{path}: front matter needs name and description")
    return Skill(
        fields["name"], fields["description"], match.group(2).strip(), path.parent
    )


class SkillLibrary:
    def __init__(self, directory: Path):
        self.skills = {
            s.name: s
            for s in (parse_skill(p) for p in sorted(directory.glob("*/SKILL.md")))
        }

    def catalogue(self) -> str:
        return "\n".join(f"- {s.name}: {s.description}" for s in self.skills.values())

    def body(self, name: str) -> str:
        if name not in self.skills:
            raise ToolException(
                f"unknown skill {name!r}; available: {list(self.skills)}"
            )
        return self.skills[name].body

    def read_file(self, name: str, path: str) -> str:
        skill = self.skills.get(name)
        if skill is None:
            raise ToolException(
                f"unknown skill {name!r}; available: {list(self.skills)}"
            )
        target = (skill.root / path).resolve()
        if not target.is_relative_to(skill.root.resolve()) or not target.is_file():
            raise ToolException(f"{path!r} is not a file inside skill {name!r}")
        return target.read_text(encoding="utf-8")

    def full_prompt(self) -> str:
        """Every skill's instructions pasted in, the baseline progressive disclosure is compared against."""
        return "\n\n".join(
            f"# Skill: {s.name}\n\n{s.body}" for s in self.skills.values()
        )

    def as_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(
                self.body,
                name="load_skill",
                description="加载一个 skill 的完整说明。任务和某个 skill 的描述相符时, 先调用它, 再按说明做。",
                handle_tool_error=True,
            ),
            StructuredTool.from_function(
                self.read_file,
                name="read_skill_file",
                description="读取 skill 目录里的参考文件(path 是 SKILL.md 里提到的相对路径)。",
                handle_tool_error=True,
            ),
        ]
