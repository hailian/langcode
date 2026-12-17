"""技能系统：SKILL.md 发现、目录注入系统提示词、按需加载全文。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    source: str  # builtin | project | user
    body: str = ""


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """剥离 YAML frontmatter：返回 (meta, 正文)。

    parse_skill_md 与 load_skill_body 共用（此前两份独立实现，frontmatter
    语义改动需双处同步）。无 frontmatter 时 meta 为空、正文原样返回。
    """
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            meta = yaml.safe_load(parts[1]) or {}
            if not isinstance(meta, dict):
                meta = {}
            return meta, parts[2].strip()
    return {}, text


def parse_skill_md(path: Path, source: str) -> Skill:
    """解析 `<dir>/SKILL.md`：YAML frontmatter（name/description）+ 正文指令。"""
    meta, body = _split_frontmatter(path.read_text(encoding="utf-8"))
    name = str(meta.get("name") or path.parent.name)
    return Skill(
        name=name,
        description=str(meta.get("description") or ""),
        path=path,
        source=source,
        body=body,
    )


def skill_search_paths(working_dir: Path) -> list[tuple[Path, str]]:
    """发现目录：项目 .langcode/skills/*/SKILL.md 与 ~/.langcode/skills/*/SKILL.md。"""
    return [
        (working_dir / ".langcode" / "skills", "project"),
        (Path.home() / ".langcode" / "skills", "user"),
    ]


def discover_skills(working_dir: Path, errors: list[str] | None = None) -> dict[str, Skill]:
    """发现技能；坏文件跳过不拖垮发现。传入 errors 时收集跳过原因，
    与 discover_agents 的口径一致（前端拼错 frontmatter 时技能无声不可用、
    难排查——现在会话就绪时提示）。"""
    skills: dict[str, Skill] = {}
    for base, source in skill_search_paths(working_dir):
        if not base.is_dir():
            continue
        for skill_md in sorted(base.glob("*/SKILL.md")):
            try:
                skill = parse_skill_md(skill_md, source)
            except Exception as exc:  # noqa: BLE001 —— 单个坏文件不拖垮发现
                if errors is not None:
                    errors.append(f"{skill_md}: {type(exc).__name__}: {exc}")
                continue
            skills[skill.name] = skill
    return skills


def load_skill_body(skill: Skill) -> str:
    """返回技能完整指令正文（缓存于 Skill.body，首次读取）。"""
    if not skill.body:
        _, skill.body = _split_frontmatter(skill.path.read_text(encoding="utf-8"))
    return skill.body
