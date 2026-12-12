"""agent 类型定义：markdown frontmatter 文件与内置类型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

PermissionModeLiteral = Literal["auto", "plan"]


@dataclass
class AgentProfile:
    """一个子代理类型：系统提示词 + 工具约束 + 运行参数。"""

    name: str
    description: str
    system_prompt: str
    tools: set[str] | None = None  # 白名单；None = 全部
    disallowed_tools: set[str] = field(default_factory=set)
    model: str | None = None  # 覆盖模型名
    max_turns: int = 30
    permission_mode: PermissionModeLiteral = "auto"  # plan = 只读子代理
    allow_subagents: bool = False  # 是否允许再派发 Task（默认禁止防递归）
    source: str = "builtin"  # builtin | project | user


def _validate_max_turns(value: object, path: Path) -> int:
    """frontmatter max_turns 必须是正整数；非法值明确报错而非静默换默认。

    （旧实现 `int(meta.get("max_turns") or 30)`：显式 0 被 falsy 陷阱静默
    换成 30，负数直接透传使图在第 0 轮即停。）
    """
    if value is None:
        return 30
    try:
        turns = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: max_turns 必须是整数，得到 {value!r}（该文件将被跳过）") from exc
    if turns < 1:
        raise ValueError(f"{path}: max_turns 必须 >= 1，得到 {turns}（该文件将被跳过）")
    return turns


def parse_agent_md(path: Path, source: str) -> AgentProfile:
    """解析 `.langcode/agents/<name>.md`：YAML frontmatter + 正文系统提示词。"""
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            meta = yaml.safe_load(parts[1]) or {}
            body = parts[2].strip()
    if not isinstance(meta, dict):
        meta = {}
    name = str(meta.get("name") or path.stem)
    return AgentProfile(
        name=name,
        description=str(meta.get("description") or ""),
        system_prompt=body,
        tools=set(meta["tools"]) if meta.get("tools") else None,
        disallowed_tools=set(meta.get("disallowed_tools") or []),
        model=meta.get("model"),
        max_turns=_validate_max_turns(meta.get("max_turns"), path),
        permission_mode=_validate_permission_mode(meta.get("permission_mode"), path),
        allow_subagents=bool(meta.get("allow_subagents", False)),
        source=source,
    )


def _validate_permission_mode(value: object, path: Path) -> str:
    """frontmatter permission_mode 必须是 auto/plan；拼错的值明确报错而非静默降级。"""
    if value is None:
        return "auto"
    if value in ("auto", "plan"):
        return str(value)
    raise ValueError(
        f"{path}: permission_mode 必须是 auto 或 plan，得到 {value!r}（该文件将被跳过）"
    )


def agent_search_paths(working_dir: Path) -> list[tuple[Path, str]]:
    """发现目录：项目 .langcode/agents 与用户 ~/.langcode/agents。"""
    paths: list[tuple[Path, str]] = [(working_dir / ".langcode" / "agents", "project")]
    home = Path.home() / ".langcode" / "agents"
    paths.append((home, "user"))
    return paths


def discover_agents(working_dir: Path, errors: list[str] | None = None) -> dict[str, AgentProfile]:
    """内置类型 + 项目/用户目录发现；同名后者覆盖内置。

    单个坏文件不拖垮发现流程；传入 errors 列表时可收集跳过原因供上层提示。
    """
    from langcode.subagent.builtins import builtin_profiles

    profiles: dict[str, AgentProfile] = {p.name: p for p in builtin_profiles()}
    for base, source in agent_search_paths(working_dir):
        if not base.is_dir():
            continue
        for md in sorted(base.glob("*.md")):
            try:
                profile = parse_agent_md(md, source)
            except Exception as exc:  # noqa: BLE001 —— 单个坏文件不拖垮发现流程
                if errors is not None:
                    errors.append(f"{md.name}: {type(exc).__name__}: {exc}")
                continue
            profiles[profile.name] = profile
    return profiles
