"""skill 工具：按需加载技能的完整指令到上下文。"""

from __future__ import annotations

from typing import Any

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec


class SkillArgs(pydantic.BaseModel):
    skill: str = pydantic.Field(description="要加载的技能名（见系统提示词中的技能列表）")


async def _run_skill(args: dict[str, Any], ctx: ToolContext) -> str:
    loader = ctx.extra.get("skill_loader")
    if loader is None:
        raise ValueError("当前环境没有可用技能（未配置 skill_loader）")
    result = loader(args["skill"])
    if _is_awaitable(result):
        result = await result
    if isinstance(result, str) and result.startswith("错误:"):
        # 未知技能走统一错误通道（ok=False）
        raise ValueError(result.removeprefix("错误: "))
    return result


def _is_awaitable(value: Any) -> bool:
    import inspect

    return inspect.isawaitable(value)


def skill_tool() -> ToolSpec:
    return ToolSpec(
        name="skill",
        description="加载技能的完整指令（SKILL.md 正文）到当前上下文。技能描述见系统提示词；需要遵循某技能流程时调用。",
        handler=_run_skill,
        args_model=SkillArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.LOW,
        side_effect_scope=SideEffectScope.SESSION,
    )
