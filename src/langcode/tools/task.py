"""task 工具：派发子代理执行独立任务（参照 ZCode Agent/Task 工具）。

可用性由 ctx.extra["subagent_dispatcher"] 决定（REPL/CLI 注入；
workflow 子代理与未接线环境返回错误，防递归）。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

# dispatcher(prompt, profile_name, parent_ctx) -> 子代理最终文本
SubagentDispatcher = Callable[[str, str, ToolContext], Awaitable[str]]


class TaskArgs(pydantic.BaseModel):
    description: str = pydantic.Field(description="任务简述（3-5 个词），用于展示")
    prompt: str = pydantic.Field(description="给子代理的完整任务指令，需自包含（子代理看不到父会话上下文）")
    subagent_type: str = pydantic.Field(
        default="general-purpose", description="子代理类型（见系统提示词中的 agent 目录）"
    )


async def _run_task(args: dict[str, Any], ctx: ToolContext) -> str:
    dispatcher: SubagentDispatcher | None = ctx.extra.get("subagent_dispatcher")
    if dispatcher is None:
        return "错误: 当前环境不允许派发子代理（缺少 dispatcher）"
    return await dispatcher(args["prompt"], args["subagent_type"], ctx)


def task_tool() -> ToolSpec:
    return ToolSpec(
        name="task",
        description=(
            "派发子代理执行独立任务。子代理拥有独立上下文与隔离工具集，适合并行探索、"
            "大范围搜索、独立子任务。prompt 必须自包含；子代理完成后返回最终结论。"
        ),
        handler=_run_task,
        args_model=TaskArgs,
        read_only=False,
        destructive=False,
        concurrent_safe=True,  # 多个子代理可并行
        risk_level=RiskLevel.LOW,
        side_effect_scope=SideEffectScope.SESSION,
        timeout_ms=600_000,
    )
