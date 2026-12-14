"""task 工具：派发子代理执行独立任务。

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
    # min_length=1：pydantic 对 str 的 min_length 按字符数计，空串直接拒绝；
    # 纯空白串由派发入口 strip 后拦截（schema 层无法表达 strip 语义）
    prompt: str = pydantic.Field(
        min_length=1, description="给子代理的完整任务指令，需自包含（子代理看不到父会话上下文）"
    )
    subagent_type: str = pydantic.Field(
        default="general-purpose", description="子代理类型（见系统提示词中的 agent 目录）"
    )


async def _run_task(args: dict[str, Any], ctx: ToolContext) -> str:
    dispatcher: SubagentDispatcher | None = ctx.extra.get("subagent_dispatcher")
    if dispatcher is None:
        return "错误: 当前环境不允许派发子代理（缺少 dispatcher）"
    prompt = args["prompt"].strip()
    if not prompt:
        return "错误: prompt 不能为空（子代理需要自包含的任务指令才能执行）"
    return await dispatcher(prompt, args["subagent_type"], ctx)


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
        # 元数据按子代理能力上限声明（保守口径）：子代理继承父权限模式，
        # 可跑 bash、写文件——风险与副作用范围不能按「只是转发 prompt」低估。
        # concurrent_safe=False：同批多个子代理串行执行，避免并行子代理写
        # 同一工作区产生竞态；真正的并行探索走 workflow fan-out（各带独立
        # 信号量与串行审批通道）。
        concurrent_safe=False,
        risk_level=RiskLevel.HIGH,
        side_effect_scope=SideEffectScope.SYSTEM,
        timeout_ms=600_000,
    )
