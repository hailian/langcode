"""工具调用调度：按并发安全分组，批内 gather 并行、批间串行。

concurrentSafe=false 的工具（bash/写文件）独占一批；连续的并发安全
工具（读文件/搜索）合并一批并行执行。
"""

from __future__ import annotations

import asyncio
from typing import Any

from langcode.logging import get_logger
from langcode.tools.base import ToolContext, ToolOutcome, ToolSpec, run_tool


def schedule_batches(tool_calls: list[dict[str, Any]], specs: dict[str, ToolSpec]) -> list[list[dict[str, Any]]]:
    """把模型发来的 tool_calls 切分为执行批次。

    规则：未知工具与并发不安全的工具各自成批；连续的并发安全工具合并。
    """
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for call in tool_calls:
        spec = specs.get(call["name"])
        safe = bool(spec and spec.concurrent_safe)
        if safe:
            current.append(call)
        else:
            if current:
                batches.append(current)
                current = []
            batches.append([call])
    if current:
        batches.append(current)
    return batches


async def execute_tool_calls(
    tool_calls: list[dict[str, Any]],
    specs: dict[str, ToolSpec],
    ctx: ToolContext,
) -> list[dict[str, Any]]:
    """执行全部工具调用，返回 [{call, outcome}]（保持输入顺序）。

    按索引映射结果（gather 保序；此前用 id(call) 当字典键，依赖对象
    存活期，属脆弱写法）。
    """
    results: list[dict[str, Any]] = []
    for batch in schedule_batches(tool_calls, specs):
        outcomes = await asyncio.gather(
            *[_run_one(call, specs, ctx) for call in batch],
            return_exceptions=False,
        )
        results.extend({"call": call, "outcome": outcome} for call, outcome in zip(batch, outcomes, strict=True))
    return results


async def _run_one(
    call: dict[str, Any],
    specs: dict[str, ToolSpec],
    ctx: ToolContext,
) -> ToolOutcome:
    spec = specs.get(call["name"])
    if spec is None:
        return ToolOutcome(ok=False, output=f"未知工具: {call['name']}（检查工具名拼写）")
    args = call.get("args") or {}
    outcome = await run_tool(spec, args, ctx)
    # 工具调用审计（DEBUG 级别，默认不输出）
    get_logger("tool.audit").debug(
        "tool_call name=%s ok=%s session=%s args=%s",
        call["name"], outcome.ok, ctx.session_id,
        str(args)[:300],
    )
    return outcome
