"""工具调用调度：按并发安全分组，批内 gather 并行、批间串行。

参照 ZCode ToolScheduler：concurrentSafe=false 的工具（bash/写文件）
独占一批；连续的并发安全工具（读文件/搜索）合并一批并行执行。
"""

from __future__ import annotations

import asyncio
from typing import Any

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
    """执行全部工具调用，返回 [{call, outcome}]（保持输入顺序）。"""
    results: dict[int, dict[str, Any]] = {}
    for batch in schedule_batches(tool_calls, specs):
        outcomes = await asyncio.gather(
            *[_run_one(call, specs, ctx) for call in batch],
            return_exceptions=False,
        )
        for call, outcome in zip(batch, outcomes, strict=True):
            results[id(call)] = {"call": call, "outcome": outcome}
    # asyncio.gather 保序，id 映射只为防御性兜底
    return [results[id(call)] for call in tool_calls]


async def _run_one(
    call: dict[str, Any],
    specs: dict[str, ToolSpec],
    ctx: ToolContext,
) -> ToolOutcome:
    spec = specs.get(call["name"])
    if spec is None:
        return ToolOutcome(ok=False, output=f"未知工具: {call['name']}（检查工具名拼写）")
    return await run_tool(spec, call.get("args") or {}, ctx)
