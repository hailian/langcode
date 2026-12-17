"""工具元数据与执行管线。

每个工具声明只读/破坏性/风险级别/副作用范围/超时/并发安全，
执行时统一做入参校验（pydantic）、超时控制与输出截断。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pydantic

# 输出默认截断 64K 字符（64,000），防止工具结果撑爆上下文
DEFAULT_MAX_OUTPUT_CHARS = 64_000


class EmptyArgs(pydantic.BaseModel):
    """无参工具的入参模型（pydantic 不允许直接实例化 BaseModel）。所有工具共用。"""



class RiskLevel(str, Enum):
    """风险级别：权限系统按此决定默认放行或请求确认。"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SideEffectScope(str, Enum):
    """副作用范围：none < session < workspace < git < network < system。"""

    NONE = "none"
    SESSION = "session"
    WORKSPACE = "workspace"
    GIT = "git"
    NETWORK = "network"
    SYSTEM = "system"


@dataclass
class ToolContext:
    """工具执行上下文：工作目录与扩展载荷（session_id、审批器等）。"""

    working_dir: Path
    session_id: str = "default"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolOutcome:
    """工具执行结果；失败时 ok=False 且 output 为错误信息（回灌模型自纠错）。"""

    ok: bool
    output: str

    def __str__(self) -> str:
        return self.output


def unknown_tool_outcome(name: str) -> ToolOutcome:
    """未知工具的统一拒绝结果：graph 预置路径与 scheduler 执行路径共用一份
    文案（此前两处独立维护，改动需双处同步且无同步约束）。"""
    return ToolOutcome(ok=False, output=f"未知工具: {name}（检查工具名拼写）")


@dataclass
class ToolSpec:
    """一个工具的完整声明。

    handler 为 `async (args: dict, ctx: ToolContext) -> str`。
    """

    name: str
    description: str
    handler: Callable[[dict[str, Any], ToolContext], Awaitable[str]]
    args_model: type[pydantic.BaseModel]
    read_only: bool = False
    # 能否与其他工具并行执行；写文件/执行命令等按批串行
    concurrent_safe: bool = False
    risk_level: RiskLevel = RiskLevel.MEDIUM
    side_effect_scope: SideEffectScope = SideEffectScope.NONE
    timeout_ms: int = 60_000
    max_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    # 截断时附给模型的续读引导（工具名差异化：如 read_file 的 offset/limit）
    resume_hint: str = ""
    # 计划模式（只读探索）下是否可用；默认与 read_only 一致
    allowed_in_plan_mode: bool | None = None

    @property
    def plan_allowed(self) -> bool:
        return self.read_only if self.allowed_in_plan_mode is None else self.allowed_in_plan_mode


def _truncate(text: str, max_chars: int, resume_hint: str = "") -> str:
    """按字符截断（字节截断会把中文腰斩成乱码），附截断说明与分段获取引导。

    resume_hint 按工具给出恢复路径（如 read_file 的 offset/limit），
    让模型知道如何续读，而不是面对无引导的半截输出。
    """
    if len(text) <= max_chars:
        return text
    hint = f"\n{resume_hint}" if resume_hint else ""
    return f"{text[:max_chars]}\n…[输出已截断：原始 {len(text)} 字符 > {max_chars} 上限。{hint}]"


async def run_tool(
    spec: ToolSpec,
    args: dict[str, Any],
    ctx: ToolContext,
) -> ToolOutcome:
    """统一执行入口：校验入参 → 超时执行 → 截断输出；异常转错误结果。

    错误路径同样截断：校验错误含完整入参 dump、异常消息可能极长，
    不截断会让超大参数原样进上下文。

    超时的取消边界：wait_for 能真正取消异步 handler；经 asyncio.to_thread
    下放的同步 I/O（glob 遍历、纯 Python grep、fs 读写）无法被取消——超时
    只是「不再等待」，线程会跑到自然结束。进程类工具（bash/rg）有进程组/
    子进程级回收，是真取消。
    """
    try:
        validated = spec.args_model.model_validate(args)
    except pydantic.ValidationError as exc:
        message = f"参数校验失败: {exc.error_count()} 处错误\n{exc}"
        return ToolOutcome(ok=False, output=_truncate(message, spec.max_chars))
    try:
        output = await asyncio.wait_for(
            spec.handler(validated.model_dump(exclude_none=True), ctx),
            timeout=spec.timeout_ms / 1000,
        )
    # 同时接住 wait_for 的 asyncio.TimeoutError 与工具自行 raise 的内建
    # TimeoutError（如 bash 命令超时）：3.11+ 两者同类，3.10 不是——统一
    # 归入超时文案，避免 3.10 下走通用 except 输出不一致的错误信息
    except (asyncio.TimeoutError, TimeoutError):
        return ToolOutcome(
            ok=False, output=_truncate(f"工具 {spec.name} 超时（>{spec.timeout_ms}ms）", spec.max_chars)
        )
    except Exception as exc:  # noqa: BLE001 —— 工具错误应回灌模型自纠错，不向上抛
        message = f"工具 {spec.name} 执行失败: {type(exc).__name__}: {exc}"
        return ToolOutcome(ok=False, output=_truncate(message, spec.max_chars))
    return ToolOutcome(ok=True, output=_truncate(output, spec.max_chars, spec.resume_hint))
