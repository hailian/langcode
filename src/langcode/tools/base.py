"""工具元数据与执行管线。

参照 ZCode 的 ToolEntry/ToolMetadata 设计：每个工具声明
只读/破坏性/风险级别/副作用范围/超时/并发安全，执行时统一做
入参校验（pydantic）、超时控制与输出截断。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pydantic

# 输出默认截断 64KB，防止工具结果撑爆上下文
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024


class EmptyToolArgs(pydantic.BaseModel):
    """无参工具的入参模型（pydantic 不允许直接实例化 BaseModel）。"""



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
    destructive: bool = False
    # 能否与其他工具并行执行；写文件/执行命令等按批串行
    concurrent_safe: bool = False
    risk_level: RiskLevel = RiskLevel.MEDIUM
    side_effect_scope: SideEffectScope = SideEffectScope.NONE
    timeout_ms: int = 60_000
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    # 计划模式（只读探索）下是否可用；默认与 read_only 一致
    allowed_in_plan_mode: bool | None = None

    @property
    def plan_allowed(self) -> bool:
        return self.read_only if self.allowed_in_plan_mode is None else self.allowed_in_plan_mode


def _truncate(text: str, max_bytes: int) -> str:
    """按字节截断输出，并附加截断说明（模型需要知道结果不完整）。"""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    cut = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return f"{cut}\n…[输出已截断，原始 {len(encoded)} 字节 > {max_bytes} 字节上限]"


async def run_tool(
    spec: ToolSpec,
    args: dict[str, Any],
    ctx: ToolContext,
) -> ToolOutcome:
    """统一执行入口：校验入参 → 超时执行 → 截断输出；异常转错误结果。"""
    try:
        validated = spec.args_model.model_validate(args)
    except pydantic.ValidationError as exc:
        return ToolOutcome(ok=False, output=f"参数校验失败: {exc.error_count()} 处错误\n{exc}")
    try:
        output = await asyncio.wait_for(
            spec.handler(validated.model_dump(exclude_none=True), ctx),
            timeout=spec.timeout_ms / 1000,
        )
    except asyncio.TimeoutError:
        return ToolOutcome(
            ok=False, output=f"工具 {spec.name} 超时（>{spec.timeout_ms}ms）"
        )
    except Exception as exc:  # noqa: BLE001 —— 工具错误应回灌模型自纠错，不向上抛
        return ToolOutcome(ok=False, output=f"工具 {spec.name} 执行失败: {type(exc).__name__}: {exc}")
    return ToolOutcome(ok=True, output=_truncate(output, spec.max_output_bytes))
