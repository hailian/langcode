"""bash 工具：执行 shell 命令，超时控制 + 输出合并截断。"""

from __future__ import annotations

import asyncio
import os

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolSpec


class BashArgs(pydantic.BaseModel):
    command: str = pydantic.Field(description="要执行的 shell 命令")
    timeout_ms: int = pydantic.Field(
        default=120_000, ge=1, le=600_000, description="命令超时（毫秒），上限 10 分钟"
    )


async def _run_bash(args: dict, ctx) -> str:
    proc = await asyncio.create_subprocess_shell(
        args["command"],
        cwd=str(ctx.working_dir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "LC_ALL": "C.UTF-8"},
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=args["timeout_ms"] / 1000)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise TimeoutError(f"命令超时（>{args['timeout_ms']}ms）：{args['command']}") from None
    parts = []
    if stdout:
        parts.append(stdout.decode("utf-8", errors="replace"))
    if stderr:
        parts.append("[stderr]\n" + stderr.decode("utf-8", errors="replace"))
    parts.append(f"[exit code: {proc.returncode}]")
    return "\n".join(parts)


def bash_tool() -> ToolSpec:
    return ToolSpec(
        name="bash",
        description=(
            "在工作目录执行 shell 命令并返回 stdout/stderr 与退出码。"
            "适用于构建、测试、git 等任意命令；交互式命令会挂起直到超时，应避免。"
        ),
        handler=_run_bash,
        args_model=BashArgs,
        read_only=False,
        destructive=False,
        concurrent_safe=False,
        risk_level=RiskLevel.HIGH,
        side_effect_scope=SideEffectScope.SYSTEM,
        timeout_ms=600_000,
        max_output_bytes=64 * 1024,
    )
