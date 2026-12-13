"""bash 工具：执行 shell 命令，超时控制 + 输出合并截断。

子进程隔离：stdin 接 /dev/null（交互式命令读到 EOF 立即退出，
不会吃掉 REPL 终端的用户输入）；独立进程组启动，超时按进程组
整体 SIGKILL（后台派生的子进程一并回收，不留孤儿）。
"""

from __future__ import annotations

import asyncio
import inspect
import os
import signal
import sys

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolSpec


class BashArgs(pydantic.BaseModel):
    command: str = pydantic.Field(description="要执行的 shell 命令")
    timeout_ms: int = pydantic.Field(
        default=120_000, ge=1, le=600_000, description="命令超时（毫秒），上限 10 分钟"
    )


# 按名包含这些片段的环境变量不传给 bash：防 LLM 生成的命令在
# yolo/已批准场景下外泄 API key 等凭据（README 已声明非安全沙箱，此为纵深防御）。
# 只按名匹配：值过滤会误伤正常变量（如说明文字恰好含 token 的配置项）。
# 密钥类用具体名（API_KEY/ACCESS_KEY/…）而非泛化的 "_KEY"：后者会误剥
# GPG_KEY、KEYSTORE 等非凭据变量。宁可漏剥不可误伤，按需追加具体名。
_SENSITIVE_ENV_NAME_PATTERNS = (
    "API_KEY", "ACCESS_KEY", "SECRET_KEY", "PRIVATE_KEY", "MASTER_KEY", "SESSION_KEY",
    "API_TOKEN", "ACCESS_TOKEN", "REFRESH_TOKEN", "AUTH_TOKEN", "BEARER_TOKEN",
    "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD", "_CREDENTIAL", "_CREDENTIALS",
)


def _sanitized_env() -> dict[str, str]:
    """剥离含凭据的环境变量后供 bash 使用。"""
    return {key: value for key, value in os.environ.items()
            if not any(pat in key.upper() for pat in _SENSITIVE_ENV_NAME_PATTERNS)}


def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """按进程组整体 SIGKILL；非 POSIX 平台退化为直接 kill。"""
    if sys.platform == "win32" or not hasattr(os, "killpg"):
        proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # start_new_session 下 pgid == pid
    except (ProcessLookupError, PermissionError):
        proc.kill()


async def _run_bash(args: dict, ctx) -> str:
    env = _sanitized_env()
    if sys.platform == "linux":
        # C.UTF-8 在 macOS/Windows 上通常不存在，只在 Linux 下固定 locale
        env.setdefault("LC_ALL", "C.UTF-8")
    # 流式输出回调：长命令（npm install 等）执行期间实时推送输出给用户，
    # 而非等 communicate() 一次性返回（此前完成前对用户完全不可见）。
    # 工具最终仍返回完整文本（供模型分析），回调只负责 UI 侧的实时性。
    on_output = ctx.extra.get("on_output")
    proc = await asyncio.create_subprocess_shell(
        args["command"],
        cwd=str(ctx.working_dir),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=(sys.platform != "win32"),
    )

    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

    async def _pump_collect(stream, sink: list[str], is_stderr: bool) -> None:
        while True:
            line = await stream.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip("\n")
            sink.append(text)
            if is_stderr:
                text = f"[stderr] {text}"
            if on_output is not None and text:
                try:
                    result = on_output(text)
                    if inspect.isawaitable(result):
                        await result
                except Exception:  # noqa: BLE001 —— UI 回调失败不影响命令执行
                    pass

    try:
        await asyncio.wait_for(
            asyncio.gather(
                _pump_collect(proc.stdout, stdout_lines, False),
                _pump_collect(proc.stderr, stderr_lines, True),
                proc.wait(),  # 流读完等进程退出，returncode 才有值（communicate 语义）
            ),
            timeout=args["timeout_ms"] / 1000,
        )
    except asyncio.TimeoutError:
        _kill_process_tree(proc)
        await proc.wait()
        raise TimeoutError(f"命令超时（>{args['timeout_ms']}ms）：{args['command']}") from None
    except asyncio.CancelledError:
        # 运行中取消（Ctrl+C）：进程组一并回收，避免后台子进程成孤儿继续跑
        _kill_process_tree(proc)
        try:
            await proc.wait()
        except Exception:  # noqa: BLE001 —— 取消上下文中等待失败不掩盖原始取消
            pass
        raise
    parts = []
    if stdout_lines:
        parts.append("\n".join(stdout_lines))
    if stderr_lines:
        parts.append("[stderr]\n" + "\n".join(stderr_lines))
    parts.append(f"[exit code: {proc.returncode}]")
    return "\n".join(parts)


def bash_tool() -> ToolSpec:
    return ToolSpec(
        name="bash",
        description=(
            "在工作目录执行 shell 命令并返回 stdout/stderr 与退出码。"
            "适用于构建、测试、git 等任意命令；stdin 已接入 /dev/null，"
            "交互式命令会立即收到 EOF 退出，应避免依赖交互输入的命令。"
            "注：API key / token / secret / password 类环境变量不会传入 bash，"
            "命令若需要凭据请改用 read_file 读配置文件或显式传值。"
        ),
        handler=_run_bash,
        args_model=BashArgs,
        read_only=False,
        concurrent_safe=False,
        risk_level=RiskLevel.HIGH,
        side_effect_scope=SideEffectScope.SYSTEM,
        # 工具级兜底必须大于命令级上限（600s）：否则用户传满上限时两层
        # 计时同时到期，"工具超时"与"命令超时"的错误来源不确定
        timeout_ms=660_000,
        max_chars=64_000,
        resume_hint="可改用更精确的命令（如 grep/tail -n）缩小输出，或用 bash 的 timeout_ms 与管道分段查看。",
    )
