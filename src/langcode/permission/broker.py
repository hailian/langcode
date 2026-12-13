"""审批 broker：协议与实现（交互确认 / 全放行 / 全拒绝）。"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from rich.console import Console


class ApprovalBroker(Protocol):
    """审批弹层抽象：REPL 弹确认框，headless 用自动实现。"""

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        """返回 "allow" / "always" / "deny"。"""
        ...

    def is_interactive(self) -> bool:
        """是否真的会向用户征求决策（False 表示只会自动放行/拒绝）。"""
        ...


class InteractiveApprovalBroker:
    """REPL 弹层：rich Confirm 确认（在线程里跑同步输入，避免阻塞事件循环）。"""

    def __init__(self, console: Console) -> None:
        self.console = console

    def is_interactive(self) -> bool:
        return True

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        from rich.prompt import Confirm

        def _ask() -> str:
            self.console.print(f"[bold yellow]需要批准[/bold yellow] {reason}")
            args_preview = str(args)[:400]
            self.console.print(f"[yellow]工具 {tool_name} 参数:[/yellow] {args_preview}")
            if Confirm.ask("允许执行？", console=self.console, default=False):
                if Confirm.ask("本会话内总是允许该操作？", console=self.console, default=False):
                    return "always"
                return "allow"
            return "deny"

        return await asyncio.to_thread(_ask)


class AllowAllBroker:
    """yolo 模式 / 测试用：一律放行。"""

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        return "allow"

    def is_interactive(self) -> bool:
        return False


class DenyAllBroker:
    """headless 非交互模式：一律拒绝并说明原因。"""

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        return "deny"

    def is_interactive(self) -> bool:
        return False


class SerializedApprovalBroker:
    """把并发审批串行化：同一时刻只弹一个确认。

    workflow fan-out 等并发路径上多项同时需要确认时，裸 broker 会并发
    弹出多个交互提示、竞争终端 stdin；包一层互斥锁逐个问。
    """

    def __init__(self, inner: ApprovalBroker) -> None:
        self._inner = inner
        self._lock = asyncio.Lock()

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        async with self._lock:
            return await self._inner.request_approval(tool_name, args, reason)

    def is_interactive(self) -> bool:
        # 串行壳的交互性取决于被包装的真实 broker（如 InteractiveApprovalBroker）
        return self._inner.is_interactive()
