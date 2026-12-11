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


class InteractiveApprovalBroker:
    """REPL 弹层：rich Confirm 确认（在线程里跑同步输入，避免阻塞事件循环）。"""

    def __init__(self, console: Console) -> None:
        self.console = console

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


class DenyAllBroker:
    """headless 非交互模式：一律拒绝并说明原因。"""

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        return "deny"
