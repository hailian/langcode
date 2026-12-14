"""审批 broker：协议与实现（交互确认 / 全放行 / 全拒绝）。"""

from __future__ import annotations

import asyncio
import os
import select
import sys
import threading
from collections.abc import Callable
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
    """REPL 弹层：rich Confirm 确认（在线程里跑同步输入，避免阻塞事件循环）。

    interrupt_event（threading.Event）：Esc 中断镜像。置位则 fail-closed
    「已中断，审批自动拒绝」——Esc 取消回合任务无法穿透 to_thread 里的
    input() 阻塞，旧实现审批弹层挂在屏幕上下不去，用户后续敲键又被
    Esc watcher 抢读入队，审批永远收不到应答。现在 request_approval 先查
    事件，_ask 轮询 select(50ms)+os.read（复用 _esc_watch 既有模式），
    事件置位即返回，线程不再无限阻塞。

    pending_observer：审批开始/结束回调（REPLApp 注入，置 app._approval_pending）。
    回调在 request_approval 协程体内（事件循环线程）调用——审批挂起期间
    Esc watcher 让出 stdin fd，避免与 ask 线程双读者抢键。
    """

    def __init__(
        self,
        console: Console,
        interrupt_event: threading.Event | None = None,
        pending_observer: Callable[[bool], None] | None = None,
    ) -> None:
        self.console = console
        self._interrupt_event = interrupt_event
        self._pending_observer = pending_observer

    def is_interactive(self) -> bool:
        return True

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        if self._interrupt_event is not None and self._interrupt_event.is_set():
            # fail-closed：回合已被 Esc 中断，审批不再征求决策
            self._print_interrupted()
            return "deny"
        if self._pending_observer is not None:
            self._pending_observer(True)
        try:
            return await asyncio.to_thread(self._ask, tool_name, args, reason)
        finally:
            if self._pending_observer is not None:
                self._pending_observer(False)

    def _print_interrupted(self) -> None:
        """中断自动拒绝的提示：broker 线程内 rich console.print（沿用 _ask
        既有口径，不引入新渲染通道）；入口检查路径在事件循环线程上调用。"""
        self.console.print("已中断，审批自动拒绝", style="dim", markup=False, highlight=False)

    def _stdin_fd(self) -> int | None:
        """审批读取的 stdin fd；pytest 捕获等无 fileno 场景返回 None。"""
        try:
            return sys.stdin.fileno()
        except (AttributeError, ValueError, OSError):
            return None

    def _ask(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        self.console.print(f"[bold yellow]需要批准[/bold yellow] {reason}")
        args_preview = str(args)[:400]
        self.console.print(f"[yellow]工具 {tool_name} 参数:[/yellow] {args_preview}")
        first = self._confirm("允许执行？", default=False)
        if first is None:
            self._print_interrupted()
            return "deny"
        if not first:
            return "deny"
        second = self._confirm("本会话内总是允许该操作？", default=False)
        if second is None:
            self._print_interrupted()
            return "deny"
        return "always" if second else "allow"

    def _confirm(self, prompt: str, default: bool) -> bool | None:
        """cbreak 下 select(50ms)+os.read 轮询读一行 y/n；None 表示被中断。

        中断事件置位即返回（fail-closed 拒绝），线程不再无限阻塞 input()；
        读到 ESC 字节同样按中断处理（用户按 Esc 打断审批弹层）。fd 不可用
        或无 termios 时退回阻塞式 rich Confirm（旧行为，非交互环境不变）。
        """
        import termios
        import tty

        fd = self._stdin_fd()
        if fd is None:
            from rich.prompt import Confirm

            return Confirm.ask(prompt, console=self.console, default=default)
        old_attr = None
        try:
            old_attr = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except (termios.error, OSError):
            from rich.prompt import Confirm

            return Confirm.ask(prompt, console=self.console, default=default)
        self.console.print(f"[bold]{prompt}[/bold] ", end="", markup=True, highlight=False)
        buf = b""
        try:
            while True:
                if self._interrupt_event is not None and self._interrupt_event.is_set():
                    return None
                readable, _, _ = select.select([fd], [], [], 0.05)
                if not readable:
                    continue
                try:
                    data = os.read(fd, 32)
                except BlockingIOError:
                    continue  # select 误报（非阻塞 fd 无数据）
                if not data:
                    return default  # EOF：按默认值
                if 0x1B in data:
                    return None  # ESC：用户按 Esc 打断审批（fail-closed）
                buf += data
                if b"\n" in buf or b"\r" in buf:
                    break
            self.console.print()  # 换行收尾
            line = buf.decode("utf-8", errors="replace").strip().lower()
            tokens = line.split()
            if not tokens:
                return default
            return tokens[0] in ("y", "yes")
        finally:
            if old_attr is not None:
                try:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_attr)
                except termios.error:
                    pass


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
