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

    interrupt_event（threading.Event）+ epoch_provider（回合代际计数）：Esc
    中断镜像。置位则 fail-closed「已中断，审批自动拒绝」——Esc 取消回合
    任务无法穿透 to_thread 里的 input() 阻塞，旧实现审批弹层挂在屏幕上下
    不去，用户后续敲键又被 Esc watcher 抢读入队，审批永远收不到应答。
    现在 request_approval 先查事件，_ask 轮询 select(50ms)+os.read（复用
    _esc_watch 既有模式），事件置位即返回，线程不再无限阻塞。

    epoch_provider 修复 set→clear 竞态：threading.Event 是一次性信号——
    回合收场（finally）清位与审批线程 50ms 轮询可能落在同一周期，线程
    永远看不到置位而成为僵尸读者（继续抢 stdin 吃掉下轮按键）。代际计数
    单调递增：_ask 启动时捕获当前代际，任何收场（Esc/Ctrl+C 都经过
    _run_turn finally）bump 后代际必然变化，线程下轮轮询即退出，与清位
    时序无关。

    pending_observer：审批开始/结束回调（REPLApp 注入，置 app._approval_pending）。
    回调在 request_approval 协程体内（事件循环线程）调用——审批挂起期间
    Esc watcher 让出 stdin fd，避免与 ask 线程双读者抢键。

    interrupt_observer：审批弹层内用户按 Esc 的回调（REPLApp 注入）：语义
    等同「中断当前操作」——置 _esc_interrupt、bump epoch 并取消回合任务，
    而不是只对该次审批 deny 后回合照跑。
    """

    def __init__(
        self,
        console: Console,
        interrupt_event: threading.Event | None = None,
        pending_observer: Callable[[bool], None] | None = None,
        epoch_provider: Callable[[], int] | None = None,
        interrupt_observer: Callable[[], None] | None = None,
    ) -> None:
        self.console = console
        self._interrupt_event = interrupt_event
        self._pending_observer = pending_observer
        self._epoch_provider = epoch_provider
        self._interrupt_observer = interrupt_observer

    def is_interactive(self) -> bool:
        return True

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        if self._interrupt_event is not None and self._interrupt_event.is_set():
            # fail-closed：回合已被中断，审批不再征求决策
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

    def _interrupt_epoch(self) -> int:
        """当前回合代际。捕获在 _ask 启动时——入口处先查事件（瞬时），
        代际比较放在 _ask 内捕获，失败由 _ask 每轮轮询兜底。"""
        if self._epoch_provider is None:
            return -1
        try:
            return self._epoch_provider()
        except Exception:  # noqa: BLE001 —— provider 不可用按「无代际」处理
            return -1

    def _confirm(self, prompt: str, default: bool) -> bool | None:
        """cbreak 下 select(50ms)+os.read 轮询读一行 y/n；None 表示被中断。

        中断判定三通道：事件置位（Esc watcher 同步置位，瞬时）／回合代际
        变化（回合收场 bump 后下轮轮询必见——修复 set→clear 竞态，Esc 与
        Ctrl+C 两条收场路径共用 _run_turn finally）／读到 ESC 字节（用户
        在弹层内按 Esc：转发 interrupt_observer 置事件并 bump 代际，任务被
        取消后同样走下轮代际判定，语义等同中断当前操作）。fd 不可用或无
        termios 时退回阻塞式 rich Confirm（旧行为，非交互环境不变）。
        """
        try:
            import termios
            import tty
        except ImportError:
            # Windows 等无 termios 平台：退回阻塞式 Confirm（旧行为），
            # 不再让 ImportError 穿透审批弹层
            from rich.prompt import Confirm

            return Confirm.ask(prompt, console=self.console, default=default)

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
        turn_epoch = self._interrupt_epoch()
        buf = b""
        try:
            while True:
                if self._interrupt_event is not None and self._interrupt_event.is_set():
                    return None
                if turn_epoch >= 0 and self._epoch_provider is not None:
                    try:
                        if self._epoch_provider() != turn_epoch:
                            return None  # 回合已收场（Esc/Ctrl+C）：fail-closed
                    except Exception:  # noqa: BLE001 —— provider 异常不阻断轮询
                        pass
                readable, _, _ = select.select([fd], [], [], 0.05)
                if not readable:
                    continue
                try:
                    data = os.read(fd, 4096)
                except BlockingIOError:
                    continue  # select 误报（非阻塞 fd 无数据）
                if not data:
                    return default  # EOF：按默认值
                if 0x1B in data:
                    # 用户按 Esc 打断审批：语义等同「中断当前操作」——
                    # 通知 observer（置 _esc_interrupt + bump 代际 + 取消
                    # 回合任务），事件置位后本方法返回 None（fail-closed）
                    if self._interrupt_observer is not None:
                        self._interrupt_observer()
                    elif self._interrupt_event is not None:
                        self._interrupt_event.set()
                    return None
                buf += data
                if b"\n" in buf or b"\r" in buf:
                    break
            # 粘贴多行/超长输入（"y\n多行内容..."）：首行之后的残留字节留在
            # stdin，会被回合结束后 prompt_toolkit 当成用户指令执行——
            # 读完行后把已到达的批次一并 drain（一次 50ms 静默即止，不无限等）
            while True:
                readable, _, _ = select.select([fd], [], [], 0.05)
                if not readable:
                    break
                try:
                    extra = os.read(fd, 4096)
                except BlockingIOError:
                    break  # select 误报（非阻塞 fd 无数据）：drain 结束
                if not extra:
                    break
                buf += extra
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
