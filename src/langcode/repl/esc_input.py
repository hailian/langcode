"""ESC 中断监听与回合期输入队列：REPLApp 的按键通道职责。

从 repl/app.py 拆出的独立关注面（缺点 21 God class 拆分）：
- agent 回合运行期间以 cbreak + select 轮询 stdin 捕获裸 Esc（转义序列
  状态机判定，防方向键误触）
- 监听期间捕获的普通按键入 _input_queue（按 \\n/\\r 切行、残行缓冲），
  回合结束后由主循环自动依次提交
"""

from __future__ import annotations

import asyncio
import os
import select
import sys

# 孤立 ESC 判定的宽限窗（秒）：转义序列的字节几乎总与 ESC 同读到达（内核
# 一次性上送）；跨读是慢终端/ssh 的极端情况，30ms 足以覆盖读间隔，又不让
# 真实 Esc 中断有可感知延迟
ESC_SEQ_GRACE_S = 0.03


def escape_sequence_complete(seq: bytes) -> bool:
    """以 ESC 开头的字节序列是否已收齐（方向键等常见终端转义序列的最小判定）。

    - ESC [（CSI）：起始符之后出现终结字节（0x40-0x7E）即收齐；期间的参数/
      中间字节（0x20-0x3F）继续等待；越界字节按收齐兜底防残留
    - ESC O（SS3）：共 3 字节
    - 其他：ESC + 1 字节视为收齐
    - 超过 32 字节强制收齐（残流保护）
    """
    if len(seq) >= 32:
        return True
    if len(seq) < 2:
        return False  # 只有孤立 ESC：等待后续字节（宽限窗内没有则按真实 Esc）
    if seq[1] == ord("["):
        for byte in seq[2:]:
            if 0x40 <= byte <= 0x7E:
                return True
            if not (0x20 <= byte <= 0x3F):
                return True  # 越界（异常序列）：按收齐丢弃
        return False
    if seq[1] == ord("O"):
        return len(seq) >= 3
    return True


class EscInputMixin:
    """Esc 中断监听 + 回合期输入队列（状态经 _init_esc_input 装配）。"""

    def _init_esc_input(self) -> None:
        # ESC 中断：agent 回合运行期间监听裸 ESC 键，命中即取消当前任务
        self._esc_interrupt = asyncio.Event()
        self._esc_watcher_task: asyncio.Task[None] | None = None
        # 输入队列：回合期间 Esc 监听捕获的按键入队（仅事件循环线程访问；
        # watcher 即循环线程内协程），按 \n/\r 切行、残行缓冲 _queue_partial。
        # 回合结束后 run_interactive 自动依次 process_input（不等用户回车）
        self._input_queue: list[str] = []
        self._queue_partial: str = ""

    def _esc_watch_enabled(self) -> bool:
        """是否启用裸 ESC 中断监听：仅真实交互会话。

        headless（`-p` 单轮 / CLI workflow 子命令）显式关闭——此前只判
        「未注入 input_fn 且 stdin 是 tty」，从终端跑 `-p` 时两者皆真，
        监听照常挂载：Esc 会取消单轮（与 README「-p 无此能力」的声明相反），
        且执行期间预敲的按键被 watcher 消费后无处排空。
        """
        return not self.headless and self._input_fn is None and sys.stdin.isatty()

    def _esc_stdin_fd(self) -> int | None:
        """ESC 监听读取的 fd；pytest 捕获模式下 stdin 无 fileno，返回 None 跳过。"""
        try:
            return sys.stdin.fileno()
        except (AttributeError, ValueError, OSError):
            return None

    async def _esc_watch(self, task: asyncio.Task[object]) -> None:
        """agent 回合运行期间的裸 ESC 监听器。

        prompt_toolkit 此刻不在读输入，SIGINT 交给 asyncio.run 的信号处理去取消
        主任务，Esc 则完全无感知——这里用 cbreak + select 轮询 stdin 补上 Esc。
        ESC 判定带转义序列状态机：以 ESC 开头的读块按 CSI/SS3 形态判定是否
        收齐（方向键等序列无论与 ESC 同读还是跨读到达都整体丢弃、不误触）；
        孤立 0x1b 经 ESC_SEQ_GRACE_S 宽限窗确认无后续字节才取消回合任务。

        监听期间捕获的普通按键入输入队列（_input_queue，按 \\n/\\r 切行、
        残行缓冲 _queue_partial），回合结束后由主循环依次 process_input，
        不等用户回车；审批挂起时每轮询周期检查 app._approval_pending 并
        让出 stdin fd——审批 ask 线程是唯一读者，watcher 与其双读者抢键
        曾把用户的 y 应答抢入队列导致审批收不到应答。
        """

        try:
            import termios
            import tty
        except ImportError:
            # Windows 等无 termios 平台：Esc 中断不可用，静默降级为不监听
            # （不捕获会让 watcher task 带着未取回的异常悬空，每回合刷
            # "Task exception was never retrieved"）
            self._esc_interrupt.clear()
            return

        if not self._esc_watch_enabled():
            self._esc_interrupt.clear()
            return

        fd = self._esc_stdin_fd()
        if fd is None:
            self._esc_interrupt.clear()
            return
        try:
            old_attr = termios.tcgetattr(fd)
        except termios.error:  # stdin 已被并发修改等边缘情况，放弃监听
            self._esc_interrupt.clear()
            return

        try:
            tty.setcbreak(fd)
        except termios.error:
            # fd 不是真实终端（CI 管道、被劫持的 stdin 等）：无法进 cbreak，放弃监听
            self._esc_interrupt.clear()
            return
        try:
            loop = asyncio.get_running_loop()
            seq = b""  # 以 ESC 开头的跨读累积序列（未收齐时等待后续字节）
            while not task.done():
                # 审批弹层内用户按了 Esc（broker 线程置旗标）：等同中断
                # 当前操作——watcher 侧把回合任务取消（与裸 ESC 同一语义）；
                # 审批线程已自行退出（事件置位），watcher 是唯一读者
                if self._approval_esc_pressed.is_set():
                    self._approval_esc_pressed.clear()
                    self._esc_interrupt.set()
                    task.cancel("审批内 Esc 中断")
                    return
                # 审批挂起：让出 stdin fd（ask 线程独占读取），按键不该被
                # watcher 抢进队列——审批收不到应答，且用户应答进了输入队列
                # 会在回合结束后当成新指令重复执行
                if self._approval_pending.is_set():
                    await asyncio.sleep(0.05)
                    continue
                # select 轮询：有字节才读，避免阻塞事件循环
                readable, _, _ = await loop.run_in_executor(
                    None, lambda: select.select([fd], [], [], 0.05)
                )
                if not readable:
                    continue
                try:
                    data = os.read(fd, 32)
                except BlockingIOError:
                    continue  # select 误报（非阻塞 fd 无数据）：回到轮询
                if not data:
                    return  # EOF（终端关闭）：放弃监听，回合照常运行
                if seq:
                    data = seq + data
                    seq = b""
                if data[0] != 0x1B:
                    # 普通按键块可能混入转义序列（先敲字符再快速按方向键，
                    # 同一读到达）：只把首个 ESC 之前的前缀入队，序列部分
                    # 走下方判定丢弃——旧实现整块入队，"a\x1b[A" 会把 "[A"
                    # 垃圾字符拼进下一轮输入
                    prefix, esc, tail = data.partition(b"\x1b")
                    if prefix:
                        self._enqueue_input(prefix.decode("utf-8", errors="replace"))
                    data = esc + tail
                    if not data:
                        continue
                # data 以 ESC 开头：序列已收齐 → 整体丢弃（不误触中断）
                if escape_sequence_complete(data):
                    continue
                if data != b"\x1b":
                    seq = data  # 未收齐的多段序列（罕见）：继续等待后续字节
                    continue
                # 孤立 ESC：宽限窗内确认无后续字节才中断（跨读的转义序列
                # 后续字节在窗内到达；select 误报读出 EAGAIN 同样按无后续）
                follow_up, _, _ = await loop.run_in_executor(
                    None, lambda: select.select([fd], [], [], ESC_SEQ_GRACE_S)
                )
                follow_data = b""
                if follow_up:
                    try:
                        follow_data = os.read(fd, 32)
                    except BlockingIOError:
                        follow_data = b""
                if follow_data:
                    data += follow_data
                    if escape_sequence_complete(data):
                        continue  # 序列拼齐：整体丢弃
                    seq = data  # 仍未收齐（罕见多段跨读）：继续等待
                    continue
                self._esc_interrupt.set()
                self._approval_interrupt.set()  # 双镜像同步置位：审批 fail-closed
                task.cancel("Esc 中断")
                return
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except OSError:
            pass  # 读 stdin 失败（终端关闭等）：放弃监听，回合照常运行
        finally:
            # 无论哪条路径退出都恢复终端规范模式，避免 REPL 卡在 cbreak
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attr)
            except termios.error:
                pass

    def _esc_note(self, task: asyncio.Task[object] | None) -> str | None:
        """回合被取消后的提示文案：区分 Esc 中断与 Ctrl+C（SIGINT）取消。

        以 _esc_interrupt 事件为准——只有 _esc_watch 命中裸 ESC 才会置位；
        task.cancelling() 是计数器，拿不到 cancel 时传入的消息。
        """
        if task is None or not task.cancelled():
            return None
        if self._esc_interrupt.is_set():
            return "⚠ 已用 Esc 中断当前操作"
        return "⚠ 已中断当前操作（Ctrl+C）"

    def _enqueue_input(self, chunk: str) -> None:
        """按键块入输入队列：按 \\n/\\r 切行、残行缓冲（仅事件循环线程访问）。"""
        self._queue_partial += chunk
        while True:
            idx = None
            for sep in ("\n", "\r"):
                pos = self._queue_partial.find(sep)
                if pos != -1 and (idx is None or pos < idx):
                    idx = pos
            if idx is None:
                return
            line = self._queue_partial[:idx]
            self._queue_partial = self._queue_partial[idx + 1 :]
            if line.strip():
                self._input_queue.append(line)

    def _drain_input_queue(self) -> list[str]:
        """取走队列全部待执行输入（含残行缓冲；清空调用方状态）。

        队列项在回合结束后由主循环依次 process_input；单条 ESC 触发的
        中断路径不会走到这里：中断在读到 ESC 的同一轮发生，队列此时为空。
        """
        items = self._input_queue
        self._input_queue = []
        partial = self._queue_partial
        self._queue_partial = ""
        if partial.strip():
            items = [*items, partial]
        return items

    async def _drain_and_submit_queue(self) -> None:
        """回合结束后依次提交输入队列（含 Esc 中断路径捕获的按键，不等回车）。

        单条提交失败渲染错误后继续提交剩余条目——旧实现在局部列表上
        break：剩余条目既不在队列也不被执行，静默丢弃且无任何提示。
        """
        while True:
            queued_items = self._drain_input_queue()
            if not queued_items:
                return
            for queued in queued_items:
                try:
                    await self.process_input(queued)
                except Exception as exc:  # noqa: BLE001 —— 队列提交失败不击穿主循环
                    self.renderer.error(f"队列指令提交失败: {type(exc).__name__}: {exc}")
                    continue
                if self.request_quit:
                    return
