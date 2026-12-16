"""REPL 应用：装配 配置→模型→工具→runner，处理输入循环与 slash 命令。"""

from __future__ import annotations

import asyncio
import os
import select
import sys
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage
from rich.console import Console

from langcode.config.models import PERMISSION_MODES, langcodeConfig
from langcode.llm.factory import build_model
from langcode.repl.commands import BUILTIN_COMMANDS, SlashCommand, parse_command
from langcode.repl.renderer import Renderer
from langcode.session.store import SessionStore, default_store_path
from langcode.tools.base import ToolContext
from langcode.tools.registry import ToolRegistry, create_default_registry

# rprompt 中各权限模式的显示色（prompt_toolkit ANSI 色名），与 /mode 说明一致
_MODE_PROMPT_STYLES = {
    "plan": "ansicyan",
    "build": "ansigreen",
    "edit": "ansiyellow",
    "yolo": "ansired",
}

# Stop hook 补充轮上限：每轮补充轮结束重新触发 Stop，hook 可多轮续跑
# （持续守护类场景），但不可无限续——防 hook 死循环
MAX_STOP_HOOK_CONTINUES = 3

# task 派发深度上限：allow_subagents=true 的 profile 逐层声明才可再派发，
# 此上限兜底防配置失误的多层嵌套失控（正常任务远达不到）
MAX_SUBAGENT_DEPTH = 3

# 孤立 ESC 判定的宽限窗（秒）：转义序列的字节几乎总与 ESC 同读到达（内核
# 一次性上送）；跨读是慢终端/ssh 的极端情况，30ms 足以覆盖读间隔，又不让
# 真实 Esc 中断有可感知延迟
_ESC_SEQ_GRACE_S = 0.03


def _escape_sequence_complete(seq: bytes) -> bool:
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


class REPLApp:
    """一个应用实例对应一个会话；交互循环与 -p 单轮模式共用。"""

    def __init__(
        self,
        config: langcodeConfig,
        working_dir: Path | None = None,
        console: Console | None = None,
        registry: ToolRegistry | None = None,
        verbose: bool = False,
        thread_id: str | None = None,
        headless: bool = False,
        session_store: SessionStore | None = None,
        config_home_path: Path | None = None,
        config_env: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        # 配置加载来源（/reload 用）：与启动加载同源，嵌入方覆盖时不静默回落全局
        self._config_home_path = config_home_path
        self._config_env = config_env
        self.console = console or Console()
        self.registry = registry or create_default_registry()
        self.working_dir = working_dir or Path.cwd()
        self.ctx = ToolContext(
            working_dir=self.working_dir,
            session_id=thread_id or uuid.uuid4().hex,
            extra={"todo_store": [], "skip_dirs": list(config.search.skip_dirs)},
        )
        # bash 流式输出：长命令（npm install 等）执行期间实时推送输出行，
        # 而非等工具返回一次性显示（完成前完全不可见）
        self.ctx.extra["on_output"] = self._on_tool_output
        self.renderer = Renderer(self.console, verbose=verbose)
        self.verbose = verbose
        self.headless = headless
        self.commands: list[SlashCommand] = list(BUILTIN_COMMANDS)
        self.request_quit = False
        self.history: list[AnyMessage] = []
        self.streamed_last_turn = False
        self._thread_id = thread_id or self.ctx.session_id
        self._runner = None  # 惰性构建：模型缺 key 时把报错留给调用方处理
        self._model = None
        # 会话持久化：元数据与检查点共用同一 SQLite 文件（config 或默认路径）
        meta_path = (
            Path(config.session.store_path) if config.session.store_path else default_store_path()
        )
        self.store = session_store or SessionStore(meta_path)
        self.checkpointer: Any | None = None
        self._db: Any = None  # aiosqlite 连接（_ensure_session 打开；先初始化防早抛错时 finally 访问 AttributeError）
        self._session_ready = False
        self._fresh_session = True
        self._pending_async: Any | None = None  # slash 命令挂起的异步任务（如 /compact）
        # 最近一轮失败原因（-p 模式区分失败类型用）；每轮 process_input 入口重置
        self._last_error: str | None = None
        # 多 agent：发现 agent 类型并接入 task 工具派发
        from langcode.subagent.profile import discover_agents

        agent_errors: list[str] = []
        self.agent_profiles = discover_agents(self.working_dir, errors=agent_errors)
        self._agent_discovery_errors = agent_errors
        self.ctx.extra["subagent_dispatcher"] = self._dispatch_subagent
        self._agent_catalog = [(p.name, p.description) for p in self.agent_profiles.values()]
        # MCP：管理器（连接在 _ensure_session 阶段）
        from langcode.mcp_client import McpManager

        self.mcp = McpManager(config.mcp, self.working_dir)
        # hooks：进程级生命周期钩子
        from langcode.hooks.runner import HookRunner

        self.hooks = HookRunner(config.hooks, self.working_dir)
        self._pending_context: str | None = None  # SessionStart 附加上下文
        # 输入通道：_input_fn 供测试注入；prompt_toolkit 会话仅交互路径惰性构建
        self._input_fn: Callable[[], str] | None = None
        self._prompt_session: Any | None = None
        # ESC 中断：agent 回合运行期间监听裸 ESC 键，命中即取消当前任务
        self._esc_interrupt = asyncio.Event()
        self._esc_watcher_task: asyncio.Task[None] | None = None
        # 审批中断双镜像：threading.Event（broker 线程轮询）+ asyncio.Event
        # （watcher 置位）。Esc 中断置位 threading.Event 后，审批在飞的
        # _ask 轮询循环即返回 deny（fail-closed），不再挂死在 input()。
        self._approval_interrupt = threading.Event()
        # 审批回合代际（单调递增）：审批线程启动时捕获当前值，任一收场路径
        # （Esc watcher 置位 / Ctrl+C 取消 / 审批内 Esc，统一经 _run_turn
        # finally 与 run_interactive finally）bump 后，在飞审批线程下轮
        # 轮询必然看到代际变化即退出。修复「置位与清位落在同一轮询周期」
        # 的 set→clear 竞态（threading.Event 一次性信号被清位吞掉，线程成
        # 僵尸读者继续抢 stdin 吃掉下轮按键）
        self._approval_epoch = 0
        # 代际计数锁：_approval_epoch 被两个线程写（broker 线程的审批内 Esc
        #observer 与事件循环线程的 _run_turn finally），裸 += 是 load-add-
        #store 三步，跨线程可交错导致丢一次 bump（在飞审批线程漏看代际
        #变化）。加锁后 bump 与读取（epoch_provider lambda）同口径安全
        self._approval_epoch_lock = threading.Lock()
        # 审批内 Esc 的跨线程旗标（broker 线程写、事件循环线程消费）：
        # (True, None) 表示审批弹层内用户按了 Esc，_run_turn 轮询到后
        # 取消回合任务（与 _esc_interrupt 复用同一取消语义）
        self._approval_esc_pressed = False
        # 审批挂起标记（事件循环线程写：pending_observer 置位、Esc watcher
        # 读取，两者都在事件循环线程上，50ms 轮询最终一致）：审批期间 Esc
        # watcher 让出 stdin fd，避免与 ask 线程双读者抢键（watcher 曾把
        # 用户的 y 应答抢入队列导致审批收不到）
        self._approval_pending = False
        # 输入队列：回合期间 Esc 监听捕获的按键入队（仅事件循环线程访问；
        # watcher 即循环线程内协程），按 \n/\r 切行、残行缓冲 _queue_partial。
        # 回合结束后 run_interactive 自动依次 process_input（不等用户回车）
        self._input_queue: list[str] = []
        self._queue_partial: str = ""
        # 技能：发现 + skill 工具加载器
        from langcode.skills import discover_skills, load_skill_body

        skill_errors: list[str] = []
        self.skills = discover_skills(self.working_dir, errors=skill_errors)
        self._skill_errors = skill_errors
        self._skill_catalog = [(s.name, s.description) for s in self.skills.values()]

        def _skill_loader(name: str) -> str:
            skill = self.skills.get(name)
            if skill is None:
                return f"错误: 未知技能 {name}（可用: {', '.join(self.skills) or '（无）'}）"
            self.renderer.info(f"已加载技能: {name}")
            return load_skill_body(skill)

        self.ctx.extra["skill_loader"] = _skill_loader
        # 权限：服务 + broker（可由测试/嵌入方注入覆盖）
        from langcode.permission.broker import (
            AllowAllBroker,
            DenyAllBroker,
        )
        from langcode.permission.service import PermissionService

        self.permission_service = PermissionService(
            config=config.permission,
            mode=config.permission.mode,
            # edit 模式判定工作区外写入需确认的路径基准
            working_dir=working_dir,
        )
        if config.permission.mode == "yolo":
            self.approval_broker = AllowAllBroker()
        elif headless:
            self.approval_broker = DenyAllBroker()
        else:
            self.approval_broker = self._make_interactive_broker()

    def _make_interactive_broker(self):
        """构造交互式审批 broker：注入中断事件、回合代际与挂起标记。

        interrupt_event（Esc 中断镜像）在请求开始时即查、审批轮询期间持续查；
        epoch_provider 暴露当前回合代际——审批线程据此识别任何收场路径
        （Esc/Ctrl+C/审批内 Esc）的代际变化而退出，修复 set→clear 竞态；
        pending_observer 由事件循环线程置 _approval_pending，Esc watcher 据此
        让出 stdin fd（避免双读者抢键）。
        """
        from langcode.permission.broker import InteractiveApprovalBroker

        return InteractiveApprovalBroker(
            self.console,
            interrupt_event=self._approval_interrupt,
            pending_observer=self._set_approval_pending,
            epoch_provider=lambda: self._approval_epoch,
            interrupt_observer=self._on_approval_esc,
        )

    def _on_approval_esc(self) -> None:
        """审批弹层内用户按 Esc：语义等同「中断当前操作」。

        在 broker 线程（to_thread）内被调用（非事件循环线程）：只操作
        线程安全原语（threading.Event、int 代际计数）；回合任务取消经
        _approval_esc_pressed 旗标由事件循环侧的 _esc_watch 轮询消费——
        broker 线程无法安全触碰 asyncio 任务。
        """
        self._approval_interrupt.set()
        with self._approval_epoch_lock:
            self._approval_epoch += 1
        self._approval_esc_pressed = True

    def _set_approval_pending(self, pending: bool) -> None:
        """审批挂起标记（在 broker 协程体内、事件循环线程上调用）。"""
        self._approval_pending = pending

    def set_permission_mode(self, mode: str) -> None:
        """切换权限模式，并同步审批 broker 与已构建 runner 的闸门。"""
        if mode not in PERMISSION_MODES:
            raise ValueError(f"未知权限模式: {mode}（可选: {' / '.join(PERMISSION_MODES)}）")
        from langcode.permission.broker import (
            AllowAllBroker,
            DenyAllBroker,
        )

        old = self.permission_service.mode
        self.config.permission.mode = mode
        self.permission_service.mode = mode
        if mode == "yolo":
            self.approval_broker = AllowAllBroker()
        elif self.headless:
            self.approval_broker = DenyAllBroker()
        else:
            self.approval_broker = self._make_interactive_broker()
        if self._runner is not None:
            self._runner.set_broker(self.approval_broker)
        # 切换提示显式告知会话级「总是允许」规则的去向：切到 plan 时规则不再参与
        # 判定（plan 只读闸门在第 2 步直接 DENY 非只读工具），其它模式切换规则延续生效
        entries = self.permission_service.session_rules.list_entries()
        if entries:
            if mode == "plan":
                self.renderer.info(
                    f"权限模式: {old} → {mode}；{len(entries)} 条会话内「总是允许」规则在 plan 下不再生效（切回可恢复）"
                )
            else:
                self.renderer.info(
                    f"权限模式: {old} → {mode}；{len(entries)} 条会话内「总是允许」规则继续生效（/permissions 查看）"
                )
        else:
            self.renderer.info(f"权限模式: {old} → {mode}")

    def cycle_permission_mode(self) -> str:
        """Shift+Tab 入口：按 PERMISSION_MODES 顺序切到下一个权限模式。"""
        order = PERMISSION_MODES
        nxt = order[(order.index(self.permission_service.mode) + 1) % len(order)]
        self.set_permission_mode(nxt)
        return nxt

    def _mode_rprompt(self) -> Any:
        """rprompt 回调：返回当前权限模式的带色文本，键绑定切换后随重绘即时更新。

        定宽渲染：「 模式 」+ 模式名 ljust(5)。四种模式渲染宽度恒等——模式名
        变短（build→edit）时 prompt_toolkit 重绘不再留旧字符残留（旧实现直接
        渲染模式名，4/5/4/4 列不等宽，短名重绘后残留长名的尾字符）。
        """
        from prompt_toolkit.formatted_text import FormattedText

        mode = self.permission_service.mode
        return FormattedText(
            [("bold " + _MODE_PROMPT_STYLES.get(mode, "ansiwhite"), " 模式 " + mode.ljust(5))]
        )

    def _ensure_prompt_session(self) -> Any:
        """惰性构建 prompt_toolkit 会话：Shift+Tab 键绑定 + 右侧模式标签。"""
        if self._prompt_session is None:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.key_binding import KeyBindings
            from prompt_toolkit.keys import Keys

            kb = KeyBindings()

            @kb.add(Keys.BackTab)  # Shift+Tab（终端发送 ESC[Z）
            def _cycle_mode(event) -> None:
                self.cycle_permission_mode()
                event.app.invalidate()  # 强制重绘，右侧模式标签立即刷新且缓冲区保留

            self._prompt_session = PromptSession(key_bindings=kb, rprompt=self._mode_rprompt)
        return self._prompt_session

    async def _read_input(self) -> str:
        """读一行输入：测试注入 _input_fn 优先，否则走 prompt_toolkit（Ctrl+C/Ctrl+D 异常契约与 input() 一致）。"""
        if self._input_fn is not None:
            return self._input_fn()
        from prompt_toolkit.formatted_text import FormattedText

        # 提示符文案沿用原 rich 版（粗体绿 human >）；用 FormattedText 避免 HTML 转义问题。
        # REPL 已在 asyncio 事件循环内，必须用 prompt_async（同步 prompt 会自建事件循环而冲突）。
        message = FormattedText([("bold ansigreen", "human > ")])
        return await self._ensure_prompt_session().prompt_async(message)

    # ---- ESC 中断 ----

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
        孤立 0x1b 经 _ESC_SEQ_GRACE_S 宽限窗确认无后续字节才取消回合任务。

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
                if self._approval_esc_pressed:
                    self._approval_esc_pressed = False
                    self._esc_interrupt.set()
                    task.cancel("审批内 Esc 中断")
                    return
                # 审批挂起：让出 stdin fd（ask 线程独占读取），按键不该被
                # watcher 抢进队列——审批收不到应答，且用户应答进了输入队列
                # 会在回合结束后当成新指令重复执行
                if self._approval_pending:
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
                if _escape_sequence_complete(data):
                    continue
                if data != b"\x1b":
                    seq = data  # 未收齐的多段序列（罕见）：继续等待后续字节
                    continue
                # 孤立 ESC：宽限窗内确认无后续字节才中断（跨读的转义序列
                # 后续字节在窗内到达；select 误报读出 EAGAIN 同样按无后续）
                follow_up, _, _ = await loop.run_in_executor(
                    None, lambda: select.select([fd], [], [], _ESC_SEQ_GRACE_S)
                )
                follow_data = b""
                if follow_up:
                    try:
                        follow_data = os.read(fd, 32)
                    except BlockingIOError:
                        follow_data = b""
                if follow_data:
                    data += follow_data
                    if _escape_sequence_complete(data):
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

    # ---- 会话生命周期 ----

    async def _ensure_session(self) -> None:
        """打开 checkpointer 连接并登记会话元数据（幂等）。"""
        if self._session_ready:
            return
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        db_path = (
            Path(self.config.session.store_path)
            if self.config.session.store_path
            else default_store_path()
        )
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(db_path)
        self.checkpointer = AsyncSqliteSaver(self._db)
        await self.checkpointer.setup()
        self._db = getattr(self.checkpointer, "conn", self._db)
        # 会话元数据统一走 SessionStore 异步门面（aget/acreate_session）：
        # 同步 sqlite 不直接出现在事件循环热路径
        exists = await self.store.aget(self.ctx.session_id)
        if exists is None:
            await self.store.acreate_session(
                self.ctx.session_id,
                "新会话",
                str(self.working_dir),
                self.config.provider.model,
            )
            self._fresh_session = True
        source = "resume" if not self._fresh_session else "startup"
        # agent / skill 目录发现时跳过的坏文件，会话就绪时给出可读提示（而非静默丢弃）
        for error in self._agent_discovery_errors:
            self.renderer.info(f"子代理定义被跳过: {error}")
        for error in self._skill_errors:
            self.renderer.info(f"技能定义被跳过: {error}")
        if self.hooks.is_enabled():
            outcome = await self.hooks.run_event(
                "SessionStart", {"source": source, "session_id": self.ctx.session_id}
            )
            self._log_hook_failures(outcome)
            if outcome.additional_context:
                self._pending_context = "\n\n".join(outcome.additional_context)
        # MCP 连接与工具注册（失败 server 降级为状态提示，不中断会话）
        if self.mcp.config.enabled and self.mcp.available():
            statuses = await self.mcp.connect()
            for status in statuses:
                if status.error and status.error != "已禁用":
                    self.renderer.info(f"MCP {status.name} 连接失败: {status.error}")
            self._register_mcp_tools()
        self._session_ready = True

    def _register_mcp_tools(self) -> None:
        """把 MCP 工具桥接为 ToolSpec 注册（mcp__<server>__<tool> 命名）。

        MCP 工具的副作用对本地不可知，元数据按保守上限声明：非并发安全、
        SYSTEM 副作用范围（edit 模式下仍需确认）；调用超时用 server 级
        `tool_timeout_ms` 配置。
        """
        import pydantic

        from langcode.mcp_client import json_schema_to_model
        from langcode.tools.base import EmptyArgs, RiskLevel, SideEffectScope, ToolSpec

        for server, tool in self.mcp.all_tools():
            spec_name = f"mcp__{server}__{tool.name}"
            if self.registry.get(spec_name) is not None:
                continue
            server_cfg = self.mcp.config.servers.get(server)
            tool_timeout_ms = server_cfg.tool_timeout_ms if server_cfg is not None else 120_000
            # server 级 read_only 声明：只读 server 的工具收窄声明
            # （build 模式免确认、plan 模式可用）；未声明的仍按保守上限
            server_read_only = bool(server_cfg.read_only) if server_cfg is not None else False
            args_schema = getattr(tool, "args_schema", None)
            if isinstance(args_schema, dict):
                args_schema = json_schema_to_model(spec_name, args_schema)
            elif args_schema is None or not (
                isinstance(args_schema, type) and issubclass(args_schema, pydantic.BaseModel)
            ):
                args_schema = pydantic.create_model(f"{spec_name}_Args", __base__=EmptyArgs)

            def _make_handler(t):
                async def _handler(args: dict, ctx: ToolContext) -> str:
                    result = await t.ainvoke(args)
                    return str(result)

                return _handler

            self.registry.register(
                ToolSpec(
                    name=spec_name,
                    description=f"[MCP:{server}] {getattr(tool, 'description', '') or tool.name}",
                    handler=_make_handler(tool),
                    args_model=args_schema,
                    read_only=server_read_only,
                    concurrent_safe=False,
                    risk_level=RiskLevel.LOW if server_read_only else RiskLevel.MEDIUM,
                    side_effect_scope=(
                        SideEffectScope.NONE if server_read_only else SideEffectScope.SYSTEM
                    ),
                    timeout_ms=tool_timeout_ms,
                )
            )

    def _compose_session_title(self, prompt: str) -> str:
        """从首个 prompt 生成会话标题：跳过无意义短行、按词边界截断。

        此前固定取首行前 40 字——多行输入的礼貌性短应答（「好的」「继续」）
        会占掉标题，正文任务行丢失；英文长句在 40 字符处硬切断词。
        现在：首行过短（<8 字符）且后续有更长行时改用最长行；截断优先在
        空格/词边界断开（中文无空格则按字符截断）。
        """
        lines = [line.strip() for line in prompt.splitlines() if line.strip()]
        if not lines:
            return "新会话"
        first = lines[0]
        chosen = first
        if len(first) < 8:
            # 首行是短应答：找后续最实质的行（含长英文句或较长中文行）
            for line in lines[1:]:
                if len(line) > len(chosen):
                    chosen = line
        if len(chosen) <= 40:
            return chosen
        cut = chosen[:40]
        # 词边界截断：40 字符内最后一个空格处断开（中文无空格自然按字符）
        space = cut.rfind(" ")
        if space > 20:  # 前段太短（<20 字符）时不截断，宁可断词
            cut = cut[:space]
        return cut.rstrip() + "…"

    async def _maybe_title_session(self, prompt: str) -> None:
        """首个用户输入作为会话标题（截断 40 字符）。走异步门面。"""
        if (
            self._fresh_session
            and await self.store.aget(self.ctx.session_id) is not None
        ):
            title = self._compose_session_title(prompt)
            await self.store.atouch(self.ctx.session_id, title)
            self._fresh_session = False

    async def aclose(self) -> None:
        """释放 checkpointer 连接（aiosqlite 有后台线程，必须显式关闭）。"""
        if self.checkpointer is not None:
            db = getattr(self.checkpointer, "conn", None) or self._db
            try:
                if db is not None:
                    await db.close()
            except Exception:  # noqa: BLE001 —— 退出清理尽力而为
                pass
            self.checkpointer = None
            self._db = None
        await self.mcp.aclose()
        self.store.close()

    async def reload_config(self) -> bool:
        """/reload：重读配置文件并应用变化项（不动会话上下文与会话规则）。

        配置在启动时加载一次，运行中修改 config.json/.env 不生效。
        现在重读分层配置并对比应用：模型端点/权限模式/压缩阈值等运行时
        生效项即时刷新；会话内「总是允许」规则、todo 清单、会话消息均
        不受影响。应用失败（如 JSON 损坏）保持旧配置并提示。
        """
        from langcode.config.loader import load_config

        try:
            # 与启动加载同源：透传嵌入方覆盖的用户级配置路径与环境变量
            # （此前漏传——嵌入方自定义配置来源时 /reload 静默读全局）
            fresh = load_config(
                cwd=self.working_dir,
                home_config=self._config_home_path,
                env=self._config_env,
            )
        except ValueError as exc:
            self.renderer.error(f"配置重载失败，保持旧配置: {exc}")
            return False
        old = self.config
        # provider：模型端点/名称变化需重建模型
        provider_changed = (
            fresh.provider.model != old.provider.model
            or fresh.provider.base_url != old.provider.base_url
            or fresh.provider.mock != old.provider.mock
        )
        # 权限：模式/规则变化即时生效（会话规则不动）
        perm_changed = (
            fresh.permission.mode != old.permission.mode
            or fresh.permission.allow != old.permission.allow
            or fresh.permission.ask != old.permission.ask
            or fresh.permission.deny != old.permission.deny
            or fresh.permission.critical_bash_patterns != old.permission.critical_bash_patterns
        )
        compact_changed = fresh.compaction.model_dump() != old.compaction.model_dump()
        if not (provider_changed or perm_changed or compact_changed):
            self.renderer.info("配置无变化")
            return True
        self.config = fresh
        runner_was_built = self._runner is not None
        if perm_changed:
            old_mode = self.permission_service.mode
            from langcode.permission.service import PermissionService

            self.permission_service = PermissionService(
                config=fresh.permission, mode=fresh.permission.mode, session_rules=self.permission_service.session_rules,
                working_dir=self.working_dir,
            )
            # broker 随模式变化（yolo/headless 的 broker 选择）
            self.set_permission_mode(fresh.permission.mode)
            self.renderer.info(f"权限配置已重载（模式 {old_mode} → {fresh.permission.mode}，会话规则保留）")
        if compact_changed:
            self.renderer.info("压缩配置已重载（下轮 call_model 生效）")
        if provider_changed:
            self.renderer.info(f"模型配置已重载: {fresh.provider.model}（下轮对话生效）")
        if runner_was_built:
            # 任何生效项变化都作废已构建的 runner：旧 runner 在构建期捕获了
            # 模型、压缩配置与权限服务（PermissionGate 持服务对象引用），
            # 原地替换 self._model / self.permission_service 对旧 runner 无效——
            # 此前仅置 _model=None，已构建的 runner 继续用旧模型/旧服务判定，
            # 而 UI 提示「已生效」。置 None 让下一轮经 runner property 重建：
            # 新模型、新压缩配置、新权限服务（会话规则已随 session_rules 迁入新服务保留）
            self._runner = None
            self._model = None
        return True

    async def new_session(self) -> str:
        """开新会话：换 thread、清上下文、登记元数据（异步门面，不阻塞事件循环）。"""
        session_id = uuid.uuid4().hex
        self._thread_id = session_id
        self.ctx.session_id = session_id
        self.history = []
        self._fresh_session = True
        # 会话级状态随换会话作废：已读快照（编辑需重新 read_file）与
        # todo 清单（todo.py 声称「换会话即清空」，此前实际残留）
        self.ctx.extra.pop("read_state", None)
        self.ctx.extra["todo_store"] = []
        if self._runner is not None:
            self._runner.switch_thread(session_id)
            self._runner.last_values = {}
        await self.store.acreate_session(
            session_id, "新会话", str(self.working_dir), self.config.provider.model
        )
        return session_id

    async def resume_session(self, session_id: str) -> bool:
        """切换到既有会话（checkpointer 按 thread 恢复消息）。异步门面。"""
        record = await self.store.aget(session_id) or await self.store.afind(session_id)
        if record is None:
            return False
        self._thread_id = record.id
        self.ctx.session_id = record.id
        self.history = []  # 历史由 checkpointer 提供
        self._fresh_session = False
        self.ctx.extra.pop("read_state", None)  # 已读快照不跨会话残留
        self.ctx.extra["todo_store"] = []  # todo 清单同样不跨会话（与 todo.py 声明一致）
        if self._runner is not None:
            self._runner.switch_thread(record.id)
            self._runner.last_values = {}
        return True

    async def delete_session_async(self, id_prefix: str) -> bool:
        """删除会话：检查点数据与元数据一并清理，避免孤儿 thread。

        删除当前会话时自动开启新会话。
        """
        record = await self.store.aget(id_prefix) or await self.store.afind(id_prefix)
        if record is None:
            self.renderer.info(f"未找到会话（前缀不唯一或不存在）: {id_prefix}")
            return False
        # 优先复用已打开的 saver 连接（避免双连接 SQLite 锁）；REPL 未建库时走独立清理
        saver = self.checkpointer
        if saver is not None and hasattr(saver, "adelete_thread"):
            try:
                await saver.adelete_thread(record.id)
            except Exception as exc:  # noqa: BLE001 —— 检查点清理失败不阻断元数据删除
                self.renderer.info(f"检查点数据清理失败（元数据仍会删除）: {exc}")
        else:
            from langcode.session.store import delete_thread_data

            db_path = (
                Path(self.config.session.store_path)
                if self.config.session.store_path
                else default_store_path()
            )
            try:
                await delete_thread_data(db_path, record.id)
            except Exception as exc:  # noqa: BLE001
                self.renderer.info(f"检查点数据清理失败（元数据仍会删除）: {exc}")
        await self.store.adelete(record.id)
        self.renderer.info(f"已删除会话 {record.id[:8]}: {record.title}")
        if record.id == self.ctx.session_id:
            await self.new_session()
            self.renderer.info("删除的是当前会话，已自动开启新会话")
        return True

    @property
    def runner(self):
        if self._runner is None:
            self._model = build_model(self.config, cwd=self.working_dir)
            from langcode.agent.runner import AgentRunner

            self._runner = AgentRunner(
                self._model,
                self.registry,
                self.ctx,
                thread_id=self._thread_id,
                permission_service=self.permission_service,
                approval_broker=self.approval_broker,
                checkpointer=self.checkpointer,
                compaction_config=self.config.compaction,
                compaction_model=self._build_compaction_model(),
                agent_catalog=self._agent_catalog,
                skill_catalog=self._skill_catalog,
                pre_tool_hook=self._pre_tool_hook,
                post_tool_hook=self._post_tool_hook,
                on_compaction=self._on_compaction,
            )
        return self._runner

    def _build_compaction_model(self):
        """压缩摘要模型：配置了 compaction.model 时用独立（可更便宜的）模型，否则随主模型。"""
        model_name = self.config.compaction.model
        if not model_name:
            return None
        # 只浅拷贝变更的子模型（provider），不深拷贝整个 langcodeConfig：
        # build_model 只读 provider 字段，整树深拷贝是为改一个字段付全量开销
        sub_provider = self.config.provider.model_copy(update={"model": model_name})
        sub_config = self.config.model_copy(update={"provider": sub_provider})
        return build_model(sub_config, cwd=self.working_dir)

    def _log_hook_failures(self, outcome) -> None:
        for failure in getattr(outcome, "failures", []):
            self.renderer.info(f"hook 失败: {failure}")

    async def _pre_tool_hook(self, tool_name: str, args: dict[str, Any]):
        """PreToolUse hook：阻断返回 ToolOutcome，放行返回 None。"""
        if not self.hooks.is_enabled():
            return None
        from langcode.tools.base import ToolOutcome

        outcome = await self.hooks.run_event("PreToolUse", {"tool_name": tool_name, "args": args})
        self._log_hook_failures(outcome)
        if outcome.blocked:
            return ToolOutcome(
                ok=False, output=f"PreToolUse hook 阻断 {tool_name}: {outcome.reason}"
            )
        return None

    async def _post_tool_hook(
        self, tool_name: str, args: dict[str, Any], output: str
    ) -> str | None:
        """PostToolUse hook：返回附加上下文（回灌模型），无则 None。"""
        if not self.hooks.is_enabled():
            return None
        outcome = await self.hooks.run_event(
            "PostToolUse", {"tool_name": tool_name, "args": args, "output": output[:2000]}
        )
        self._log_hook_failures(outcome)
        return "\n".join(outcome.additional_context) or None

    async def _dispatch_subagent(
        self, prompt: str, profile_name: str, parent_ctx: ToolContext
    ) -> str:
        """task 工具的派发入口：按 profile 构建子代理并跑到完成。

        派发深度在此检查（而非 SubagentRunner）：每层 ctx 记录 subagent_depth，
        allow_subagents=true 的 profile 逐层声明才可能继续派发，深度上限兜底
        防配置失误导致的多层嵌套失控。
        """
        from langcode.subagent.runner import SubagentRunner

        if int(parent_ctx.extra.get("subagent_depth", 0)) >= MAX_SUBAGENT_DEPTH:
            return (
                f"错误: 子代理派发深度已达上限（{MAX_SUBAGENT_DEPTH}），"
                "停止继续派发；请在当前层完成任务后返回结论"
            )
        profile = self.agent_profiles.get(profile_name)
        if profile is None:
            return f"错误: 未知子代理类型 {profile_name}（可用: {', '.join(self.agent_profiles)}）"
        runner = SubagentRunner(
            config=self.config,
            registry=self.registry,
            approval_broker=self.approval_broker,
            parent_mode=self.permission_service.mode,
            checkpointer=self.checkpointer,
            compaction_config=self.config.compaction,
            event_forwarder=self._forward_subagent_event,
            cleanup_error_notifier=self._notify_checkpoint_cleanup_failure,
            # 注入父会话活动权限服务：会话级「总是允许」与子代理双向互通
            permission_service=self.permission_service,
            # allow_subagents=true 的子代理用同一入口再派发（防递归由
            # profile 显式声明 + 深度上限两层兜底）
            dispatcher=self._dispatch_subagent,
        )
        return await runner.run(profile, prompt, parent_ctx)

    async def _notify_checkpoint_cleanup_failure(self, message: str) -> None:
        """子代理检查点清理失败的 UI 通道（清理失败不影响结果，但不可静默）。"""
        self.renderer.info(message)

    async def _forward_subagent_event(
        self, agent_name: str, kind: str, payload: dict[str, Any]
    ) -> None:
        """子代理工具事件镜像到父会话 UI（名称加前缀区分）。"""
        if kind == "tool_call":
            self.renderer.on_tool_call(f"{agent_name}·{payload['name']}", payload)
        else:
            self.renderer.on_tool_result(f"{agent_name}·{payload['name']}", payload)

    def _on_tool_output(self, line: str) -> None:
        """bash 流式输出行渲染：执行期间实时显示（暗色，不带工具卡片前缀）。

        同步渲染即可——回调在图节点的事件循环内被 await 调用，rich 打印
        对短行不会阻塞；每行自成一个 print，保持滚动历史。
        """
        # 样式走 style 参数而非 markup 标签：markup=False 用于防 bash 输出中的
        # `[` 触发标签解析，若再拼 f"[dim]…[/dim]" 标签会原样打印成字面文本。
        self.console.print(line, style="dim", markup=False, highlight=False)

    async def _on_compaction(self, message: str) -> None:
        """auto compact 摘要生成前的 UI 提示：压缩是一次可能很慢的 LLM 请求，
        静默等待会让用户以为卡死。"""
        self.renderer.info(message)

    # ---- workflow ----

    async def run_workflow(
        self, name_or_path: str, inputs: dict[str, str], model_factory: Any | None = None
    ):
        """按名称（发现目录）或路径运行 workflow；model_factory 可注入（测试/嵌入）。"""
        from langcode.workflow.engine import WorkflowEngine
        from langcode.workflow.loader import discover_workflows, load_workflow

        path = Path(name_or_path)
        if path.is_file():
            wf = load_workflow(path)
        else:
            found = discover_workflows(self.working_dir)
            if name_or_path not in found:
                available = ", ".join(found) or "（无）"
                raise ValueError(f"未找到 workflow: {name_or_path}（可用: {available}）")
            wf = load_workflow(found[name_or_path])
        engine = WorkflowEngine(
            config=self.config,
            registry=self.registry,
            profiles=self.agent_profiles,
            working_dir=self.working_dir,
            approval_broker=self.approval_broker,
            parent_mode=self.permission_service.mode,
            on_step_event=self._render_step_event,
            model_factory=model_factory,
            permission_service=self.permission_service,
        )
        return await engine.run(wf, inputs, self.ctx)

    async def _render_step_event(self, kind: str, payload: dict[str, Any]) -> None:
        """workflow 步骤事件渲染。"""
        from rich.rule import Rule

        if kind == "step_start":
            self.console.print(
                Rule(
                    f"[bold magenta]workflow 步骤: {payload['step']}[/bold magenta]（{payload['type']}）"
                )
            )
        elif kind == "step_done":
            output = str(payload.get("output", ""))
            preview = output[:400] + ("…" if len(output) > 400 else "")
            self.console.print(f"[dim]步骤 {payload['step']} 完成:\n{preview}[/dim]")
        elif kind == "step_skip":
            self.renderer.info(f"跳过步骤 {payload['step']}: {payload['reason']}")
        elif kind == "step_retry":
            self.renderer.info(
                f"步骤 {payload['step']} 第 {payload['attempt']}/{payload['max']} 次重试: {payload['error']}"
            )
        elif kind == "step_error":
            self.renderer.error(str(payload.get("message", "")))
        elif kind == "artifact":
            self.renderer.info(f"产出文件: {payload['path']}")

    async def compact_now(self) -> bool:
        """手动 /compact：摘要替换旧消息（checkpointer 时经 aupdate_state 持久化）。"""
        from langchain_core.messages import RemoveMessage

        from langcode.agent.compaction import (
            chunk_budget_tokens,
            split_for_compaction,
            summarize_messages_chunked,
        )

        config = self.config.compaction
        # 手动压缩不设阈值：直接对当前状态全量执行
        messages = list(self.runner.last_values.get("messages", self.history))
        if self.checkpointer is not None:
            snapshot = await self.runner.graph.aget_state(self.runner.config)
            messages = list(snapshot.values.get("messages", []))
        if len(messages) <= config.keep_recent_messages:
            self.renderer.info("上下文不足，无需压缩")
            return False
        # 与 auto compact 同口径：优先用配置的独立摘要模型（生产可配更便宜的
        # 模型），未配置时随主模型——旧实现手动压缩直接用主模型，配置了
        # compaction.model 的用户手动压缩照样烧主模型，两种压缩两套口径
        model = self._build_compaction_model()
        if model is None:
            model = self._model or build_model(self.config, cwd=self.working_dir)
        # 手动压缩跳过阈值判断：直接摘要替换（大上下文同样走分块摘要，防请求超窗）
        old, recent = split_for_compaction(messages, config.keep_recent_messages)
        if not old:
            self.renderer.info("上下文不足，无需压缩")
            return False
        self.renderer.info(f"压缩中：{len(old)} 条旧消息生成摘要…")
        summary = await summarize_messages_chunked(
            model,
            old,
            # 与 auto compact 同口径：块预算以摘要模型窗口为上限（主窗口 1M
            # 而摘要模型窗口小时，按主窗口推导会把摘要请求自身撑爆）
            chunk_budget_tokens=chunk_budget_tokens(config),
            # 与 auto compact 同口径：非 OpenAI tokenizer 的分块预算要按
            # estimate_scale 校准，否则手动压缩的每块转写比自动压缩的更
            # 容易撑爆真实窗口
            scale=config.estimate_scale,
        )

        delta_messages = [*[RemoveMessage(id=m.id) for m in old if m.id], summary]
        if self.checkpointer is not None:
            await self.runner.graph.aupdate_state(self.runner.config, {"messages": delta_messages})
            self.history = []
        else:
            self.history = [summary, *recent]
            self.runner.last_values = {"messages": self.history}
        # 旧消息已被真删，计数器里按消息 id 缓存的估算全部失效——不重建
        # 的话累计估算停在虚高处，之后每轮误触发 auto compact（与 auto
        # 路径压缩后的重建同口径）
        self.runner.rebuild_token_counter()
        self.renderer.info(f"已压缩：保留最近 {len(recent)} 条消息")
        return True

    # ---- 输入处理 ----

    _IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
    # 标准 MIME：.jpg 的正确类型是 image/jpeg（image/jpg 非标准，
    # 主流模型 API 会拒绝）；未列扩展名回退 image/{ext}
    _IMAGE_MIME = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }

    # 图片输入 base64 编码前字节上限：全量读入并编码会把整张图塞进上下文
    # 才由上游报错，撑爆窗口前没有拦截点（参考 read_file 的 10MB 防线）
    MAX_IMAGE_BYTES = 10 * 1024 * 1024

    async def _image_content(self, user_text: str) -> list[dict] | None:
        """用户输入指向图片文件时构造多模态内容块（text + image_url data URL）。

        模型不支持多模态时由上游报错（fail loud 而非静默丢图）。
        超过 MAX_IMAGE_BYTES 的图片拒绝：base64 后约放大 33%，在入参侧
        拦截并引导改用文件描述/裁剪后的小图，而非等上下文爆炸。
        文件 stat + 读字节是同步 I/O：放 to_thread，避免接近 10MB 上限的
        大图读取阻塞事件循环（与 fs 工具、grep 的 to_thread 口径一致）。
        """
        candidate = Path(user_text.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = self.working_dir / candidate
        try:
            is_file = candidate.is_file()
        except (OSError, ValueError):
            # 超长输入（单段 >255 字节）等 stat 失败：ENAMETOOLONG 不在
            # pathlib 的忽略表、会从 is_file 逃逸——按非图片路径处理
            return None
        if not is_file or candidate.suffix.lower() not in self._IMAGE_EXTS:
            return None
        try:
            size, data = await asyncio.to_thread(self._read_image_bytes, candidate)
        except OSError:
            return None
        if size > self.MAX_IMAGE_BYTES:
            self.renderer.info(
                f"图片过大（{size} 字节 > {self.MAX_IMAGE_BYTES} 上限），拒绝整图输入：{candidate}。"
                "可用 bash 裁剪（如 imagemagick/ffmpeg）后指向小图，或直接文字描述内容"
            )
            return None
        import base64

        encoded = base64.b64encode(data).decode("ascii")
        suffix = candidate.suffix.lower()
        mime = self._IMAGE_MIME.get(suffix, f"image/{suffix[1:]}")
        return [
            {"type": "text", "text": f"用户附上了图片 {candidate}，请分析其中的内容。"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ]

    def _read_image_bytes(self, candidate: Path) -> tuple[int, bytes]:
        """同步读图片字节（供 to_thread 调用）：返回 (大小, 数据)。

        stat 预检在读取之前：超限文件不发起读取——旧实现先 read_bytes
        全量进内存、调用方再按 stat.st_size 判超限，GB 级图片先撑内存
        才被拒。读取后按实际字节数返回（调用方复查）：stat 与 read 之间
        文件变大时超限数据不漏网（TOCTOU）。
        """
        size = candidate.stat().st_size
        if size > self.MAX_IMAGE_BYTES:
            return size, b""
        data = candidate.read_bytes()
        return len(data), data

    async def clear_history(self) -> None:
        """清空对话上下文（todo 清单保留）。

        checkpointer 存在时必须同步清掉持久化状态，否则下一轮消息仍会
        从检查点恢复，/clear 形同虚设（REPL 默认启用 checkpointer）。
        注意：不能用 aupdate_state+RemoveMessage 清成空列表——langgraph 会
        在空状态上重估条件边（should_continue 取 messages[-1] 越界）；
        直接删除整个 thread 的检查点数据，下一轮从全新状态开始。
        """
        self.history = []
        if self._runner is not None:
            self._runner.last_values = {}
        if self.checkpointer is not None:
            if hasattr(self.checkpointer, "adelete_thread"):
                await self.checkpointer.adelete_thread(self._thread_id)
            else:
                # 旧版 langgraph-checkpoint-sqlite 无 adelete_thread：按同一 db
                # 路径开独立连接删检查点数据，而非静默不清持久状态
                db_path = (
                    Path(self.config.session.store_path)
                    if self.config.session.store_path
                    else default_store_path()
                )
                from langcode.session.store import delete_thread_data

                await delete_thread_data(db_path, self._thread_id)

    def handle_command(self, text: str) -> bool:
        """执行 slash 命令；返回 False 表示命令未识别。"""
        parsed = parse_command(text)
        if parsed is None:
            return False
        name, args = parsed
        for cmd in self.commands:
            if cmd.name == name:
                cmd.handler(self, args)
                return True
        self.renderer.info(f"未知命令 /{name}，/help 查看可用命令")
        return True

    def build_callbacks(self):
        from langcode.agent.runner import AgentCallbacks

        renderer = self.renderer

        def on_token(text: str) -> None:
            renderer.on_token(text)

        def on_tool_call(name: str, payload: dict[str, Any]) -> None:
            renderer.on_tool_call(name, payload)

        def on_tool_result(name: str, payload: dict[str, Any]) -> None:
            renderer.on_tool_result(name, payload)

        return AgentCallbacks(
            on_token=on_token,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
        )

    async def _run_turn(self, coro: Any) -> Any:
        """把一轮 agent 执行包成 task 并挂 ESC 监听协程，统一处理两种取消来源。

        - Esc（``_esc_interrupt`` 置位）：watcher 已取消回合任务，提示后返回
          None（本轮放弃，REPL 照常继续）。
        - 外层取消（SIGINT → asyncio.run 取消主任务）：``await run_task`` 处被
          打断，但回合任务本身并未被取消——若只捕获不处理，回合变孤儿继续
          流式输出/写检查点，与下一轮输入并发操作同一 runner。这里显式取消
          并等待其收场（bash 按进程组回收、检查点写入），随后向上重抛，由
          主循环按「连续两次 Ctrl+C 强退」计数。
        """
        run_task = asyncio.create_task(coro)
        self._esc_watcher_task = asyncio.create_task(self._esc_watch(run_task))
        try:
            return await run_task
        except asyncio.CancelledError:
            self.streamed_last_turn = self.renderer.end_stream()
            if self._esc_interrupt.is_set():
                self.renderer.info(self._esc_note(run_task) or "⚠ 已中断当前操作")
                return None
            if not run_task.done():
                run_task.cancel()
            try:
                await run_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001 —— 收场异常也要让取消语义继续向上传播
                self.renderer.error(f"回合收场异常: {type(exc).__name__}: {exc}")
            raise
        finally:
            # 回合代际 bump：任何收场路径（Esc 置位 / Ctrl+C 取消 / 审批内
            # Esc）都在此留下痕迹——在飞审批线程的下轮轮询必然看到代际
            # 变化而退出，与 threading.Event 的清位时序无关（修复
            # set→clear 竞态：置位与 finally 清位落在同一轮询周期时线程
            # 永远看不到置位，成为继续抢 stdin 的僵尸读者）。同步复位
            # 事件与 asyncio 镜像；监听器 cancel+await 确保终端规范模式
            # 恢复（TCSADRAIN）先于下一轮 prompt_toolkit 的 raw 模式设置，
            # 避免两者竞争导致行编辑错乱
            with self._approval_epoch_lock:
                self._approval_epoch += 1
            self._esc_interrupt.clear()
            self._approval_interrupt.clear()
            # 审批内 Esc 旗标必须在此复位：旗标由 broker 线程写、只有
            # _esc_watch 消费；若回合在 watcher 首次轮询前结束（如回合
            # 无审批立即完成），旗标残留会让下一轮 watcher 立刻误判
            # 「审批内 Esc」而中断——任务自我中断的根因
            self._approval_esc_pressed = False
            watcher, self._esc_watcher_task = self._esc_watcher_task, None
            if watcher is not None:
                watcher.cancel()
                try:
                    await watcher
                except (asyncio.CancelledError, Exception):  # noqa: BLE001 —— 监听器收场尽力而为
                    pass

    async def _render_context_usage(self) -> None:
        """回合成功后渲染上下文使用量：dim 行「上下文已使用 X / Y tokens」。

        X 取回合末消息 token 估算（与 IncrementalTokenCounter/count_message_tokens
        同口径——系统提示词不在消息列表内不计入，与 auto compact 触发口径一致）；
        Y=config.compaction.context_window_tokens（默认 1M）。消息扫描是
        字符级 CJK 分类，放 to_thread 避免阻塞事件循环。失败静默（纯展示
        信息，不影响回合结果）。headless（-p）不打印——stdout 是机器可
        解析输出契约，展示行属交互 UI 杂讯。
        """
        if self.headless:
            return
        from langcode.agent.compaction import count_message_tokens

        try:
            messages = self.runner.last_values.get("messages", [])
            used = await asyncio.to_thread(
                count_message_tokens, list(messages), self.config.compaction.estimate_scale
            )
        except Exception:  # noqa: BLE001 —— 展示信息失败不阻断回合
            return
        window = self.config.compaction.context_window_tokens
        self.renderer.info(f"上下文已使用 {used} / {window} tokens")

    async def process_input(self, user_text: str) -> AIMessage | None:
        """处理一条用户输入（命令或对话），返回最终 assistant 消息。"""
        self._last_error = None  # 每轮入口重置：上一轮的失败原因不串到本轮
        stripped = user_text.strip()
        if not stripped:
            return None
        # 会话标题取用户原始输入（hook 注入的上下文不算）：UserPromptSubmit 的
        # additionalContext 会拼在 prompt 前面，标题若取增强后的文本，
        # hook 上下文的开头会占据标题与截断判断
        title_source = stripped
        if self.hooks.is_enabled():
            outcome = await self.hooks.run_event("UserPromptSubmit", {"prompt": stripped})
            self._log_hook_failures(outcome)
            if outcome.blocked:
                self.renderer.info(f"prompt 被 hook 阻断: {outcome.reason}")
                return None
            if outcome.additional_context:
                stripped = "\n\n".join(outcome.additional_context) + "\n\n" + stripped
        if self._pending_context:
            stripped = self._pending_context + "\n\n" + stripped
            self._pending_context = None
        if stripped.startswith("/"):
            parsed = parse_command(stripped)
            known = parsed is not None and any(c.name == parsed[0] for c in self.commands)
            if known:
                try:
                    handled = self.handle_command(stripped)
                except Exception as exc:  # noqa: BLE001 —— 命令同步段失败不击穿 REPL 主循环
                    # 挂起协程段（_pending_async 的 await）下方已有兜底；这里补
                    # 同步段：外部文本（会话规则 pattern/技能与子代理描述/路径）
                    # 经 rich markup 渲染抛 MarkupError 等不再穿透主循环崩溃
                    self.renderer.error(f"{type(exc).__name__}: {exc}")
                    return None
                if handled:
                    if self._pending_async is not None:
                        try:
                            await self._pending_async
                        except Exception as exc:  # noqa: BLE001 —— slash 命令失败不能击穿 REPL 主循环
                            self.renderer.error(f"{type(exc).__name__}: {exc}")
                        finally:
                            self._pending_async = None
                    return None
            else:
                # 未知的 / 开头输入（路径/拼写命令）交给 agent：此前一律进命令
                # 通道提示「未知命令」后丢弃，模型无法处理「/etc/hosts 怎么配」类提问
                self.renderer.info(f"（/ 开头的输入未匹配命令，交给模型处理: {stripped}）")
        await self._maybe_title_session(title_source)
        history = None if self.checkpointer is not None else self.history
        # 图片输入：同标题一样取用户原始输入判定（hook 注入的上下文不是路径）
        multimodal = await self._image_content(title_source) if stripped else None
        # 回合开始横幅：模式实时读取（模式切换对运行回合生效靠 gate 捕获的
        # service 引用 + check 实时读 self.mode，见 permission/service.py）。
        # headless（-p 单轮）不打印：stdout 是机器可解析输出契约，横幅属
        # 交互 UI 杂讯（此前未声明的输出契约变更，评审发现已复现）
        if not self.headless:
            self.renderer.info(f"回合开始 · 模式 {self.permission_service.mode}")
        try:
            final = await self._run_turn(
                self.runner.run(
                    stripped, self.build_callbacks(), history=history, multimodal_content=multimodal
                )
            )
        except asyncio.CancelledError:
            raise  # 外层取消（Ctrl+C）：已就地清理回合任务，交主循环计数
        except Exception as exc:  # noqa: BLE001
            self.renderer.error(f"{type(exc).__name__}: {exc}")
            self._last_error = f"{type(exc).__name__}: {exc}"
            return None
        if final is None:
            return None
        # 每轮成功对话刷新 updated_at：会话列表与 /resume 前缀查找按
        # ORDER BY updated_at DESC 排序，此前只在首次标题生成时 touch，
        # 长期会话的排序退化为「创建倒序」而非「最近活动」
        await asyncio.to_thread(self.store.touch, self.ctx.session_id)
        self.history = list(self.runner.last_values.get("messages", self.history))
        self.streamed_last_turn = self.renderer.end_stream()
        # 上下文使用量：回合末消息 token 估算（与 IncrementalTokenCounter/
        # count_message_tokens 同口径，消息扫描走 to_thread 不阻塞事件循环）
        await self._render_context_usage()
        # Stop hook：continue:true 即触发补充轮；有 additionalContext 用之，
        # 没有则给通用续跑指令（continue 与 context 不再隐式绑定）。
        # 每轮补充轮结束重新触发 Stop——hook 可表达「持续守护」语义
        # （如连续多轮 lint 守门），上限 MAX_STOP_HOOK_CONTINUES 防死循环。
        if self.hooks.is_enabled() and final is not None:
            for _ in range(MAX_STOP_HOOK_CONTINUES):
                stop = await self.hooks.run_event(
                    "Stop", {"reason": "turn_completed", "final": str(final.content)[:400]}
                )
                self._log_hook_failures(stop)
                if not stop.continue_turn:
                    break
                extra = "\n\n".join(stop.additional_context) if stop.additional_context else (
                    "（Stop hook 请求补充一轮：请继续完成剩余工作，若任务已完成请说明状态）"
                )
                self.renderer.info(f"Stop hook 请求补充一轮（{_ + 1}/{MAX_STOP_HOOK_CONTINUES}）")
                # 补充轮与首轮同一错误通道：异常渲染后 REPL 存活——旧实现
                # 补充轮异常穿透 process_input 与主循环（只捕 CancelledError/
                # KeyboardInterrupt），LLM 网络错误会让整个 REPL 带 traceback 崩退
                try:
                    final = await self._run_turn(
                        self.runner.run(extra, self.build_callbacks(), history=self.history)
                    )
                except Exception as exc:  # noqa: BLE001 —— 与首轮一致，错误不击穿 REPL
                    self.renderer.error(f"{type(exc).__name__}: {exc}")
                    # 与首轮同口径记录失败原因（首轮见 _last_error 入口重置）：
                    # -p 模式主轮已成功、补充轮失败时，run_once 靠它透出真实
                    # 原因——不记录会把网络错误等误导成「模型未产出最终回答」
                    self._last_error = exc
                    return None
                if final is None:
                    return None
                self.history = list(self.runner.last_values.get("messages", self.history))
                self.streamed_last_turn = self.renderer.end_stream()
            else:
                self.renderer.info(f"Stop hook 续跑已达上限（{MAX_STOP_HOOK_CONTINUES} 轮），不再续跑")
        return final

    async def run_once(self, prompt: str) -> tuple[str | None, str | None]:
        """-p 无交互模式：单轮执行，返回 (最终文本, 错误信息)。

        错误信息非 None 时最终文本为 None，调用方应将其输出到 stderr
        并以非零退出码退出——区分「模型未产出内容」与「LLM 网络错误」
        等不同失败原因，而非统一返回 None。
        """
        try:
            await self._ensure_session()
            final = await self.process_input(prompt)
            if final is None:
                # 优先暴露本轮真实失败原因（LLM 异常等，由 process_input 记录），
                # 无记录时给通用说明（中断/hook 阻断/空输出）
                return None, self._last_error or "模型未产出最终回答（可能被中断或 hook 阻断）"
            if final.content and not self.streamed_last_turn:
                # 没有走 token 流（如非流式模型）时整段输出
                self.renderer.assistant_markdown(final.content)
            else:
                self.renderer.end_stream()
            return final.content, None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        finally:
            await self.aclose()

    async def run_interactive(self) -> int:
        """REPL 主循环。"""
        try:
            await self._ensure_session()
            provider = self.config.provider
            model_label = f"{provider.model}（mock）" if provider.mock else provider.model
            self.renderer.info(
                f"langcode 已就绪 · {model_label} · 会话 {self.ctx.session_id[:8]}"
                f" · 模式 {self.permission_service.mode}（Shift+Tab 切换）· /help 查看命令 · /quit 退出"
            )
            interrupted = 0
            while not self.request_quit:
                try:
                    user_text = await self._read_input()
                except (KeyboardInterrupt, EOFError):
                    break
                try:
                    await self.process_input(user_text)
                    interrupted = 0  # 完整跑完一轮后重置：只有连续两次取消才升级为退出
                except (asyncio.CancelledError, KeyboardInterrupt):
                    # asyncio.run（py3.11+）把首次 SIGINT 转成主任务取消；
                    # 捕获后中断本轮、REPL 继续存活。输入提示符处的 Ctrl+C 仍走
                    # 上面的 KeyboardInterrupt 分支退出。连续两次取消则向上传播，
                    # 保留"再按一次强制退出"的语义。
                    interrupted += 1
                    if interrupted >= 2:
                        raise
                    self.renderer.end_stream()
                    self.renderer.info("已中断本轮（Ctrl+C），可继续输入")
                finally:
                    # 事件镜像复位兜底：在飞审批线程退出已改由 _run_turn
                    # finally 代际 bump 保证（权威信号，与清位时序无关），
                    # 这里仅保证非回合路径（slash 命令等）后状态干净
                    self._esc_interrupt.clear()
                    self._approval_interrupt.clear()
                # 回合期间 Esc 监听捕获的用户按键：入输入队列（_input_queue，
                # 按 \n/\r 切行），回合结束后（含 Esc 中断路径）自动依次
                # process_input（不等用户回车）
                await self._drain_and_submit_queue()
                if self.request_quit:
                    break
            self.renderer.info("再见")
            return 0
        finally:
            await self.aclose()
