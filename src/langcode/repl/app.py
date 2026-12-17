"""REPL 应用：装配 配置→模型→工具→runner，处理输入循环与 slash 命令。

职责按文件拆分（缺点 21 God class 拆分），REPLApp 只保留装配与主循环：
- esc_input.py：Esc 中断监听 + 回合期输入队列（EscInputMixin）
- images.py：图片输入多模态内容构造（ImageInputMixin）
- session_ops.py：会话生命周期 / 配置重载 / 手动压缩（SessionOpsMixin）
- integrations.py：hooks / MCP / 子代理 / 技能 / workflow 桥接（IntegrationMixin）
"""

from __future__ import annotations

import asyncio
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
from langcode.repl.esc_input import EscInputMixin
from langcode.repl.images import ImageInputMixin
from langcode.repl.integrations import MAX_SUBAGENT_DEPTH, IntegrationMixin
from langcode.repl.renderer import Renderer
from langcode.repl.session_ops import SessionOpsMixin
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

__all__ = ["MAX_STOP_HOOK_CONTINUES", "MAX_SUBAGENT_DEPTH", "REPLApp"]


class REPLApp(EscInputMixin, ImageInputMixin, SessionOpsMixin, IntegrationMixin):
    """一个应用实例对应一个会话；交互循环与 -p 单轮模式共用。

    装配点：各 mixin 的职责状态经 _init_* 钩子在此汇合；本类自身只保留
    审批协议、权限模式切换、prompt 会话、输入处理主循环（process_input /
    _run_turn / run_once / run_interactive）。
    """

    def __init__(
        self,
        config: langcodeConfig,
        working_dir: Path | None = None,
        console: Console | None = None,
        registry: ToolRegistry | None = None,
        verbose: bool = False,
        thread_id: str | None = None,
        headless: bool = False,
        session_store=None,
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
        # 各 mixin 职责状态装配（_session_store_override 供 SessionOpsMixin 用）
        self._session_store_override = session_store
        self._init_session_ops()
        self._init_integrations()
        self._init_esc_input()
        # slash 命令挂起的异步任务（如 /compact）
        self._pending_async: Any | None = None
        # 输入通道：_input_fn 供测试注入；prompt_toolkit 会话仅交互路径惰性构建
        self._input_fn: Callable[[], str] | None = None
        self._prompt_session: Any | None = None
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
        # 审批内 Esc 的跨线程旗标（broker 线程 set、事件循环线程消费）：
        # 置位表示审批弹层内用户按了 Esc，_run_turn 轮询到后取消回合任务
        # （与 _esc_interrupt 复用同一取消语义）。threading.Event 而非裸
        # bool：跨线程旗标与 _approval_epoch 加锁同口径（裸 bool 靠 GIL
        # 原子性 + 轮询「最终一致」）
        self._approval_esc_pressed = threading.Event()
        # 审批挂起标记（pending_observer 置位、Esc watcher 读取）：审批期间
        # Esc watcher 让出 stdin fd，避免与 ask 线程双读者抢键（watcher 曾把
        # 用户的 y 应答抢入队列导致审批收不到）。读写双方当前都在事件循环
        # 线程上，Event 与上一旗标同口径
        self._approval_pending = threading.Event()
        # 最近一轮失败原因（-p 模式区分失败类型用）；每轮 process_input 入口重置
        self._last_error: str | None = None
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
        self._approval_esc_pressed.set()

    def _set_approval_pending(self, pending: bool) -> None:
        """审批挂起标记（在 broker 协程体内、事件循环线程上调用）。"""
        if pending:
            self._approval_pending.set()
        else:
            self._approval_pending.clear()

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
            self._approval_esc_pressed.clear()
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

    def handle_command(self, text: str) -> bool:
        """执行 slash 命令；返回 False 表示命令未识别。

        主流程对未匹配命令表的 `/` 输入直接交给模型（process_input 先查
        命令表再调本方法），「未知命令」提示分支是死路径——未识别一律
        返回 False，不再渲染提示（直连调用方拿到一致的「未处理」信号）。
        """
        parsed = parse_command(text)
        if parsed is None:
            return False
        name, args = parsed
        for cmd in self.commands:
            if cmd.name == name:
                cmd.handler(self, args)
                return True
        return False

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
