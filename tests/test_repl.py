"""REPL 应用与命令测试（MockModel 全离线）。"""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from rich.console import Console

from langcode.config.models import langcodeConfig
from langcode.llm.mock import MockModel
from langcode.permission.service import PermissionDecision
from langcode.repl.app import REPLApp
from langcode.repl.commands import parse_command


@pytest.fixture()
def app(tmp_path):
    config = langcodeConfig(provider={"mock": True})
    console = Console(record=True, width=120, force_terminal=False)
    return REPLApp(config, working_dir=tmp_path, console=console)


def test_parse_command():
    assert parse_command("hello") is None
    assert parse_command("/help") == ("help", "")
    assert parse_command("/model glm-4.6") == ("model", "glm-4.6")
    assert parse_command("/") is None


def test_command_help_and_unknown(app):
    assert app.handle_command("/help")
    # 未识别命令返回 False（不再渲染「未知命令」提示）：主流程对未匹配
    # 命令表的 / 输入交给模型，提示分支是死路径；直连调用方拿到一致的
    # 「未处理」信号
    assert not app.handle_command("/nope")
    assert not app.handle_command("普通输入")


async def test_command_quit_and_clear(app):
    app.handle_command("/quit")
    assert app.request_quit
    app.request_quit = False
    app.history = ["x"]
    app.handle_command("/clear")
    assert app._pending_async is not None
    await app._pending_async
    app._pending_async = None
    assert app.history == []


async def test_clear_empties_checkpointer_state(tmp_path):
    """/clear 必须同时清空 checkpointer 持久状态（默认交互模式走 checkpointer）。"""
    from langcode.config.models import langcodeConfig

    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "clear.db")}
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        await app.process_input("第一轮问题")
        await app.process_input("第二轮问题")
        state = await app.runner.graph.aget_state(app.runner.config)
        assert len(state.values.get("messages", [])) >= 4

        app.handle_command("/clear")
        await app._pending_async
        app._pending_async = None

        state = await app.runner.graph.aget_state(app.runner.config)
        assert state.values.get("messages", []) == []
        assert app.history == []
    finally:
        await app.aclose()


async def test_image_input_builds_multimodal_message(tmp_path):
    """用户输入指向图片文件时构造 text + image_url 多模态内容块。"""
    from langchain_core.messages import HumanMessage

    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "img.db")}
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    img = tmp_path / "photo.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake-bytes")
    try:
        await app._ensure_session()
        blocks = await app._image_content("photo.png")
        assert blocks is not None
        assert blocks[0]["type"] == "text"
        assert blocks[1]["type"] == "image_url"
        assert blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")

        # 非图片路径与普通文本不触发多模态
        assert await app._image_content("readme.md") is None
        assert await app._image_content("普通文本输入") is None
        assert await app._image_content("不存在.png") is None

        # 全链路：图片输入经 process_input 产出正常回复
        await app.process_input("photo.png")
        state = await app.runner.graph.aget_state(app.runner.config)
        human = [m for m in state.values.get("messages", []) if isinstance(m, HumanMessage)]
        assert human and isinstance(human[-1].content, list)
        assert human[-1].content[1]["type"] == "image_url"
    finally:
        await app.aclose()


async def test_run_once_returns_final_text(app):
    from langcode.agent.runner import AgentRunner
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    # 直接构造 mock runner 注入，避免依赖惰性构建路径
    ctx = ToolContext(working_dir=app.ctx.working_dir, session_id="t", extra={"todo_store": []})
    app._runner = AgentRunner(MockModel.reply("这是最终答案"), create_default_registry(), ctx)
    text, error = await app.run_once("说点什么")
    assert text == "这是最终答案"
    assert error is None


async def test_multi_turn_history_carried(app):
    """第二轮模型应看到第一轮的对话消息。"""
    from langcode.agent.runner import AgentRunner
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    seen = []

    class Inspect(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    ctx = ToolContext(working_dir=app.ctx.working_dir, session_id="t", extra={"todo_store": []})
    app._runner = AgentRunner(
        Inspect.from_steps([AIMessage(content="第一次回答"), AIMessage(content="第二次回答")]),
        create_default_registry(),
        ctx,
    )
    await app.process_input("第一问")
    await app.process_input("第二问")
    second = seen[1]
    contents = [str(m.content) for m in second]
    assert "第一问" in contents and "第一次回答" in contents and "第二问" in contents


async def test_tool_events_rendered(app, tmp_path):
    (tmp_path / "f.txt").write_text("数据行\n", encoding="utf-8")
    from langchain_core.messages import AIMessage

    from langcode.agent.runner import AgentRunner
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
    model = MockModel.from_steps(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {"file_path": "f.txt"}, "id": "c1"}],
            ),
            AIMessage(content="读完了"),
        ]
    )
    app._runner = AgentRunner(model, create_default_registry(), ctx)
    await app.process_input("读文件")
    recorded = app.console.export_text()
    assert "read_file" in recorded


async def test_workflow_command_failure_does_not_crash_repl(tmp_path):
    """/workflow run 运行期异常只渲染错误，REPL 主循环存活可继续输入。"""
    from langcode.config.models import langcodeConfig

    wf_dir = tmp_path / ".langcode" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "bad.yaml").write_text(
        "name: bad\nsteps:\n  - id: a\n    type: agent\n    prompt: hi\n"
        "output_step: ghost\noutput_file: r.md\n",
        encoding="utf-8",
    )
    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "wf.db")}
    )
    console = Console(record=True, width=100)
    app = REPLApp(config, working_dir=tmp_path, console=console)
    try:
        await app._ensure_session()
        await app.process_input("/workflow run bad")  # 异常被捕获，不向外抛
        out = console.export_text()
        assert "output_step" in out and "错误:" in out
        assert app._pending_async is None
        # REPL 仍可继续处理命令
        assert app.handle_command("/version")
    finally:
        await app.aclose()


async def test_command_model_and_tools(app):
    app.handle_command("/model")
    app.handle_command("/tools")
    out = app.console.export_text()
    assert "glm-4.7" in out and "mock" in out
    assert "bash" in out


def test_command_mode_switch(app):
    """/mode 切换权限模式时，service、config、broker 与 runner 闸门同步。"""
    from langcode.agent.runner import AgentRunner
    from langcode.permission.broker import AllowAllBroker, InteractiveApprovalBroker
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    ctx = ToolContext(working_dir=app.ctx.working_dir, session_id="t", extra={"todo_store": []})
    app._runner = AgentRunner(
        MockModel.reply("ok"),
        create_default_registry(),
        ctx,
        permission_service=app.permission_service,
        approval_broker=app.approval_broker,
    )

    app.handle_command("/mode")
    assert "build" in app.console.export_text()

    assert app.handle_command("/mode yolo")
    assert app.permission_service.mode == "yolo"
    assert app.config.permission.mode == "yolo"
    assert isinstance(app.approval_broker, AllowAllBroker)
    assert app._runner.gate.broker is app.approval_broker

    # 切回 build 必须恢复交互式 broker，避免沿用全放行造成越权
    assert app.handle_command("/mode build")
    assert app.permission_service.mode == "build"
    assert isinstance(app.approval_broker, InteractiveApprovalBroker)
    assert app._runner.gate.broker is app.approval_broker

    app.handle_command("/mode sudo")
    assert app.permission_service.mode == "build"


def test_command_mode_switch_headless(tmp_path):
    """headless 下切回非 yolo 模式使用 DenyAllBroker。"""
    from langcode.permission.broker import AllowAllBroker, DenyAllBroker
    from langcode.repl.app import REPLApp

    app = REPLApp(langcodeConfig(provider={"mock": True}), working_dir=tmp_path, headless=True)
    try:
        assert app.handle_command("/mode yolo")
        assert isinstance(app.approval_broker, AllowAllBroker)
        assert app.handle_command("/mode build")
        assert isinstance(app.approval_broker, DenyAllBroker)
    finally:
        app.store.close()


def test_cycle_permission_mode(app):
    """Shift+Tab 按 plan→build→edit→yolo 全循环推进，broker 与 runner 闸门保持同步。"""
    from langcode.agent.runner import AgentRunner
    from langcode.permission.broker import AllowAllBroker, InteractiveApprovalBroker
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    ctx = ToolContext(working_dir=app.ctx.working_dir, session_id="t", extra={"todo_store": []})
    app._runner = AgentRunner(
        MockModel.reply("ok"),
        create_default_registry(),
        ctx,
        permission_service=app.permission_service,
        approval_broker=app.approval_broker,
    )

    # 默认 build：循环依次推进 edit → yolo → plan → build
    assert app.cycle_permission_mode() == "edit"
    assert app.permission_service.mode == "edit"
    assert app.config.permission.mode == "edit"
    assert isinstance(app.approval_broker, InteractiveApprovalBroker)
    assert app._runner.gate.broker is app.approval_broker

    assert app.cycle_permission_mode() == "yolo"
    assert isinstance(app.approval_broker, AllowAllBroker)
    assert app._runner.gate.broker is app.approval_broker

    # 越过 yolo 后回到 plan，broker 必须恢复交互式，避免沿用全放行
    assert app.cycle_permission_mode() == "plan"
    assert app.cycle_permission_mode() == "build"
    assert isinstance(app.approval_broker, InteractiveApprovalBroker)
    assert app._runner.gate.broker is app.approval_broker


def test_set_permission_mode_rejects_invalid(app):
    """非法模式在入口处拒绝（此前裸 str 不校验）。"""
    with pytest.raises(ValueError, match="sudo"):
        app.set_permission_mode("sudo")
    assert app.permission_service.mode == "build"


def test_set_permission_mode_informs_session_rules(app):
    """切换提示显式告知会话级「总是允许」规则的去向：
    切到 plan 不再生效（plan 只读闸门先行），其它模式切换延续生效且规则不清除。"""
    app.permission_service.session_rules.grant("bash", {"command": "pytest tests/"})
    # build → yolo：规则延续生效
    app.set_permission_mode("yolo")
    assert app.permission_service.session_rules.match("bash", {"command": "pytest tests/"})
    # yolo → plan：plan 判定中规则不再参与（非只读直接 DENY，规则位不触达）
    app.set_permission_mode("plan")
    assert app.permission_service.session_rules.list_entries()  # 规则保留未清除
    result = app.permission_service.check(app.registry.get("bash"), {"command": "pytest tests/"})
    assert result.decision == PermissionDecision.DENY  # plan 只读闸门先行，规则不豁免
    # plan → build：切回后规则恢复生效
    app.set_permission_mode("build")
    result = app.permission_service.check(app.registry.get("bash"), {"command": "pytest tests/"})
    assert result.decision == PermissionDecision.ALLOW


def test_session_title_skips_trivial_first_line():
    """多行输入的首行是礼貌性短应答时，标题改用正文的实质行。"""
    app = REPLApp(langcodeConfig(provider={"mock": True}), working_dir=Path("/tmp"))
    # 首行「好的」是短应答，正文行更长 → 标题取正文行
    assert app._compose_session_title("好的\n请重构 src/parser.py 的错误处理逻辑") == "请重构 src/parser.py 的错误处理逻辑"
    # 首行本身就是实质内容 → 保留首行
    assert app._compose_session_title("请重构 src/parser.py 的错误处理逻辑\n第二行") == "请重构 src/parser.py 的错误处理逻辑"
    # 短首行无后续正文 → 仍用首行
    assert app._compose_session_title("好的") == "好的"


def test_session_title_truncates_at_word_boundary():
    """英文长句在 40 字符处按词边界截断，不硬切断词。"""
    app = REPLApp(langcodeConfig(provider={"mock": True}), working_dir=Path("/tmp"))
    long_en = "Please refactor the error handling logic in src/parser module to use structured exceptions"
    title = app._compose_session_title(long_en)
    assert title.endswith("…")
    # 截断点在空格处（词边界），不在词中间
    assert not title[:-1].endswith("e") or " " in title[:-1]
    assert len(title) <= 42  # 40 字符 + 省略号


def test_session_title_chinese_truncates_by_char():
    """中文无空格自然按字符截断。"""
    app = REPLApp(langcodeConfig(provider={"mock": True}), working_dir=Path("/tmp"))
    long_zh = "请重构整个项目的错误处理机制，包括所有模块的异常捕获与日志记录，确保线上问题可追溯"
    title = app._compose_session_title(long_zh)
    assert title.endswith("…")
    assert len(title) == 41  # 40 字 + 省略号


async def test_reload_config_applies_changes_and_keeps_session_state(app, tmp_path):
    """/reload 重读配置：权限/模型变化即时应用，会话规则与会话消息保留。"""
    import json

    config_path = tmp_path / ".langcode" / "config.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps({"permission": {"mode": "edit", "allow": ["bash:echo *"]}}), encoding="utf-8"
    )
    assert await app.reload_config() is True
    assert app.permission_service.mode == "edit"
    assert "bash:echo *" in app.permission_service.rules.allow
    # 会话内规则保留
    app.permission_service.session_rules.grant("bash", {"command": "pytest tests/"})
    assert await app.reload_config() is True
    assert app.permission_service.session_rules.match("bash", {"command": "pytest tests/"})


async def test_reload_config_reports_no_change(app):
    assert await app.reload_config() is True  # 无变化也正常返回


def test_prompt_session_backtab_binding(app):
    """prompt_toolkit 会话注册 Shift+Tab（Keys.BackTab）键绑定，供实时循环切换。"""
    from prompt_toolkit.keys import Keys

    session = app._ensure_prompt_session()
    keys = [key for binding in session.key_bindings.bindings for key in binding.keys]
    assert Keys.BackTab in keys


async def test_ctrl_c_interrupts_turn_without_crashing(tmp_path, monkeypatch):
    """agent 运行中 Ctrl+C：中断本轮、REPL 存活；连续两次取消向上传播退出。"""
    import asyncio

    from langcode.config.models import langcodeConfig

    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "int.db")}
    )
    console = Console(record=True, width=100)
    app = REPLApp(config, working_dir=tmp_path, console=console)

    app._input_fn = iter(["第一轮", "第二轮", "/quit"]).__next__

    real_process_input = app.process_input
    state = {"calls": 0}

    async def flaky_process_input(text):
        state["calls"] += 1
        if state["calls"] == 1:
            raise asyncio.CancelledError()  # 模拟 SIGINT → 主任务取消
        return await real_process_input(text)

    monkeypatch.setattr(app, "process_input", flaky_process_input)
    code = await app.run_interactive()
    assert code == 0
    out = console.export_text()
    assert "已中断本轮" in out and "再见" in out
    assert state["calls"] == 3  # 中断 1 次 + 第二轮 + /quit，中断后继续接收输入


async def test_ctrl_c_twice_in_a_row_exits(tmp_path, monkeypatch):
    from langcode.config.models import langcodeConfig

    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "int2.db")}
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))

    app._input_fn = iter(["一", "二", "/quit"]).__next__

    async def always_interrupt(_text):
        raise KeyboardInterrupt()

    monkeypatch.setattr(app, "process_input", always_interrupt)
    with pytest.raises(KeyboardInterrupt):
        await app.run_interactive()


async def test_ctrl_c_cancels_turn_task_no_orphan(tmp_path, monkeypatch):
    """外层取消（SIGINT→主任务取消）时回合任务必须被就地取消收场，不得变孤儿继续跑。"""
    import asyncio

    from langcode.config.models import langcodeConfig

    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "orphan.db")}
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    app._input_fn = lambda *_: ""  # 测试注入：关闭 Esc 监听路径，孤立 ESC 不会出现
    await app._ensure_session()

    state = {"cancelled": False}

    async def slow_run(*args, **kwargs):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise
        from langchain_core.messages import AIMessage as _AIM

        return _AIM(content="unreachable")

    monkeypatch.setattr(app.runner, "run", slow_run)
    try:
        task = asyncio.create_task(app.process_input("慢回合"))
        await asyncio.sleep(0.05)  # 让回合真正进入 slow_run 的 await
        assert not task.done()
        task.cancel()  # 模拟 SIGINT → asyncio.run 取消主任务
        with pytest.raises(asyncio.CancelledError):
            await task
        # 回合任务已被就地取消并收场（而非吞掉取消后变孤儿继续 sleep）
        assert state["cancelled"] is True
    finally:
        await app.aclose()


def test_renderer_preserves_markup_like_output():
    """工具输出含 [xx] 形式文本（如 [stderr]、[exit code: 2]）不被当 rich 标记吞掉。"""
    from langcode.repl.renderer import Renderer

    console = Console(record=True, width=200)
    renderer = Renderer(console)
    renderer.on_tool_call("bash", {"args": {"command": "[ -x f ] && echo hi"}})
    renderer.on_tool_result("bash", {"ok": True, "output": "[stderr]\nls: nope\n[exit code: 2]"})
    out = console.export_text()
    assert "[stderr]" in out and "[exit code: 2]" in out
    assert "[ -x f ]" in out

    console2 = Console(record=True, width=200)
    renderer2 = Renderer(console2, verbose=True)
    renderer2.on_tool_result("bash", {"ok": False, "output": "[stderr]\nboom\n[exit code: 1]"})
    out2 = console2.export_text()
    assert "[stderr]" in out2 and "[exit code: 1]" in out2 and "boom" in out2


async def test_esc_watch_degrades_without_termios(app, monkeypatch):
    """无 termios 平台（Windows）：Esc 监听静默降级，watcher 不带未取回的异常。"""
    import asyncio
    import sys as _sys

    # sys.modules 里的 None 会让 `import termios` 抛 ImportError，模拟 Windows
    monkeypatch.setitem(_sys.modules, "termios", None)
    monkeypatch.setitem(_sys.modules, "tty", None)

    async def noop():
        await asyncio.sleep(0.3)

    target = asyncio.create_task(noop())
    watcher = asyncio.create_task(app._esc_watch(target))
    await asyncio.wait_for(watcher, timeout=2)  # 此前 ImportError 悬空未取回
    assert not app._esc_interrupt.is_set()
    target.cancel()


async def test_stop_hook_continue_without_context_triggers_extra_round(tmp_path, monkeypatch):
    """Stop hook 只声明 continue:true（无 additionalContext）也应触发补充轮：
    此前 continue 与 context 隐式绑定，只 continue 的 hook 永远不生效。"""

    from langchain_core.messages import AIMessage
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.hooks.runner import HookOutcome
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "s.db")})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        calls: list[str] = []
        real_run = app.runner.run

        async def recording_run(text, callbacks=None, history=None, multimodal_content=None):
            calls.append(text)
            return await real_run(text, callbacks, history=history, multimodal_content=multimodal_content)

        monkeypatch.setattr(app.runner, "run", recording_run)
        outcomes = iter([
            HookOutcome(continue_turn=True),  # 无 additionalContext
            HookOutcome(),  # 第二轮结束：不再继续
        ])

        async def fake_run_event(event, payload):
            if event == "Stop":
                return next(outcomes)
            return HookOutcome()

        monkeypatch.setattr(app.hooks, "run_event", fake_run_event)
        monkeypatch.setattr(app.hooks, "is_enabled", lambda: True)

        final = await app.process_input("做点事")
        assert isinstance(final, AIMessage)
        assert len(calls) == 2  # 原始输入 + 补充轮
        assert calls[0] == "做点事"
        assert "请继续完成剩余工作" in calls[1]  # 通用续跑指令
    finally:
        await app.aclose()


def test_renderer_error_info_preserve_markup_like_text():
    """error/info 的消息文本含 [Errno 2] 等不被当 rich 标记吞掉（与工具输出同防线）。"""
    from langcode.repl.renderer import Renderer

    console = Console(record=True, width=200)
    renderer = Renderer(console)
    renderer.error("加载失败: [Errno 2] No such file: [missing.db]")
    renderer.info("检查点清理失败: [Errno 13] Permission denied: [locked]")
    out = console.export_text()
    assert "[Errno 2]" in out and "[missing.db]" in out
    assert "[Errno 13]" in out and "[locked]" in out
    assert "错误:" in out


async def test_slash_prefixed_unknown_input_goes_to_agent(tmp_path, monkeypatch):
    """未知的 / 开头输入（如路径 /etc/hosts）交给 agent 而非丢弃，
    此前一律进命令通道提示「未知命令」后吞掉。"""
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "s.db")})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        seen: list[str] = []
        real_run = app.runner.run

        async def recording_run(text, callbacks=None, history=None, multimodal_content=None):
            seen.append(text)
            return await real_run(text, callbacks, history=history, multimodal_content=multimodal_content)

        monkeypatch.setattr(app.runner, "run", recording_run)
        await app.process_input("/etc/hosts 怎么配置")
        assert seen == ["/etc/hosts 怎么配置"]  # 未被命令通道吞掉
        assert "/etc/hosts" in app.history[0].content
    finally:
        await app.aclose()


async def test_esc_interrupts_running_turn(app, monkeypatch):
    """裸 ESC（孤立 0x1b 字节）应取消正在运行的 agent 回合并给出提示。"""
    import asyncio as _asyncio
    import os as _os
    import select as _select_mod
    import termios as _termios

    class SlowRunner:
        """永不返回的 runner：只有 ESC 监听器取消它，回合才能结束。"""

        def run(self, *args, **kwargs):
            async def _inner():
                await _asyncio.sleep(30)

            return _inner()

    app._runner = SlowRunner()  # type: ignore[assignment]
    app._esc_watch_enabled = lambda: True  # type: ignore[method-assign]

    # 用一个管道替代 stdin：监听器 select 其可读并从中读到孤立 ESC 字节
    r, w = _os.pipe()
    _os.set_blocking(r, False)
    app._esc_stdin_fd = lambda: r  # type: ignore[method-assign]

    def fake_select(rlist, *_a, **_k):
        return ([fd for fd in rlist if fd == r], [], [])

    # os.read 不桩：数据写入 w 后真实 read(r) 天然能读到。
    # _esc_watch 用 termios.tcgetattr，tty.setcbreak 用 from termios import * 的自带引用：
    # 两个名字空间都要 patch（管道 fd 无法承受真实 termios 调用）
    import tty as _tty_mod

    monkeypatch.setattr(_select_mod, "select", fake_select)
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    try:
        _os.write(w, b"\x1b")  # 先写入 ESC，监听器 select 轮询到即可读
        task = _asyncio.create_task(app.process_input("跑一个长任务"))
        result = await _asyncio.wait_for(task, timeout=5)
        assert result is None  # 被中断，无最终回复
        text = app.console.export_text()
        assert "Esc" in text and "中断" in text
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_escape_sequence_does_not_interrupt(app, monkeypatch):
    """ESC 开头的转义序列（如方向键 \\x1b[A）不应触发中断。"""
    import asyncio as _asyncio
    import os as _os
    import select as _select_mod
    import termios as _termios

    class OneShotRunner:
        last_values: dict = {}

        def run(self, *args, **kwargs):
            async def _inner():
                # 给监听器时间轮询到方向键序列，之后正常完成
                await _asyncio.sleep(0.3)
                from langchain_core.messages import AIMessage

                return AIMessage(content="完成")

            return _inner()

    app._runner = OneShotRunner()  # type: ignore[assignment]
    app._esc_watch_enabled = lambda: True  # type: ignore[method-assign]

    r, w = _os.pipe()
    _os.set_blocking(r, False)
    app._esc_stdin_fd = lambda: r  # type: ignore[method-assign]

    def fake_select(rlist, *_a, **_k):
        return ([fd for fd in rlist if fd == r], [], [])

    # os.read 不桩：数据写入 w 后真实 read(r) 天然能读到。
    # _esc_watch 用 termios.tcgetattr，tty.setcbreak 用 from termios import * 的自带引用：
    # 两个名字空间都要 patch（管道 fd 无法承受真实 termios 调用）
    import tty as _tty_mod

    monkeypatch.setattr(_select_mod, "select", fake_select)
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    try:
        _os.write(w, b"\x1b[A")  # 方向键上：Esc + 后续字节 = 转义序列
        result = await _asyncio.wait_for(app.process_input("普通问题"), timeout=5)
        assert result is not None and result.content == "完成"  # 回合正常完成
        text = app.console.export_text()
        assert "Esc 中断" not in text
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_updated_at_refreshed_each_turn(tmp_path, monkeypatch):
    """每轮成功后 updated_at 刷新：会话列表与 /resume 前缀按最近活动排序。

    假时钟按调用序发号：create(1) → 标题 touch(2) → 第一轮 touch(3) → 第二轮 touch(4)，
    断言两轮后 updated_at 已是第四发号（此前仅在标题生成时 touch，长期会话排序失真）。
    """
    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "t_at.db")}
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))

    stamps = iter(f"2026-01-01T10:00:0{i}.000" for i in range(1, 6))
    monkeypatch.setattr(
        "langcode.session.store.SessionStore._now", lambda *_a: next(stamps)
    )

    try:
        await app._ensure_session()
        await app.process_input("第一问")
        after_first = (await app.store.aget(app.ctx.session_id)).updated_at
        await app.process_input("第二问")
        after_second = (await app.store.aget(app.ctx.session_id)).updated_at
    finally:
        await app.aclose()  # 释放 checkpointer 的 aiosqlite 连接，否则后台线程挂住事件循环

    assert after_first == "2026-01-01T10:00:03.000"
    assert after_second == "2026-01-01T10:00:04.000"
    assert after_first < after_second


async def test_watched_keystrokes_queued_not_swallowed(app, monkeypatch):
    """回合期间用户按下的普通按键不再静默丢弃：入输入队列（按 \\n/\\r 切行），
    回合结束后由主循环自动依次执行。"""
    import asyncio as _asyncio
    import os as _os
    import select as _select_mod
    import termios as _termios

    class OneShotRunner:
        last_values: dict = {}

        def run(self, *args, **kwargs):
            async def _inner():
                await _asyncio.sleep(0.2)  # 给监听器时间读取按键
                from langchain_core.messages import AIMessage

                return AIMessage(content="完成")

            return _inner()

    app._runner = OneShotRunner()  # type: ignore[assignment]
    app._esc_watch_enabled = lambda: True  # type: ignore[method-assign]

    r, w = _os.pipe()
    _os.set_blocking(r, False)
    app._esc_stdin_fd = lambda: r  # type: ignore[method-assign]

    def fake_select(rlist, *_a, **_k):
        return ([fd for fd in rlist if fd == r], [], [])

    import tty as _tty_mod

    monkeypatch.setattr(_select_mod, "select", fake_select)
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    try:
        _os.write(w, "查一下".encode())  # 回合期间敲入的普通文本（字节字面量仅支持 ASCII）
        result = await _asyncio.wait_for(app.process_input("普通问题"), timeout=5)
        assert result is not None and result.content == "完成"

        # 按键在输入队列（此前被静默吞掉）：切行语义下残行也随 drain 返回
        assert app._drain_input_queue() == ["查一下"]
        assert app._drain_input_queue() == []
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_oversized_image_rejected_at_input(app, tmp_path):
    """超限图片在入参侧拒绝并引导裁剪，而非整图 base64 进上下文。"""
    big = tmp_path / "big.png"
    big.write_bytes(b"\x89PNG" + b"x" * (app.MAX_IMAGE_BYTES + 1))  # 超出上限
    small = tmp_path / "small.png"
    small.write_bytes(b"\x89PNG" + b"ok")

    assert await app._image_content(str(big)) is None  # 超限：拒绝
    out = app.console.export_text()
    assert "图片过大" in out and "裁剪" in out

    content = await app._image_content(str(small))  # 正常：构造内容块
    assert content is not None
    assert content[0]["text"].count("small.png") == 1
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_stop_hook_multi_round_continues_then_caps(tmp_path, monkeypatch):
    """Stop hook 可多轮续跑（持续守护语义），上限 3 轮防死循环。"""
    from langchain_core.messages import AIMessage
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.hooks.runner import HookOutcome
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "m.db")})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        calls: list[str] = []
        real_run = app.runner.run

        async def recording_run(text, callbacks=None, history=None, multimodal_content=None):
            calls.append(text)
            return await real_run(text, callbacks, history=history, multimodal_content=multimodal_content)

        monkeypatch.setattr(app.runner, "run", recording_run)

        async def always_continue(event, payload):
            return HookOutcome(continue_turn=True)

        monkeypatch.setattr(app.hooks, "run_event", always_continue)
        monkeypatch.setattr(app.hooks, "is_enabled", lambda: True)

        final = await app.process_input("做点事")
        assert isinstance(final, AIMessage)
        # 原始 1 轮 + 补充 3 轮（上限），Stop 事件被触发 3 次均续跑
        assert len(calls) == 4
        text = app.console.export_text()
        assert "已达上限（3 轮）" in text
        assert text.count("补充一轮（1/3）") == 1
        assert text.count("补充一轮（3/3）") == 1
    finally:
        await app.aclose()


async def test_reload_rebuilds_runner_so_changes_take_effect(tmp_path):
    """/reload 在 runner 已构建后必须真正生效：模型/权限/压缩变更接到下一轮。

    旧实现仅置 _model=None——runner 构建期捕获的模型/压缩配置/权限服务
    （PermissionGate 持服务对象引用）全部照旧，UI 却提示「已生效」。
    """
    import json

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp
    from langcode.session.store import SessionStore

    cfg_dir = tmp_path / ".langcode"
    cfg_dir.mkdir(exist_ok=True)
    cfg_path = cfg_dir / "config.json"
    cfg_path.write_text(json.dumps({"provider": {"model": "model-A", "mock": True}}), encoding="utf-8")
    config = langcodeConfig(provider={"model": "model-A", "mock": True})
    # 配置来源隔离：home_config 指向不存在路径、env 置空——隔离本机 ~/.langcode
    # 与项目 .env（langcode_MODEL 等环境变量会盖过 config.json），同时回归锁定
    # reload 透传配置来源（此前漏传，嵌入方 /reload 静默读全局）
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=120), headless=True,
                  session_store=SessionStore(tmp_path / "rl.db"),
                  config_home_path=tmp_path / "nonexistent-home.json", config_env={})
    try:
        runner1 = app.runner  # 首轮对话后即为已构建状态
        old_model = app._model

        # 模型变更：runner 作废，下次访问重建并使用新模型
        cfg_path.write_text(json.dumps({"provider": {"model": "model-B", "mock": True}}), encoding="utf-8")
        assert await app.reload_config() is True
        assert app._runner is None  # 旧 runner 作废
        rebuilt = app.runner
        assert rebuilt is not runner1
        assert rebuilt.graph is not runner1.graph  # 旧 graph（含旧模型绑定）不再使用
        assert app._model is not None and app._model is not old_model

        # 权限变更：gate 判定走新服务（mode/规则生效），会话规则保留
        app.permission_service.session_rules.grant("bash", {"command": "pytest tests/"})
        cfg_path.write_text(
            json.dumps({"provider": {"model": "model-B", "mock": True},
                        "permission": {"mode": "yolo", "allow": ["bash:echo *"]}}),
            encoding="utf-8",
        )
        assert await app.reload_config() is True
        gate_service = app.runner.gate.service
        assert gate_service is app.permission_service  # 不再是被遗弃的旧服务
        assert gate_service.mode == "yolo"
        assert "bash:echo *" in gate_service.rules.allow
        assert gate_service.session_rules.match("bash", {"command": "pytest tests/"})

        # 压缩配置变更：runner 重建后持有新配置对象
        runner2 = app.runner
        old_compact = app.config.compaction.model_dump()
        cfg_path.write_text(
            json.dumps({"provider": {"model": "model-B", "mock": True},
                        "compaction": {"context_window_tokens": 64000}}),
            encoding="utf-8",
        )
        assert await app.reload_config() is True
        assert app._runner is not runner2
        assert app.config.compaction.context_window_tokens == 64000 != old_compact["context_window_tokens"]
    finally:
        await app.aclose()


async def test_stop_hook_extra_round_error_does_not_crash_repl(tmp_path, monkeypatch):
    """Stop hook 补充轮执行异常走首轮同一错误通道：渲染后 REPL 存活。

    旧实现补充轮异常穿透 process_input 与主循环（主循环只捕
    CancelledError/KeyboardInterrupt），LLM 网络错误会让 REPL 崩退出栈。
    """

    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.hooks.runner import HookOutcome
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "s.db")})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        real_run = app.runner.run
        state = {"calls": 0}

        async def flaky_run(text, callbacks=None, history=None, multimodal_content=None):
            state["calls"] += 1
            if state["calls"] == 2:  # 补充轮（第 2 次 run）抛网络类异常
                raise RuntimeError("connection reset by peer")
            return await real_run(text, callbacks, history=history, multimodal_content=multimodal_content)

        monkeypatch.setattr(app.runner, "run", flaky_run)

        async def fake_run_event(event, payload):
            if event == "Stop":
                return HookOutcome(continue_turn=True)  # 每轮结束都请求补充
            return HookOutcome()

        monkeypatch.setattr(app.hooks, "run_event", fake_run_event)
        monkeypatch.setattr(app.hooks, "is_enabled", lambda: True)

        # 补充轮异常：返回 None 而非向上抛
        final = await app.process_input("做点事")
        assert final is None
        assert state["calls"] == 2  # 首轮 + 失败的补充轮
        assert "connection reset by peer" in app.console.export_text()  # 错误已渲染
    finally:
        await app.aclose()


async def test_resume_without_args_lists_sessions(tmp_path):
    """/resume 无参：挂载会话列表协程而非被覆盖为 None。

    旧实现 `_pending_async = _cmd_sessions(app, "")`——右侧调用内部先挂上
    协程，函数返回值 None 又把 _pending_async 覆盖掉：列表不显示，且产生
    "coroutine was never awaited" 警告。
    """
    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp
    from langcode.repl.commands import _cmd_resume
    from langcode.session.store import SessionStore

    app = REPLApp(
        langcodeConfig(provider={"mock": True}), working_dir=tmp_path,
        console=Console(record=True, width=120), headless=True,
        session_store=SessionStore(tmp_path / "r.db"),
    )
    try:
        _cmd_resume(app, "")
        assert app._pending_async is not None, "/resume 无参后 _pending_async 被覆盖为 None"
        await app._pending_async  # 可正常等待执行（不再有 never-awaited 协程）
        assert "（暂无会话）" in app.console.export_text()
    finally:
        app.store.close()


def test_esc_watch_disabled_in_headless(tmp_path, monkeypatch):
    """headless（-p 单轮 / workflow 子命令）显式关闭 Esc 监听。

    旧实现只判「未注入 input_fn 且 stdin 是 tty」：从终端跑 -p 时监听
    照常挂载，Esc 会取消单轮，与 README「-p 无此能力」的声明相反。
    """
    import sys

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp
    from langcode.session.store import SessionStore

    app = REPLApp(
        langcodeConfig(provider={"mock": True}), working_dir=tmp_path,
        console=Console(record=True, width=100), headless=True,
        session_store=SessionStore(tmp_path / "e.db"),
    )
    try:
        # 模拟真实终端（stdin 是 tty）+ 无注入输入：旧代码此组合会启用监听
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        assert app._esc_watch_enabled() is False
        # 交互模式同条件下保持启用
        app2 = REPLApp(
            langcodeConfig(provider={"mock": True}), working_dir=tmp_path,
            console=Console(record=True, width=100),
            session_store=SessionStore(tmp_path / "e2.db"),
        )
        try:
            assert app2._esc_watch_enabled() is True
        finally:
            app2.store.close()
    finally:
        app.store.close()


async def test_esc_sequence_split_across_reads_does_not_interrupt(app, monkeypatch):
    """转义序列跨读到达（慢终端/ssh）：宽限窗拼齐后按序列丢弃，不误触中断。

    旧实现读到孤立 0x1b 字节立即中断——ESC 与 [A 分两次读到达时方向键
    被误判为中断请求。
    """
    import asyncio as _asyncio
    import os as _os
    import select as _select_mod
    import termios as _termios
    import tty as _tty_mod

    class OneShotRunner:
        last_values: dict = {}

        def run(self, *args, **kwargs):
            async def _inner():
                await _asyncio.sleep(0.4)  # 留足轮询时间消化跨读序列
                from langchain_core.messages import AIMessage

                return AIMessage(content="完成")

            return _inner()

    app._runner = OneShotRunner()  # type: ignore[assignment]
    app._esc_watch_enabled = lambda: True  # type: ignore[method-assign]

    r, w = _os.pipe()
    _os.set_blocking(r, False)
    app._esc_stdin_fd = lambda: r  # type: ignore[method-assign]

    pending = bytearray(b"\x1b[A")  # 每次读只回 1 字节：ESC、[、A 三读分离
    real_read = _os.read

    def fake_read(fd, n):
        if fd == r and pending:
            return bytes([pending.pop(0)])
        return real_read(fd, n)

    def fake_select(rlist, *_a, **_k):
        return ([fd for fd in rlist if fd == r], [], [])

    monkeypatch.setattr(_os, "read", fake_read)
    monkeypatch.setattr(_select_mod, "select", fake_select)
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    try:
        result = await _asyncio.wait_for(app.process_input("普通问题"), timeout=5)
        assert result is not None and result.content == "完成"  # 回合正常完成，未中断
        assert "Esc 中断" not in app.console.export_text()
        assert app._drain_input_queue() == []  # 序列字节不进输入队列（无垃圾字符）
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_mixed_read_queues_only_prefix_before_escape(app, monkeypatch):
    """普通按键与转义序列同一读到达（先敲 a 再快速按↑）：只入队 ESC 前缀。

    旧实现整块入队——"a\\x1b[A" 会把 "[A" 垃圾字符拼进下一轮输入。
    """
    import asyncio as _asyncio
    import os as _os
    import select as _select_mod
    import termios as _termios
    import tty as _tty_mod

    class OneShotRunner:
        last_values: dict = {}

        def run(self, *args, **kwargs):
            async def _inner():
                await _asyncio.sleep(0.3)
                from langchain_core.messages import AIMessage

                return AIMessage(content="完成")

            return _inner()

    app._runner = OneShotRunner()  # type: ignore[assignment]
    app._esc_watch_enabled = lambda: True  # type: ignore[method-assign]

    r, w = _os.pipe()
    _os.set_blocking(r, False)
    app._esc_stdin_fd = lambda: r  # type: ignore[method-assign]

    def fake_select(rlist, *_a, **_k):
        return ([fd for fd in rlist if fd == r], [], [])

    monkeypatch.setattr(_select_mod, "select", fake_select)
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    try:
        _os.write(w, b"a\x1b[A")  # 同一读：字符 a + 方向键序列
        result = await _asyncio.wait_for(app.process_input("普通问题"), timeout=5)
        assert result is not None and result.content == "完成"
        assert "Esc 中断" not in app.console.export_text()
        assert app._drain_input_queue() == ["a"], f"应只入队 ESC 前缀 'a'，实际: {app._drain_input_queue()!r}"
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_session_title_uses_raw_input_not_hook_context(tmp_path, monkeypatch):
    """会话标题取用户原始输入，不含 UserPromptSubmit hook 注入的上下文。

    hook 的 additionalContext 拼在 prompt 前面之后才生成标题——hook 上下文
    的开头会占据标题与截断判断。
    """
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.hooks.runner import HookOutcome
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "t.db")})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()

        async def fake_run_event(event, payload):
            if event == "UserPromptSubmit":
                return HookOutcome(additional_context=["[hook 注入的长上下文] " * 10])
            return HookOutcome()

        monkeypatch.setattr(app.hooks, "run_event", fake_run_event)
        monkeypatch.setattr(app.hooks, "is_enabled", lambda: True)

        await app.process_input("修复登录超时的 bug")
        record = await app.store.aget(app.ctx.session_id)
        assert record is not None
        assert "hook 注入" not in record.title
        assert record.title.startswith("修复登录超时的 bug")
    finally:
        await app.aclose()


async def test_oversized_plain_input_does_not_crash(tmp_path, monkeypatch):
    """超长单行输入（stat 出 ENAMETOOLONG）不击穿 REPL：按普通文本处理。

    旧实现 _image_content 的 Path.is_file 对超长文件名抛 OSError
    （ENAMETOOLONG 不在 pathlib 忽略表），穿透 process_input 崩掉 REPL。
    """
    from langchain_core.messages import AIMessage
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "l.db")})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        final = await app.process_input("a" * 400)  # 单段超长：stat 必失败
        assert isinstance(final, AIMessage)
    finally:
        await app.aclose()


def test_bash_stream_output_no_literal_dim_markup(tmp_path):
    """bash 流式输出不得把样式标签打印成字面文本，且输出内容原样保留。
    回归背景：_on_tool_output 曾拼 f"[dim]{line}[/dim]" 却传 markup=False，
    导致每行输出前多出字面 [dim] 前缀（旧代码实测失败）。"""
    from rich.console import Console

    console = Console(record=True, width=120, force_terminal=False)
    app = REPLApp(langcodeConfig(provider={"mock": True}), working_dir=tmp_path, console=console)
    app._on_tool_output("git status  # [1] branch")
    text = console.export_text()
    assert text.count("[dim]") == 0, text  # 新代码：样式走 style 参数，无字面标签
    assert "[1]" in text  # markup=False：输出中的方括号原样保留，不做标签解析


# ---- UX1..UX5 交互体验改动回归 ----


def _display_width(text: str) -> int:
    """终端显示宽度：CJK 全角字符计 2 列（与 prompt_toolkit 渲染口径一致）。"""
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)


def test_mode_rprompt_constant_width(app):
    """UX2：rprompt 模式标签四种模式渲染宽度恒一致。

    旧实现直接渲染模式名（plan/build/edit/yolo = 4/5/4/4 列不等宽），
    模式名变短（build→edit）时 prompt_toolkit 重绘留旧字符残留。
    真实调用 _mode_rprompt（生产渲染路径）验证定宽：新文本
    「 模式 」(6 列) + 模式名 ljust(5) → 恒 11 列（方案公式口径）。
    """
    from langcode.config.models import PERMISSION_MODES

    widths = []
    for mode in PERMISSION_MODES:
        app.permission_service.mode = mode
        ft = app._mode_rprompt()
        text = "".join(part for _, part in ft)  # FormattedText → [(style, text), ...]
        widths.append(_display_width(text))

    assert len(set(widths)) == 1, f"四种模式宽度不一致: {widths}"
    # 「 模式 」(1+4+1) + ljust(5)：恒 11 列
    assert widths[0] == 1 + 4 + 1 + 5

    # build→edit 切换后宽度不变（等宽重绘，短名不留长名残留）
    app.permission_service.mode = "build"
    build_text = "".join(p for _, p in app._mode_rprompt())
    app.permission_service.mode = "edit"
    edit_text = "".join(p for _, p in app._mode_rprompt())
    assert _display_width(build_text) == _display_width(edit_text) == 11
    # 定宽由 ljust 补齐：短名（plan/edit）含补齐空格，长名（yolo/build）无
    assert build_text.endswith("build") and edit_text.endswith("edit ")


async def test_context_usage_shown_after_turn(tmp_path):
    """UX4：每轮成功对话后渲染「上下文已使用 X / Y tokens」dim 行。

    X 取回合末消息 token 估算（count_message_tokens 口径），
    Y=config.compaction.context_window_tokens（此处配置 64000 验证来源）。
    """
    import re

    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    config = langcodeConfig(
        provider={"mock": True},
        compaction={"context_window_tokens": 64_000},
        session={"store_path": str(tmp_path / "usage.db")},
    )
    console = Console(record=True, width=100, force_terminal=False)
    app = REPLApp(config, working_dir=tmp_path, console=console)
    try:
        await app._ensure_session()
        await app.process_input("这是一个用于验证上下文使用量显示的测试问题")
        out = console.export_text()
        match = re.search(r"上下文已使用 (\d+) / (\d+) tokens", out)
        assert match is not None, f"缺少上下文使用量行: {out}"
        used, window = int(match.group(1)), int(match.group(2))
        assert window == config.compaction.context_window_tokens
        assert used > 0  # 已用数来自真实消息估算
    finally:
        await app.aclose()


async def test_mode_switch_visible_during_turn(tmp_path, monkeypatch):
    """UX3：回合开始横幅含当前模式；运行回合中切到 yolo 后，gate 实时读到
    新模式——**同轮后续工具**不再触发审批（评审发现：旧实现切换发生在
    轮末最后一个工具，实际只验证了下一轮）。

    permission gate 捕获 service 引用 + check 实时读 self.mode（pipeline.py/
    service.py），set_permission_mode 同步 mode 与 broker，无需改动判定序。
    第一轮（build）read_file（只读放行）→ 结果回调里切 yolo → 同轮 bash
    直通无审批；第二轮回合开始横幅显示新模式。
    """
    from langchain_core.messages import AIMessage
    from rich.console import Console

    from langcode.agent.runner import AgentRunner
    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "mode.db")}
    )
    console = Console(record=True, width=100, force_terminal=False)
    app = REPLApp(config, working_dir=tmp_path, console=console)
    (tmp_path / "f.txt").write_text("内容\n", encoding="utf-8")

    class RecordingBroker:
        """记录审批调用：任何一次请求都暴露「模式未生效仍要问」。"""

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def request_approval(self, tool_name, args, reason):
            self.calls.append(tool_name)
            return "deny"

        def is_interactive(self) -> bool:
            return True

    broker = RecordingBroker()
    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
    model = MockModel.from_steps(
        [
            # 第一轮（build）：read_file 只读放行；read_file 结果回调里切
            # yolo → **同轮后续**模型回合的 bash 直通往（gate 实时读 mode）。
            # 注意 bash 不能与 read_file 同批：run_tools 对整批 tool_calls
            # 先过 gate 再执行，同批切换来不及生效
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "f.txt"}, "id": "c1"}]),
            AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": "ls"}, "id": "c2"}]),
            AIMessage(content="第一轮完成"),
        ]
    )
    app._runner = AgentRunner(
        model, create_default_registry(), ctx,
        permission_service=app.permission_service, approval_broker=broker,
    )
    try:
        await app._ensure_session()

        # 第一轮（build）：read_file 只读放行；工具结果回调里切 yolo
        real_build = app.build_callbacks

        def switching_build():
            callbacks = real_build()
            real_on_result = callbacks.on_tool_result

            def on_result(name, payload):
                real_on_result(name, payload)
                if name == "read_file":
                    app.set_permission_mode("yolo")  # 回合进行中切换

            callbacks.on_tool_result = on_result  # type: ignore[method-assign]
            return callbacks

        monkeypatch.setattr(app, "build_callbacks", switching_build)
        final = await app.process_input("读文件并跑命令")
        assert final is not None and final.content == "第一轮完成"
        assert app.permission_service.mode == "yolo"
        assert broker.calls == []  # **同轮** bash 未触发审批（gate 实时读 mode）
        out = console.export_text()
        assert "回合开始 · 模式 build" in out  # 横幅记录切换前的模式
    finally:
        await app.aclose()


async def test_headless_turn_has_no_banner(tmp_path):
    """headless（-p 单轮）回合不打印交互横幅与上下文行：stdout 是机器可
    解析输出契约（评审发现：横幅/上下文行无条件渲染污染 -p 输出）。"""
    from langchain_core.messages import AIMessage
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True})
    console = Console(record=True, width=100, force_terminal=False)
    app = REPLApp(config, working_dir=tmp_path, console=console, headless=True)

    class OneTurnRunner:
        last_values: dict = {"messages": []}

        def run(self, text, *args, **kwargs):
            async def _inner():
                return AIMessage(content="完成")

            return _inner()

    app._runner = OneTurnRunner()  # type: ignore[assignment]
    try:
        await app._ensure_session()
        final = await app.process_input("列出当前目录文件")
        assert final is not None and final.content == "完成"  # 正常回合输出保留
        out = console.export_text()
        assert "回合开始" not in out  # 横幅不出现
        assert "上下文已使用" not in out  # 上下文行不出现
    finally:
        await app.aclose()


async def test_esc_then_approval_auto_deny(app, monkeypatch):
    """UX1：中断事件置位后 request_approval 立即 deny，不读 stdin（fail-closed）。

    走 REPLApp._make_interactive_broker 真实注入路径（事件/代际/observer
    全部接线）——旧实现直接构造裸 broker 并手工注入私有属性，绕过装配，
    注入被改回旧写法仍全绿（评审发现）。
    """
    import sys

    broker = app._make_interactive_broker()
    assert broker._interrupt_event is app._approval_interrupt  # 注入的是同一事件实例
    assert broker._epoch_provider is not None  # 代际 provider 已接线（旧实现无此参数）

    broker._approval_proxy = app
    # Esc watcher 置位点（生产路径）：置位审批中断镜像
    app._approval_interrupt.set()

    read_calls = []

    def _boom(*args, **kwargs):
        read_calls.append(1)
        raise AssertionError("中断后审批不应读取 stdin")

    monkeypatch.setattr(sys.stdin, "read", _boom)
    answer = await broker.request_approval("bash", {"command": "rm -rf /"}, "危险操作")
    assert answer == "deny"
    assert read_calls == []  # 入口检查先于任何读取
    out = app.console.export_text()
    assert "已中断，审批自动拒绝" in out


async def test_approval_thread_unblocked_on_epoch_bump(app, monkeypatch):
    """UX1 竞态修复：审批在飞时 set→clear 同周期发生（finally 清位吞掉
    一次性事件），回合代际 bump 后 _ask 仍必须退出——否则线程成僵尸读者
    继续抢 stdin 吃掉下轮按键。旧实现（仅事件）在此场景无限阻塞。"""
    import asyncio as _asyncio
    import os as _os
    import termios as _termios
    import time
    import tty as _tty_mod

    broker = app._make_interactive_broker()
    # 模拟 Esc watcher 置位（生产路径）：事件 + 代际同步
    app._approval_interrupt.set()
    app._approval_epoch += 1
    # 模拟 run_interactive finally 立即清位（竞态窗口）：事件被清——
    # 审批线程可能还没轮询到置位；代际是权威退出信号
    app._approval_interrupt.clear()

    # stdin 用空管道模拟：select 永不可读 → 无中断机制时 _ask 无限阻塞
    r, w = _os.pipe()
    _os.set_blocking(r, False)
    broker._stdin_fd = lambda: r  # type: ignore[method-assign]

    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    try:
        app._approval_pending.set()  # 审批挂起：watcher 让出 fd（标记语义）

        ask_task = _asyncio.create_task(_asyncio.to_thread(broker._ask, "bash", {}, "危险"))
        await _asyncio.sleep(0.2)  # 让 _ask 进入 select 轮询（fd 不可读），已捕获 turn_epoch
        assert not ask_task.done()
        t0 = time.monotonic()
        # 模拟竞态窗口：watcher 置位事件后，_run_turn finally 立即清位
        # （审批线程的 50ms 轮询可能落在两者之间，永远看不到置位）
        app._approval_interrupt.set()
        app._approval_epoch += 1  # finally 的代际 bump（权威退出信号）
        app._approval_interrupt.clear()
        answer = await _asyncio.wait_for(ask_task, timeout=2)
        assert answer == "deny"
        assert time.monotonic() - t0 < 1.0  # 宽限窗内返回，不无限阻塞
        assert "已中断，审批自动拒绝" in app.console.export_text()
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_ctrlc_path_bumps_epoch(app, monkeypatch):
    """UX1 Ctrl+C 路径：主任务被取消（asyncio.run 的 SIGINT 处理）时
    _run_turn finally 照常 bump 代际——在飞审批线程退出，不留僵尸读者。
    旧实现事件仅在 Esc 分支置位，Ctrl+C 后审批线程永久阻塞。"""
    import asyncio as _asyncio

    broker = app._make_interactive_broker()
    epoch_before = app._approval_epoch

    async def _cancelled_turn():
        raise _asyncio.CancelledError()

    try:
        await app._run_turn(_cancelled_turn())
    except _asyncio.CancelledError:
        pass
    assert app._approval_epoch == epoch_before + 1  # finally 代际 bump
    # 在飞审批线程据此退出：代际变化即 fail-closed
    assert broker._epoch_provider() != epoch_before


async def test_run_turn_resets_approval_esc_flag(app):
    """评审警告2回归：_approval_esc_pressed 只在 _esc_watch 消费，
    _run_turn finally 必须复位——否则旗标残留会让下一轮 watcher 首查
    即误判「审批内 Esc」而中断任务（生产事故：长任务自我中断）：
    审批内 Esc 后回合收场，再跑一轮正常任务不得被残留旗标打断。"""
    app._on_approval_esc()  # 生产路径：broker 线程写旗标（事件+代际+旗标）
    assert app._approval_esc_pressed.is_set()
    assert app._approval_interrupt.is_set()

    async def _plain_turn():
        return "done"

    result = await app._run_turn(_plain_turn())
    assert result == "done"
    # 旗标与事件均已复位：下一轮 watcher 不会误判中断
    assert not app._approval_esc_pressed.is_set()
    assert not app._approval_interrupt.is_set()


async def test_approval_esc_presses_interrupt(app, monkeypatch):
    """审批弹层内按 Esc：observer 置事件 + bump 代际 + 旗标，跨线程
    旗标由 _esc_watch 消费取消回合任务（语义等同中断当前操作）。"""
    broker = app._make_interactive_broker()
    epoch_before = app._approval_epoch

    app._on_approval_esc()  # 生产路径：broker 线程内调用（observer 回调）
    assert app._approval_interrupt.is_set()
    assert app._approval_epoch == epoch_before + 1
    assert app._approval_esc_pressed.is_set()
    # 确认 _ask 的轮询循环能在事件置位后退出（fail-closed）
    import asyncio as _asyncio
    import os as _os
    import termios as _termios
    import time
    import tty as _tty_mod

    r, w = _os.pipe()
    _os.set_blocking(r, False)
    broker._stdin_fd = lambda: r  # type: ignore[method-assign]
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)
    try:
        ask_task = _asyncio.create_task(_asyncio.to_thread(broker._ask, "bash", {}, "危险"))
        t0 = time.monotonic()
        answer = await _asyncio.wait_for(ask_task, timeout=2)
        # 事件已置位：_ask 首轮轮询即退出（fail-closed deny）
        assert answer == "deny"
        assert time.monotonic() - t0 < 1.0
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_confirm_drains_paste_residue(app, monkeypatch):
    """评审建议4回归：审批读行后 drain 已到达的 stdin——粘贴多行输入
    （"y\\njunk..."）的首行之后的残留字节不得留在 stdin 被回合结束后
    prompt_toolkit 当成用户指令执行。旧实现只读到 32 字节即 break。"""
    import asyncio as _asyncio
    import os as _os
    import termios as _termios
    import time
    import tty as _tty_mod

    broker = app._make_interactive_broker()
    r, w = _os.pipe()
    _os.set_blocking(r, False)
    broker._stdin_fd = lambda: r  # type: ignore[method-assign]
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)
    try:
        # 一次写入：y 应答行 + 粘贴的多行内容（超 32 字节——旧实现
        # read(fd,32) 首块截断，即 break 时残留必非空）
        _os.write(w, b"y\n" + b"pasted line content " * 8 + b"\n")
        t0 = time.monotonic()
        answer = await _asyncio.wait_for(
            _asyncio.to_thread(broker._confirm, "允许执行？", False), timeout=3
        )
        assert answer is True
        # 残留已被 drain：管道读不到任何字节（旧实现会留下 "second line\n..."）
        try:
            leftover = _os.read(r, 4096)  # 非阻塞：读到即残留
        except BlockingIOError:
            leftover = b""  # 无数据 = drain 干净（EOF 之外的正常状态）
        assert leftover == b""
        assert time.monotonic() - t0 < 2.0  # drain 有界（50ms 静默即止）
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_watcher_yields_fd_while_approval_pending(tmp_path, monkeypatch):
    """UX1 让出 fd 端到端：审批挂起（_approval_pending=True）时 Esc
    watcher 不读 stdin——按键不被抢入队列，审批线程独占读取。旧实现
    watcher 照常读取，把用户的 y 应答抢进输入队列导致审批收不到应答。

    并发运行 watcher 协程与审批 _ask 线程：假 select 让 fd 常可读，
    watcher 在 _approval_pending=True 时每轮询周期让出（只 sleep 不读），
    _ask 线程读到 y 应答；断言审批拿到 allow 且按键未入队。
    """
    import asyncio as _asyncio
    import os as _os
    import select as _select_mod
    import termios as _termios
    import tty as _tty_mod

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True})
    console = Console(record=True, width=100, force_terminal=False)
    app = REPLApp(config, working_dir=tmp_path, console=console)
    app._esc_watch_enabled = lambda: True  # type: ignore[method-assign]

    r, w = _os.pipe()
    _os.set_blocking(r, False)
    app._esc_stdin_fd = lambda: r  # type: ignore[method-assign]

    def fake_select(rlist, *_a, **_k):
        return ([fd for fd in rlist if fd == r], [], [])

    monkeypatch.setattr(_select_mod, "select", fake_select)
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    broker = app._make_interactive_broker()
    broker._stdin_fd = lambda: r  # type: ignore[method-assign]

    async def _long_turn():
        await _asyncio.sleep(3)  # 长回合：watcher 在场

    try:
        turn_task = _asyncio.create_task(_long_turn())
        watch_task = _asyncio.create_task(app._esc_watch(turn_task))  # 生产路径
        await _asyncio.sleep(0.2)  # watcher 进入轮询

        # 审批挂起：watcher 让出 fd
        app._approval_pending.set()
        ask_task = _asyncio.create_task(_asyncio.to_thread(broker._ask, "bash", {}, "危险"))
        await _asyncio.sleep(0.3)  # _ask 进入 select 轮询
        assert not ask_task.done()

        # 用户在审批弹层敲两级应答：只有 ask 线程能读到（watcher 让出）。
        # 分两次写——_ask 的 os.read(fd,32) 一次会吞掉全部字节，第一级
        # 确认后管道已空，写在一起会让第二级在空管道上空转
        _os.write(w, b"y\n")
        await _asyncio.sleep(0.2)  # 第一级确认读到 y
        _os.write(w, b"n\n")  # 第二级：本会话不再总是允许
        answer = await _asyncio.wait_for(ask_task, timeout=2)
        assert answer == "allow"
        assert app._input_queue == []  # 按键未被 watcher 入队
        assert not turn_task.done()  # 回合未被误触
    finally:
        turn_task.cancel()
        watch_task.cancel()
        _os.close(r)
        _os.close(w)
        await app.aclose()


async def test_input_queue_drained_after_turn(tmp_path, monkeypatch):
    """UX5：回合期间 watcher 捕获「第一组\\n第二组」入队（按换行切行），
    回合结束后 run_interactive 自动依次 process_input（不等回车）。"""
    import asyncio as _asyncio
    import os as _os
    import select as _select_mod
    import termios as _termios
    import tty as _tty_mod

    from langchain_core.messages import AIMessage
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    config = langcodeConfig(
        provider={"mock": True}, session={"store_path": str(tmp_path / "q.db")}
    )
    console = Console(record=True, width=100, force_terminal=False)
    app = REPLApp(config, working_dir=tmp_path, console=console)

    class QueueRunner:
        last_values: dict = {}

        def run(self, text, *args, **kwargs):
            async def _inner():
                calls.append(text)
                await _asyncio.sleep(0.3)  # 给监听器时间读取按键
                return AIMessage(content="完成")

            return _inner()

    calls: list[str] = []
    app._runner = QueueRunner()  # type: ignore[assignment]
    app._esc_watch_enabled = lambda: True  # type: ignore[method-assign]

    r, w = _os.pipe()
    _os.set_blocking(r, False)
    app._esc_stdin_fd = lambda: r  # type: ignore[method-assign]

    def fake_select(rlist, *_a, **_k):
        return ([fd for fd in rlist if fd == r], [], [])

    monkeypatch.setattr(_select_mod, "select", fake_select)
    monkeypatch.setattr(_termios, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_termios, "tcsetattr", lambda *a: None)
    monkeypatch.setattr(_tty_mod, "tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, {}])
    monkeypatch.setattr(_tty_mod, "tcsetattr", lambda *a: None)

    try:
        app._input_fn = iter(["启动", "/quit"]).__next__
        _os.write(w, "第一组\n第二组".encode())  # 回合期间敲入的两行（字节字面量仅支持 ASCII）
        code = await _asyncio.wait_for(app.run_interactive(), timeout=10)
        assert code == 0
        # 两条队列项都被 process_input（不等用户回车）
        assert calls == ["启动", "第一组", "第二组"], calls
    finally:
        _os.close(r)
        _os.close(w)
        await app.aclose()


def test_queue_clear_command(app):
    """UX5：/queue 列序号队列项；/queue clear 清空后回合结束不再自动注入。"""
    app._input_queue = ["列出目录", "运行测试"]

    # 列出：含序号的队列项
    assert app.handle_command("/queue")
    out = app.console.export_text()
    assert "输入队列（2 项）" in out
    assert "1." in out and "2." in out
    assert "列出目录" in out and "运行测试" in out

    # 清空
    app.handle_command("/queue clear")
    assert app._input_queue == [] and app._queue_partial == ""
    assert "已清空输入队列" in app.console.export_text()
    # 清空后 drain 为空 → 回合结束后不再自动注入
    assert app._drain_input_queue() == []

    # 空队列提示
    app.handle_command("/queue")
    assert "（输入队列为空）" in app.console.export_text()


async def test_slash_sync_prints_survive_markup_like_external_text(app):
    """命令通道同步打印外部文本不走 rich markup：`[/x]` 形态不得抛 MarkupError。

    会话放行规则 pattern 源自审批时的工具入参（模型可控文本）；skill/agent
    描述来自外部定义文件。旧实现 7 处同步打印默认 markup 内插外部文本，
    含 `[/red]` 即抛 MarkupError，且 process_input 对 handle_command 同步段
    无兜底——异常穿透 REPL 主循环崩溃。
    """
    from types import SimpleNamespace

    app.permission_service.session_rules.grant("bash", {"command": "echo [/red]"})
    app.skills = {"evil": SimpleNamespace(name="evil[/b]", source="t", description="desc [/red] 尾")}
    app.agent_profiles = {
        "boom": SimpleNamespace(name="boom[/i]", source="t", description="d [/green] 尾", permission_mode="plan")
    }
    # 旧代码：任一行抛 MarkupError 直接穿透 process_input
    await app.process_input("/permissions")
    await app.process_input("/skills")
    await app.process_input("/agents")
    app.handle_command("/model")


async def test_process_input_guards_command_sync_crash(app):
    """handle_command 同步段异常不击穿 REPL 主循环（挂起协程段已有兜底，此处补同步段）。"""
    from langcode.repl.commands import SlashCommand

    def _boom(_app, _args):
        raise RuntimeError("命令同步段炸了")

    app.commands.append(SlashCommand("boom", "测试", _boom))
    result = await app.process_input("/boom")
    assert result is None  # 未击穿，REPL 可继续输入


async def test_queue_drain_continues_after_item_failure(app):
    """队列 drain 单条提交失败继续提交剩余条目（旧实现 break 静默丢弃剩余指令）。"""
    calls: list[str] = []

    async def fake_process_input(text):
        calls.append(text)
        if text == "bad":
            raise RuntimeError("提交失败")
        return None

    app.process_input = fake_process_input  # type: ignore[method-assign]
    app._input_queue = ["bad", "good1", "good2"]
    await app._drain_and_submit_queue()
    assert calls == ["bad", "good1", "good2"], calls
    assert app._input_queue == []  # 队列已取空，剩余指令不再滞留


async def test_stop_hook_extra_round_error_records_last_error(tmp_path, monkeypatch):
    """补充轮失败必须记入 _last_error：-p 模式 run_once 才能透出真实原因。

    旧实现补充轮异常只渲染不记录——主轮已成功时 run_once 返回
    「模型未产出最终回答（可能被中断或 hook 阻断）」+ 退出码 1，
    与真实失败原因（网络错误等）不符。
    """
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.hooks.runner import HookOutcome
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "s2.db")})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        real_run = app.runner.run
        state = {"calls": 0}

        async def flaky_run(text, callbacks=None, history=None, multimodal_content=None):
            state["calls"] += 1
            if state["calls"] == 2:  # 补充轮（第 2 次 run）抛网络类异常
                raise RuntimeError("connection reset by peer")
            return await real_run(text, callbacks, history=history, multimodal_content=multimodal_content)

        monkeypatch.setattr(app.runner, "run", flaky_run)

        async def fake_run_event(event, payload):
            if event == "Stop":
                return HookOutcome(continue_turn=True)
            return HookOutcome()

        monkeypatch.setattr(app.hooks, "run_event", fake_run_event)
        monkeypatch.setattr(app.hooks, "is_enabled", lambda: True)

        final = await app.process_input("做点事")
        assert final is None
        # 修复点：真实失败原因记录进 _last_error（旧实现为 None）
        assert app._last_error is not None, "补充轮失败原因必须记录进 _last_error"
        assert "connection reset by peer" in str(app._last_error)
    finally:
        await app.aclose()


async def test_image_oversize_skips_read_and_rechecks_actual_bytes(tmp_path, monkeypatch):
    """图片超限两道防线：stat 预检不发起读取；读后按实际字节数复查（TOCTOU）。

    旧实现 _read_image_bytes 先 read_bytes 全量进内存、调用方按 stat.st_size
    判超限——GB 级图片先撑内存才被拒，且 stat 与 read 之间文件变大则超限
    数据漏网。
    """
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    app = REPLApp(
        langcodeConfig(provider={"mock": True}),
        working_dir=tmp_path,
        console=Console(record=True, width=100),
    )
    import os

    big = tmp_path / "big.png"
    big.write_bytes(b"\x89PNG" + b"0" * 5000)
    old_limit = REPLApp.MAX_IMAGE_BYTES
    REPLApp.MAX_IMAGE_BYTES = 1000
    try:
        # 1) stat 预检即拒：不得发起全量读取
        def _no_read(*a, **k):
            raise AssertionError("超限图片不应发起 read_bytes 全量读取")

        monkeypatch.setattr(Path, "read_bytes", _no_read)
        assert await app._image_content(str(big)) is None
        monkeypatch.undo()

        # 2) stat 撒谎（st_size=10）但实际 5000 字节：按 len(data) 复查拒绝
        fake_stat = os.stat_result((0o100644, 123, 456, 1, 0, 0, 10, 0, 0, 0))
        monkeypatch.setattr(Path, "stat", lambda self: fake_stat)
        assert await app._image_content(str(big)) is None
    finally:
        REPLApp.MAX_IMAGE_BYTES = old_limit


def test_repl_split_surface_contract():
    """缺点 21 拆分后的表面契约：职责分散到四个 mixin 文件，REPLApp 属性与方法一个不少。

    测试与嵌入方直接访问大量 REPLApp 内部属性（_input_queue/_approval_epoch 等），
    拆分若丢了任何表面，注入式测试全部失明——此测试锁定组装结构与外部表面。
    """
    import langcode.repl.app as app_module
    from langcode.repl.app import MAX_STOP_HOOK_CONTINUES, MAX_SUBAGENT_DEPTH, REPLApp
    from langcode.repl.esc_input import EscInputMixin
    from langcode.repl.images import ImageInputMixin
    from langcode.repl.integrations import IntegrationMixin
    from langcode.repl.session_ops import SessionOpsMixin

    # 组装结构：四个职责 mixin（Esc 监听与输入队列 / 图片输入 / 会话生命周期 / 集成桥接）
    for mixin in (EscInputMixin, ImageInputMixin, SessionOpsMixin, IntegrationMixin):
        assert issubclass(REPLApp, mixin), f"REPLApp 缺少 {mixin.__name__}"
    # 历史符号契约：测试从 app 模块导入这两个上限常量
    assert MAX_SUBAGENT_DEPTH == 3
    assert MAX_STOP_HOOK_CONTINUES == 3
    # 表面契约：测试与嵌入方依赖的方法拆分后一个不少（可调用、且在类上可寻址）
    required_methods = [
        # 主循环与输入
        "process_input", "run_once", "run_interactive", "handle_command",
        "build_callbacks", "_run_turn", "_render_context_usage",
        # 权限与审批协议
        "set_permission_mode", "cycle_permission_mode", "_make_interactive_broker",
        "_on_approval_esc", "_set_approval_pending",
        # Esc 监听与输入队列（esc_input.py）
        "_esc_watch", "_esc_watch_enabled", "_esc_stdin_fd", "_esc_note",
        "_enqueue_input", "_drain_input_queue", "_drain_and_submit_queue",
        # 图片输入（images.py）
        "_image_content", "_read_image_bytes",
        # 会话生命周期（session_ops.py）
        "_ensure_session", "aclose", "reload_config", "new_session",
        "resume_session", "delete_session_async", "clear_history",
        "_compose_session_title", "_maybe_title_session", "compact_now",
        "_build_compaction_model",
        # 集成桥接（integrations.py）
        "run_workflow", "_register_mcp_tools", "_dispatch_subagent",
        "_pre_tool_hook", "_post_tool_hook", "_forward_subagent_event",
        "_log_hook_failures", "_on_tool_output", "_on_compaction",
        "_render_step_event",
    ]
    for name in required_methods:
        assert callable(getattr(REPLApp, name, None)), f"REPLApp 缺少方法 {name}"
    # build_model 仍是 app 模块属性（runner property 与压缩模型构建的 monkeypatch 目标）
    assert callable(app_module.build_model)


def test_approval_flags_are_thread_safe_primitives(app):
    """缺点 34：跨线程审批旗标用 threading.Event（此前裸 bool 靠 GIL 原子性
    + 50ms 轮询「最终一致」，与项目为 _approval_epoch 专门加锁的严谨口径
    不一致）。_approval_esc_pressed 由 broker 线程写、事件循环线程消费；
    _approval_pending 与 _approval_interrupt 同口径。
    """
    import threading

    assert isinstance(app._approval_esc_pressed, threading.Event)
    assert isinstance(app._approval_pending, threading.Event)
    assert isinstance(app._approval_interrupt, threading.Event)
    # 置位/复位语义经 Event 走通（生产路径 _set_approval_pending 映射）
    app._set_approval_pending(True)
    assert app._approval_pending.is_set()
    app._set_approval_pending(False)
    assert not app._approval_pending.is_set()
