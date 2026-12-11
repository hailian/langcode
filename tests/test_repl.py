"""REPL 应用与命令测试（MockModel 全离线）。"""

import pytest
from langchain_core.messages import AIMessage
from rich.console import Console

from langcode.config.models import langcodeConfig
from langcode.llm.mock import MockModel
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
    assert app.handle_command("/nope")  # 已处理：打印未知提示
    assert not app.handle_command("普通输入")


def test_command_quit_and_clear(app):
    app.handle_command("/quit")
    assert app.request_quit
    app.request_quit = False
    app.history = ["x"]
    app.handle_command("/clear")
    assert app.history == []


async def test_run_once_returns_final_text(app):
    from langcode.agent.runner import AgentRunner
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    # 直接构造 mock runner 注入，避免依赖惰性构建路径
    ctx = ToolContext(working_dir=app.ctx.working_dir, session_id="t", extra={"todo_store": []})
    app._runner = AgentRunner(MockModel.reply("这是最终答案"), create_default_registry(), ctx)
    text = await app.run_once("说点什么")
    assert text == "这是最终答案"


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
        Inspect.from_steps(
            [AIMessage(content="第一次回答"), AIMessage(content="第二次回答")]
        ),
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
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "f.txt"}, "id": "c1"}]),
            AIMessage(content="读完了"),
        ]
    )
    app._runner = AgentRunner(model, create_default_registry(), ctx)
    await app.process_input("读文件")
    recorded = app.console.export_text()
    assert "read_file" in recorded


async def test_command_model_and_tools(app):
    app.handle_command("/model")
    app.handle_command("/tools")
    out = app.console.export_text()
    assert "glm-4.7" in out and "mock" in out
    assert "bash" in out
