"""会话持久化测试：SessionStore CRUD、checkpointer 跨轮、REPL 恢复。"""

import pytest

from langcode.config.models import langcodeConfig
from langcode.session.store import SessionStore

# ---- SessionStore ----

def test_session_store_crud(tmp_path):
    store = SessionStore(tmp_path / "s.sqlite3")
    record = store.create_session("sess1", "第一会话", "/tmp", "glm-4.7")
    assert record.id == "sess1" and record.title == "第一会话"
    store.create_session("sess2", "第二会话", "/tmp", "glm-4.7")
    assert len(store.list_sessions()) == 2
    store.touch("sess1", title="改名后")
    got = store.get("sess1")
    assert got.title == "改名后"
    assert store.find("sess") is None  # 前缀命中两条 → None
    assert store.find("sess1").id == "sess1"
    assert store.delete("sess2")
    assert store.get("sess2") is None
    store.close()


def test_find_prefix_unique(tmp_path):
    store = SessionStore(tmp_path / "s.sqlite3")
    store.create_session("aaaa1111", "A", "", "")
    store.create_session("bbbb2222", "B", "", "")
    assert store.find("aaaa").title == "A"
    assert store.find("zzzz") is None
    store.close()


# ---- checkpointer 跨轮持久化 ----

async def test_checkpointer_carries_history_across_runs(tmp_path):
    """同一 thread 两次运行：第二次模型输入应包含第一轮消息。"""
    import aiosqlite
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from langcode.agent.runner import AgentRunner
    from langcode.llm.mock import MockModel
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    seen = []

    class Inspect(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    db_path = tmp_path / "cp.sqlite3"
    db = await aiosqlite.connect(db_path)
    saver = AsyncSqliteSaver(db)
    await saver.setup()
    ctx = ToolContext(working_dir=tmp_path, session_id="sess1", extra={"todo_store": []})
    model = Inspect.from_steps([AIMessage(content="第一答"), AIMessage(content="第二答")])
    runner = AgentRunner(model, create_default_registry(), ctx, thread_id="sess1", checkpointer=saver)
    await runner.run("第一问")
    await runner.run("第二问")
    second_inputs = seen[1]
    texts = [str(m.content) for m in second_inputs]
    assert "第一问" in texts and "第一答" in texts
    await db.close()


async def test_checkpointer_separate_threads_isolated(tmp_path):
    """不同 thread 互不可见。"""
    import aiosqlite
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from langcode.agent.runner import AgentRunner
    from langcode.llm.mock import MockModel
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    seen = []

    class Inspect(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    db = await aiosqlite.connect(tmp_path / "cp.sqlite3")
    saver = AsyncSqliteSaver(db)
    await saver.setup()
    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
    model = Inspect.from_steps([AIMessage(content="A1"), AIMessage(content="B1")])
    runner = AgentRunner(model, create_default_registry(), ctx, checkpointer=saver)
    runner.switch_thread("threadA")
    await runner.run("问题A")
    runner.switch_thread("threadB")
    await runner.run("问题B")
    texts = [str(m.content) for m in seen[1]]
    assert "问题B" in texts and "问题A" not in texts
    await db.close()


# ---- REPL 集成 ----

@pytest.fixture()
def repl_config(tmp_path):
    return langcodeConfig(
        provider={"mock": True},
        session={"store_path": str(tmp_path / "langcode.sqlite3")},
    )


async def test_repl_session_registered_and_titled(repl_config, tmp_path):
    from rich.console import Console

    from langcode.repl.app import REPLApp

    app = REPLApp(repl_config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        sessions = app.store.list_sessions()
        assert len(sessions) == 1 and sessions[0].title == "新会话"


        from langcode.agent.runner import AgentRunner
        from langcode.llm.mock import MockModel
        from langcode.tools.base import ToolContext
        from langcode.tools.registry import create_default_registry

        ctx = ToolContext(working_dir=tmp_path, session_id=app.ctx.session_id, extra={"todo_store": []})
        app._runner = AgentRunner(
            MockModel.reply("ok"),
            create_default_registry(),
            ctx,
            thread_id=app.ctx.session_id,
            checkpointer=app.checkpointer,
        )
        await app.process_input("帮我做某事")
        record = app.store.get(app.ctx.session_id)
        assert record.title.startswith("帮我做某事")
    finally:
        await app.aclose()


async def test_repl_new_and_resume(repl_config, tmp_path):
    from rich.console import Console

    from langcode.repl.app import REPLApp

    console = Console(record=True, width=100)
    app = REPLApp(repl_config, working_dir=tmp_path, console=console)
    try:
        await app._ensure_session()
        first_id = app.ctx.session_id
        app.handle_command("/new")
        assert app.ctx.session_id != first_id
        assert app.store.get(app.ctx.session_id) is not None
        app.handle_command("/sessions")
        assert first_id[:8] in console.export_text()
        assert app.resume_session(first_id[:8])
        assert app.ctx.session_id == first_id
        assert not app.resume_session("zzzz")
    finally:
        await app.aclose()
