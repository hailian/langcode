"""会话持久化测试：SessionStore CRUD、checkpointer 跨轮、REPL 恢复。"""

import json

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


def test_find_prefix_escapes_like_wildcards(tmp_path):
    """前缀含 %/_ 时不被 LIKE 当通配符放大匹配（此前 ab_12 会匹配 abX12 等）。"""
    store = SessionStore(tmp_path / "s2.sqlite3")
    store.create_session("ab_1211", "下划线会话", "", "")
    store.create_session("abX1212", "对照", "", "")
    assert store.find("ab_12").id == "ab_1211"  # 原样匹配而非 abX1212
    store.close()


def test_updated_at_millisecond_precision(tmp_path):
    """updated_at 毫秒精度：同秒两条会话 ORDER BY 顺序确定（不误判前缀不唯一）。"""
    store = SessionStore(tmp_path / "s3.sqlite3")
    first = store.create_session("aaaa0001", "先", "", "")
    second = store.create_session("aaaa0002", "后", "", "")
    assert first.updated_at < second.updated_at  # 毫秒级可区分
    store.close()


def test_sync_methods_guarded_inside_running_loop(tmp_path):
    """事件循环内直接调同步方法报错（守卫把约定变强制），异步门面不受影响。"""
    import asyncio

    store = SessionStore(tmp_path / "s4.sqlite3")

    async def _probe():
        with pytest.raises(RuntimeError, match="异步门面"):
            store.get("sess1")
        # 异步门面在循环内正常工作
        await store.acreate_session("sess1", "标题", "/tmp", "m")
        assert (await store.aget("sess1")).id == "sess1"

    asyncio.run(_probe())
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
        sessions = await app.store.alist_sessions()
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
        record = await app.store.aget(app.ctx.session_id)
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
        app.handle_command("/new")  # 异步命令经 _pending_async 提交
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None
        assert app.ctx.session_id != first_id
        assert (await app.store.aget(app.ctx.session_id)) is not None
        app.handle_command("/sessions")
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None
        assert first_id[:8] in console.export_text()
        app.handle_command(f"/resume {first_id[:8]}")
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None
        assert app.ctx.session_id == first_id
        app.handle_command("/resume zzzz")
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None
    finally:
        await app.aclose()


async def test_repl_todo_store_resets_on_session_switch(repl_config, tmp_path):
    """todo 清单不跨会话残留：/new 与 /resume 后必须清空（与 todo.py 声明一致，
    此前只清 read_state，旧会话清单串台误导新会话的模型）。"""
    from rich.console import Console

    from langcode.repl.app import REPLApp

    app = REPLApp(repl_config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        first_id = app.ctx.session_id
        app.ctx.extra["todo_store"] = [{"content": "旧会话遗留", "status": "pending"}]
        app.handle_command("/new")
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None
        assert app.ctx.extra["todo_store"] == []
        app.ctx.extra["todo_store"] = [{"content": "再次遗留", "status": "pending"}]
        app.handle_command(f"/resume {first_id[:8]}")
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None
        assert app.ctx.extra["todo_store"] == []
    finally:
        await app.aclose()


async def test_repl_delete_session_removes_metadata_and_checkpoint(repl_config, tmp_path):
    """删除会话：元数据行与 checkpointer thread 数据一并清理，删当前会话自动开新会话。"""
    from rich.console import Console

    from langcode.agent.runner import AgentRunner
    from langcode.llm.mock import MockModel
    from langcode.repl.app import REPLApp
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    console = Console(record=True, width=100)
    app = REPLApp(repl_config, working_dir=tmp_path, console=console)
    try:
        await app._ensure_session()
        first_id = app.ctx.session_id
        # 给首个会话写入检查点数据
        ctx = ToolContext(working_dir=tmp_path, session_id=first_id, extra={"todo_store": []})
        app._runner = AgentRunner(
            MockModel.reply("一答"), create_default_registry(), ctx,
            thread_id=first_id, checkpointer=app.checkpointer,
        )
        await app.process_input("第一问")
        state = await app.runner.graph.aget_state(app.runner.config)
        assert state.values.get("messages", [])  # 检查点确有数据

        app.handle_command("/new")
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None
        second_id = app.ctx.session_id
        assert second_id != first_id

        app.handle_command(f"/sessions delete {first_id[:8]}")
        assert app._pending_async is not None
        await app._pending_async
        app._pending_async = None

        assert (await app.store.aget(first_id)) is None  # 元数据已删
        assert (await app.store.aget(second_id)) is not None
        # 检查点 thread 数据已清：切回该 thread 后无消息
        app._runner.switch_thread(first_id)
        state = await app.runner.graph.aget_state(app.runner.config)
        assert state.values.get("messages", []) == []
        # 删除非当前会话，不触发开新会话
        assert app.ctx.session_id == second_id

        # 删除当前会话 → 自动开新会话
        app.handle_command(f"/sessions delete {second_id[:8]}")
        await app._pending_async
        app._pending_async = None
        assert (await app.store.aget(second_id)) is None
        assert app.ctx.session_id != second_id
    finally:
        await app.aclose()


# ---- CLI 一次性模式恢复会话（回归）----

def test_headless_mode_resumes_session(monkeypatch):
    """-p 一次性模式传入 --resume 时，必须先恢复会话再执行。"""
    from langcode import cli
    from langcode.config.models import langcodeConfig

    config = langcodeConfig(provider={"mock": True})
    monkeypatch.setattr("langcode.config.loader.load_config", lambda **kwargs: config)
    calls = {}

    class FakeApp:
        def __init__(self, config, working_dir, verbose, headless):
            calls["headless"] = headless

        async def resume_session(self, sid):
            calls["resume"] = sid
            return True

        async def run_once(self, prompt):
            calls["prompt"] = prompt
            return "ok", None

    monkeypatch.setattr("langcode.repl.app.REPLApp", FakeApp)
    args = cli.build_parser().parse_args(["-p", "你好", "--resume", "abc12345"])
    assert cli._run(args) == 0
    assert calls == {"headless": True, "resume": "abc12345", "prompt": "你好"}


def test_headless_mode_resume_not_found(monkeypatch, capsys):
    """--resume 指向不存在的会话时报错返回 2，不执行 prompt。"""
    from langcode import cli
    from langcode.config.models import langcodeConfig

    config = langcodeConfig(provider={"mock": True})
    monkeypatch.setattr("langcode.config.loader.load_config", lambda **kwargs: config)

    class FakeApp:
        def __init__(self, config, working_dir, verbose, headless):
            pass

        async def resume_session(self, sid):
            return False

        async def run_once(self, prompt):
            raise AssertionError("resume 失败不应执行 prompt")

    monkeypatch.setattr("langcode.repl.app.REPLApp", FakeApp)
    args = cli.build_parser().parse_args(["-p", "你好", "--resume", "zzzzzzzz"])
    assert cli._run(args) == 2
    assert "未找到会话" in capsys.readouterr().err


async def test_headless_resume_restores_history(repl_config, monkeypatch, tmp_path):
    """-p 恢复会话后，模型输入应包含被恢复会话的历史消息。"""
    from langchain_core.messages import AIMessage

    from langcode.llm.mock import MockModel
    from langcode.repl.app import REPLApp

    seen = []

    class Inspect(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    model = Inspect.from_steps([AIMessage(content="第一答"), AIMessage(content="第二答")])
    monkeypatch.setattr("langcode.repl.app.build_model", lambda config, cwd=None: model)

    app1 = REPLApp(repl_config, working_dir=tmp_path, headless=True)
    await app1.run_once("第一问")
    sid = app1.ctx.session_id

    app2 = REPLApp(repl_config, working_dir=tmp_path, headless=True)
    assert await app2.resume_session(sid)
    await app2.run_once("第二问")

    texts = [str(m.content) for m in seen[1]]
    assert "第一问" in texts and "第一答" in texts, texts


def test_repl_runner_uses_working_dir_as_cwd(monkeypatch, tmp_path):
    """REPLApp 构建 runner 时把 working_dir 作为 cwd 传给 build_model。"""
    import langcode.repl.app as repl_app
    from langcode.llm.mock import MockModel
    from langcode.repl.app import REPLApp

    seen = {}

    def fake_build(config, cwd=None):
        seen["cwd"] = cwd
        return MockModel.reply("ok")

    monkeypatch.setattr(repl_app, "build_model", fake_build)
    config = langcodeConfig(
        provider={"mock": True},
        session={"store_path": str(tmp_path / "s.sqlite3")},
    )
    app = REPLApp(config, working_dir=tmp_path, headless=True)
    try:
        _ = app.runner
        assert seen["cwd"] == tmp_path
    finally:
        app.store.close()


def test_cli_sessions_rm_deletes_session(monkeypatch, tmp_path, capsys):
    """langcode sessions rm <id>：调用检查点清理 + 元数据删除。"""
    from langcode import cli
    from langcode.session.store import SessionStore

    store = SessionStore(tmp_path / "rm.sqlite3")
    store.create_session("del12345", "待删", "/tmp", "glm-4.7")
    store.create_session("keep9999", "保留", "/tmp", "glm-4.7")
    monkeypatch.setattr("langcode.session.store.SessionStore", lambda path=None: store)

    deleted_threads: list[str] = []

    async def fake_delete_thread(db_path, thread_id):
        deleted_threads.append(thread_id)
        return True

    import langcode.session.store as session_store_mod
    monkeypatch.setattr(session_store_mod, "delete_thread_data", fake_delete_thread)

    args = cli.build_parser().parse_args(["sessions", "rm", "del12345"])
    assert cli._run(args) == 0
    assert deleted_threads == ["del12345"]
    assert store.get("del12345") is None and store.get("keep9999") is not None
    assert "已删除会话" in capsys.readouterr().out

    # 前缀不存在的会话报错退出码 2
    args_bad = cli.build_parser().parse_args(["sessions", "rm", "zzzz"])
    assert cli._run(args_bad) == 2
    store.close()


def test_cli_sessions_uses_configured_store_path(monkeypatch, tmp_path, capsys):
    """CLI sessions 与 REPL 同源：session.store_path 配置透传给 SessionStore 与检查点清理
    （此前硬编码默认路径，自定义存储时 rm 可能删错目标）。"""
    import langcode.config.loader as loader_mod
    import langcode.session.store as session_store_mod
    from langcode import cli
    from langcode.config.models import langcodeConfig

    custom = tmp_path / "custom.sqlite3"
    store = SessionStore(custom)
    store.create_session("abc12345", "t", "/tmp", "m")

    seen: list = []

    def fake_session_store(path=None):
        seen.append(path)
        return store

    def fake_load_config(cwd=None):
        return langcodeConfig(provider={"mock": True}, session={"store_path": str(custom)})

    async def fake_delete(db_path, thread_id):
        seen.append(db_path)
        return True

    monkeypatch.setattr(loader_mod, "load_config", fake_load_config)
    monkeypatch.setattr(session_store_mod, "SessionStore", fake_session_store)
    monkeypatch.setattr(session_store_mod, "delete_thread_data", fake_delete)

    args = cli.build_parser().parse_args(["sessions"])
    assert cli._run(args) == 0
    assert seen == [custom]  # 元数据存储用配置路径
    assert "abc12345" in capsys.readouterr().out

    # rm 场景：检查点清理与元数据删除同样走配置路径
    args_rm = cli.build_parser().parse_args(["sessions", "rm", "abc12345"])
    assert cli._run(args_rm) == 0
    assert seen == [custom, custom, custom]
    store.close()


def test_cli_empty_prompt_reports_error(monkeypatch, capsys):
    """-p 显式传空串：报错退出码 2，而非因 falsy 静默落入交互模式。"""
    import langcode.config.loader as loader_mod
    from langcode import cli

    monkeypatch.setattr(loader_mod, "load_config", lambda cwd=None: langcodeConfig(provider={"mock": True}))
    assert cli._run(cli.build_parser().parse_args(["-p", ""])) == 2
    assert "不能为空" in capsys.readouterr().err


def test_cli_double_ctrl_c_exits_quietly(monkeypatch):
    """二次 Ctrl+C 强退：main 捕获 KeyboardInterrupt，安静退出码 130 而非裸 traceback。"""
    from langcode import cli

    def raise_interrupt(_args):
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "_run", raise_interrupt)
    assert cli.main(["-p", "x"]) == 130


# ---- 会话导出/导入（跨机器迁移）----

async def test_export_import_roundtrip(tmp_path):
    """导出 → 导入：消息与元数据完整恢复，import 后可 resume 续聊。"""
    from langcode.repl.app import REPLApp
    from langcode.session.store import export_session, import_session

    # 隔离库：显式 store_path 避免污染全局默认存储（导入时同名会话已存在会报错）
    db_path = tmp_path / "state.sqlite3"
    src_app = REPLApp(
        langcodeConfig(provider={"mock": True}, session={"store_path": str(db_path)}),
        working_dir=tmp_path,
        headless=True,
    )
    await src_app._ensure_session()
    from langchain_core.messages import HumanMessage

    await src_app.runner.graph.aupdate_state(
        src_app.runner.config, {"messages": [HumanMessage(content="第一轮内容", id="m1")]}
    )
    sid = src_app.ctx.session_id
    out = tmp_path / "export.json"
    assert await export_session(db_path, sid, out) is True
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["format"] == "langcode-session-export"
    assert payload["session"]["id"] == sid
    assert payload["session"]["title"] != ""
    # 消息为 {"type","data"} 包装形态（messages_from_dict 可直接还原）
    assert payload["messages"][0]["type"] == "human"
    assert payload["messages"][0]["data"]["content"] == "第一轮内容"
    await src_app.aclose()

    # 导入到全新库（跨机器迁移场景）：消息恢复 + 可 resume 续聊
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    dst_db = tmp_path / "dst_state.sqlite3"
    dst_app = REPLApp(
        langcodeConfig(provider={"mock": True}, session={"store_path": str(dst_db)}),
        working_dir=tmp_path,
        headless=True,
    )
    await dst_app._ensure_session()
    imported_id = await import_session(dst_db, out)
    assert imported_id == sid
    assert await dst_app.resume_session(sid) is True
    # 导入的消息可从检查点读回（恢复语义验证）
    db = await aiosqlite.connect(dst_db)
    saver = AsyncSqliteSaver(db)
    await saver.setup()
    snapshot = await dst_app.runner.graph.aget_state(dst_app.runner.config)
    restored = [str(m.content) for m in snapshot.values.get("messages", [])]
    assert "第一轮内容" in restored
    await db.close()
    await dst_app.aclose()


async def test_import_rejects_duplicate_without_new_id(tmp_path):
    """同 id 重复导入报错（保护已有会话），显式 --id 新id 可绕过。"""

    from langcode.session.store import import_session

    out = tmp_path / "s.json"
    out.write_text(
        json.dumps(
            {
                "format": "langcode-session-export",
                "version": 1,
                "session": {"id": "dup00000", "title": "t", "working_dir": "/", "model": "m"},
                "messages": [],
            }
        ),
        encoding="utf-8",
    )
    first = await import_session(tmp_path / "state.sqlite3", out)
    assert first == "dup00000"
    with pytest.raises(ValueError, match="已存在"):
        await import_session(tmp_path / "state.sqlite3", out)
    second = await import_session(tmp_path / "state.sqlite3", out, new_id="dup11111")
    assert second == "dup11111"


async def test_import_rejects_wrong_format(tmp_path):
    """非 langcode 导出格式文件：报格式错误而非静默导入。"""
    from langcode.session.store import import_session

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "other", "session": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="导出文件"):
        await import_session(None, bad)


def _write_export(tmp_path, session_id="imp00001"):
    out = tmp_path / "s.json"
    out.write_text(
        json.dumps(
            {
                "format": "langcode-session-export",
                "version": 1,
                "session": {"id": session_id, "title": "t", "working_dir": "/", "model": "m"},
                "messages": [],
            }
        ),
        encoding="utf-8",
    )
    return out


async def test_import_corrupt_payload_reports_readable_error(tmp_path, monkeypatch, capsys):
    """损坏导出文件（缺段/缺字段）：结构校验前置以 ValueError 拒绝，CLI 输出可读错误
    退出码 2，而非 KeyError 裸 traceback。"""
    from langcode.session.store import import_session

    missing_session = tmp_path / "bad1.json"
    missing_session.write_text(json.dumps({"format": "langcode-session-export", "version": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="缺少 session 段"):
        await import_session(tmp_path / "s.sqlite3", missing_session)

    missing_field = tmp_path / "bad2.json"
    missing_field.write_text(
        json.dumps({"format": "langcode-session-export", "session": {"title": "缺id"}, "messages": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="缺少字段"):
        await import_session(tmp_path / "s.sqlite3", missing_field)


def test_cli_import_corrupt_file_reports_error(tmp_path, monkeypatch, capsys):
    """CLI: 损坏文件导入输出可读错误退出码 2（旧代码 KeyError 穿透 main 裸 traceback）。"""
    from langcode import cli

    config = langcodeConfig(provider={"mock": True}, session={"store_path": str(tmp_path / "cli.sqlite3")})
    monkeypatch.setattr("langcode.config.loader.load_config", lambda cwd=None: config)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "langcode-session-export", "version": 1}), encoding="utf-8")
    args = cli.build_parser().parse_args(["sessions", "import", str(bad)])
    assert cli._run(args) == 2
    assert "缺少" in capsys.readouterr().err


async def test_import_existing_target_with_new_id_rejects_without_destroying(tmp_path):
    """--id 指向已存在会话：拒绝覆盖且已有会话元数据完好（旧代码先删旧检查点再建
    元数据，INSERT 失败时已有会话检查点被删空）。"""
    from langcode.session.store import import_session

    db_path = tmp_path / "s.sqlite3"
    out = _write_export(tmp_path, "old99999")
    assert await import_session(db_path, out) == "old99999"
    with pytest.raises(ValueError, match="已存在"):
        await import_session(db_path, out, new_id="old99999")
    store = SessionStore(db_path)
    try:
        assert await store.aget("old99999") is not None
    finally:
        store.close()


async def test_import_rolls_back_metadata_when_checkpoint_write_fails(tmp_path, monkeypatch):
    """检查点写入失败：回滚已建元数据，不留「有检查点无元数据」的半导入会话。"""
    import langcode.session.store as store_mod
    from langcode.session.store import import_session

    db_path = tmp_path / "s.sqlite3"
    out = _write_export(tmp_path, "rb000001")

    async def boom(db_path, session_id, messages):
        raise RuntimeError("模拟检查点写入失败")

    monkeypatch.setattr(store_mod, "_write_thread_messages", boom)
    with pytest.raises(RuntimeError):
        await import_session(db_path, out)
    store = SessionStore(db_path)
    try:
        assert await store.aget("rb000001") is None
    finally:
        store.close()


async def test_import_constructs_store_off_event_loop(tmp_path, monkeypatch):
    """import_session 不在事件循环线程内构造 SessionStore（sqlite connect 是阻塞 I/O，
    与 export 路径 to_thread 口径一致）。"""
    import asyncio

    from langcode.session.store import import_session

    orig = SessionStore.__init__

    def checked_init(self, db_path=None):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise AssertionError("SessionStore 在事件循环线程内构造（阻塞 I/O）")
        orig(self, db_path)

    monkeypatch.setattr(SessionStore, "__init__", checked_init)
    out = _write_export(tmp_path, "off00001")
    assert await import_session(tmp_path / "s.sqlite3", out) == "off00001"


def test_cli_export_roundtrip(tmp_path, monkeypatch, capsys):
    """CLI: sessions export <id> <file> 输出到文件，sessions 列表可见导入会话。"""
    from langcode import cli

    config = langcodeConfig(provider={"mock": True})
    monkeypatch.setattr("langcode.config.loader.load_config", lambda **kwargs: config)

    class FakeApp:
        def __init__(self, config, working_dir, verbose, headless):
            pass

        async def resume_session(self, sid):
            return True

        async def run_once(self, prompt):
            return "ok", None

    monkeypatch.setattr("langcode.repl.app.REPLApp", FakeApp)
    # 预置一个会话元数据（模拟已有会话）
    from langcode.session.store import SessionStore

    store = SessionStore(tmp_path / "state.sqlite3")
    store.create_session("cli00001", "导出测试", str(tmp_path), "glm-4.7")
    store.close()
    monkeypatch.setattr(
        "langcode.session.store.default_store_path", lambda: tmp_path / "state.sqlite3"
    )

    args = cli.build_parser().parse_args(["sessions", "export", "cli00001", str(tmp_path / "out.json")])
    assert cli._run(args) == 0
    assert "已导出" in capsys.readouterr().out
    assert (tmp_path / "out.json").is_file()
