"""会话元数据存储（SQLite）：列表、标题、恢复索引。

消息内容本身由 LangGraph checkpointer（AsyncSqliteSaver）按 thread_id
持久化，这里只管会话级元数据与列表展示。

连接允许跨线程使用（REPL 的事件循环会把同步 sqlite 操作经
asyncio.to_thread 移出主线程），内部用锁保证同一连接上的操作串行。
"""

from __future__ import annotations

import asyncio
import datetime
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from typing_extensions import TypedDict


@dataclass
class SessionRecord:
    id: str
    title: str
    working_dir: str
    model: str
    created_at: str
    updated_at: str


def default_store_path() -> Path:
    return Path.home() / ".langcode" / "state" / "langcode.sqlite3"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    working_dir TEXT NOT NULL DEFAULT '',
    model       TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


def _assert_no_running_loop() -> None:
    """同步方法运行守卫：事件循环内调用直接报错。

    异步门面（aget 系列）是事件循环内唯一安全入口；同步方法在循环内
    执行会阻塞循环（sqlite 操作可能达数十毫秒）。CLI 等无循环场景
    （argparse 同步路径）不受影响。此前靠调用点「自觉包 to_thread」，
    新增调用点漏包即回归——守卫把约定变强制，从报错里给出门面指引。
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        "SessionStore 同步方法不能在事件循环内调用（会阻塞事件循环）："
        "请改用异步门面 aget/afind/alist_sessions/acreate_session/atouch/adelete"
    )


class SessionStore:
    def __init__(self, db_path: Path | None = None) -> None:
        path = Path(db_path) if db_path else default_store_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False：允许 asyncio.to_thread 在工作线程里调用；用锁串行化
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self.conn.executescript(_SCHEMA)
            self.conn.commit()

    @staticmethod
    def _now() -> str:
        # 毫秒精度：updated_at 精确到秒时，同一秒创建的两条会话在
        # ORDER BY 下顺序不定，前缀查找「不唯一」判定可能误判
        return datetime.datetime.now().isoformat(timespec="milliseconds")

    def create_session(self, session_id: str, title: str, working_dir: str, model: str) -> SessionRecord:
        _assert_no_running_loop()
        now = self._now()
        with self._lock:
            self.conn.execute(
                "INSERT INTO sessions (id, title, working_dir, model, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                (session_id, title, working_dir, model, now, now),
            )
            self.conn.commit()
        return SessionRecord(session_id, title, working_dir, model, now, now)

    def touch(self, session_id: str, title: str | None = None) -> None:
        _assert_no_running_loop()
        with self._lock:
            if title is not None:
                self.conn.execute(
                    "UPDATE sessions SET updated_at=?, title=? WHERE id=?", (self._now(), title, session_id)
                )
            else:
                self.conn.execute(
                    "UPDATE sessions SET updated_at=? WHERE id=?", (self._now(), session_id)
                )
            self.conn.commit()

    def get(self, session_id: str) -> SessionRecord | None:
        _assert_no_running_loop()
        with self._lock:
            row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return SessionRecord(**dict(row)) if row else None

    def find(self, id_prefix: str) -> SessionRecord | None:
        """按前缀查找（REPL /resume ab12 短 id 便利性）。

        LIKE 的 %/_ 是通配符：前缀含这些字符（如 ab_12）会被放大匹配，
        先转义再拼模式，ESCAPE '\\' 保证原样匹配。
        """
        _assert_no_running_loop()
        escaped = id_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM sessions WHERE id LIKE ? ESCAPE '\\' ORDER BY updated_at DESC",
                (f"{escaped}%",),
            ).fetchall()
        if len(rows) != 1:
            return None
        return SessionRecord(**dict(rows[0]))

    def list_sessions(self, limit: int = 20) -> list[SessionRecord]:
        _assert_no_running_loop()
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [SessionRecord(**dict(row)) for row in rows]

    def delete(self, session_id: str) -> bool:
        _assert_no_running_loop()
        with self._lock:
            cursor = self.conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            self.conn.commit()
        return cursor.rowcount > 0

    async def aget(self, session_id: str) -> SessionRecord | None:
        """异步门面：get 的 to_thread 包装（事件循环内调用的同口径入口）。"""
        return await asyncio.to_thread(self.get, session_id)

    async def afind(self, id_prefix: str) -> SessionRecord | None:
        """异步门面：find 的 to_thread 包装。"""
        return await asyncio.to_thread(self.find, id_prefix)

    async def alist_sessions(self, limit: int = 20) -> list[SessionRecord]:
        """异步门面：list_sessions 的 to_thread 包装。"""
        return await asyncio.to_thread(self.list_sessions, limit)

    async def acreate_session(
        self, session_id: str, title: str, working_dir: str, model: str
    ) -> SessionRecord:
        """异步门面：create_session 的 to_thread 包装。"""
        return await asyncio.to_thread(
            self.create_session, session_id, title, working_dir, model
        )

    async def atouch(self, session_id: str, title: str | None = None) -> None:
        """异步门面：touch 的 to_thread 包装。"""
        return await asyncio.to_thread(self.touch, session_id, title)

    async def adelete(self, session_id: str) -> bool:
        """异步门面：delete 的 to_thread 包装。"""
        return await asyncio.to_thread(self.delete, session_id)

    def close(self) -> None:
        self.conn.close()


async def delete_thread_data(db_path: Path | None, thread_id: str) -> bool:
    """删除 checkpointer 中某 thread 的全部检查点数据（与元数据删除配套，防孤儿数据）。

    供 CLI / 脚本在事件循环中调用；REPL 内应优先用已打开连接的 saver.adelete_thread。
    """
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    path = Path(db_path) if db_path else default_store_path()
    if not path.is_file():
        return False
    db = await aiosqlite.connect(path)
    try:
        saver = AsyncSqliteSaver(db)
        await saver.setup()
        await saver.adelete_thread(thread_id)
    finally:
        await db.close()
    return True


async def _read_thread_messages(db_path: Path | None, session_id: str) -> list[dict] | None:
    """读取某 thread 的检查点消息（编译图 aget_state，与 /compact 同口径）。

    返回 None 表示会话不存在或库文件缺失（无检查点的 thread 返回空列表）。
    """
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from langgraph.graph import END, START, StateGraph

    path = Path(db_path) if db_path else default_store_path()
    if not path.is_file():
        return None
    db = await aiosqlite.connect(path)
    try:
        saver = AsyncSqliteSaver(db)
        await saver.setup()

        class _MessagesState(TypedDict):
            messages: list

        graph = StateGraph(_MessagesState)
        graph.add_node("pass", lambda s: s)
        graph.add_edge(START, "pass")
        graph.add_edge("pass", END)
        compiled = graph.compile(checkpointer=saver)
        snapshot = await compiled.aget_state({"configurable": {"thread_id": session_id}})
        messages = snapshot.values.get("messages", []) if snapshot else []
        # messages_to_dict 产出 messages_from_dict 可还原的 {"type","data"} 形态
        from langchain_core.messages import messages_to_dict

        return messages_to_dict(messages)
    finally:
        await db.close()


async def _write_thread_messages(db_path: Path | None, session_id: str, messages: list) -> None:
    """写入某 thread 的检查点消息（编译图 aupdate_state，与 /compact 同口径）。

    先删旧 thread 数据（同 id 重复导入不叠加），再整体写入导出消息。
    """
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from langgraph.graph import END, START, StateGraph

    path = Path(db_path) if db_path else default_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = await aiosqlite.connect(path)
    try:
        saver = AsyncSqliteSaver(db)
        await saver.setup()
        if hasattr(saver, "adelete_thread"):
            await saver.adelete_thread(session_id)

        class _MessagesState(TypedDict):
            messages: list

        graph = StateGraph(_MessagesState)
        graph.add_node("pass", lambda s: s)
        graph.add_edge(START, "pass")
        graph.add_edge("pass", END)
        compiled = graph.compile(checkpointer=saver)
        await compiled.aupdate_state(
            {"configurable": {"thread_id": session_id}}, {"messages": messages}
        )
    finally:
        await db.close()


async def export_session(
    db_path: Path | None,
    session_id: str,
    out_path: Path,
) -> bool:
    """导出会话为可移植 JSON：元数据 + 检查点消息。

    消息经编译图的 aget_state 读取（/compact 同一口径），按 LangGraph
    标准序列化形态 model_dump 落盘，导入侧用 messages_from_dict 还原
    ——跨机器迁移会话无需操作数据库。返回 False 表示会话不存在。
    """
    messages = await _read_thread_messages(db_path, session_id)
    if messages is None:
        return False
    path = Path(db_path) if db_path else default_store_path()
    record = await asyncio.to_thread(SessionStore(path).get, session_id) if path.is_file() else None
    if record is None:
        return False
    payload = {
        "format": "langcode-session-export",
        "version": 1,
        "session": {
            "id": record.id,
            "title": record.title,
            "working_dir": record.working_dir,
            "model": record.model,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
        },
        "messages": messages,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


async def import_session(
    db_path: Path | None,
    in_path: Path,
    new_id: str | None = None,
) -> str:
    """从导出 JSON 恢复会话：注册元数据 + 重建检查点消息。

    new_id 缺省时沿用导出时的 id（同库导入时若已存在则报错，显式传
    新 id 可避免）。返回实际写入的会话 id。

    导入顺序为先建元数据再写检查点：检查点写入前会删除目标 thread
    的旧数据，若先删后建、后半程失败会留下无元数据的孤儿检查点（或
    把目标会话的检查点删空）——元数据先落、写检查点失败即回滚。
    """
    from langchain_core.messages import messages_from_dict

    payload = json.loads(in_path.read_text(encoding="utf-8"))
    if payload.get("format") != "langcode-session-export":
        raise ValueError(f"不是 langcode 会话导出文件（format={payload.get('format')!r}）: {in_path}")
    # 结构校验前置：缺段/缺字段的损坏文件在动库之前就以可读错误拒绝
    # （此前 KeyError 穿透到 CLI 裸 traceback）
    for key in ("session", "messages"):
        if key not in payload:
            raise ValueError(f"导出文件缺少 {key} 段（文件损坏或不完整）: {in_path}")
    session = payload["session"]
    missing = [k for k in ("id", "title", "working_dir", "model") if k not in session]
    if missing:
        raise ValueError(f"导出文件 session 段缺少字段（{', '.join(missing)}）: {in_path}")
    session_id = new_id or session["id"]
    path = Path(db_path) if db_path else default_store_path()
    # sqlite connect 是阻塞 I/O：构造与关闭移出事件循环（export 路径同口径）
    store = await asyncio.to_thread(SessionStore, path)
    try:
        existing = await store.aget(session_id)
        if existing is not None and new_id is None:
            raise ValueError(f"会话已存在: {session_id}（传 new_id 指定新 id 避免覆盖）")
        if existing is not None:
            # 目标 id 已有会话：拒绝覆盖（检查点写入会先删旧 thread 数据，
            # 覆盖失败会把已有会话的检查点删空）
            raise ValueError(f"目标会话已存在，拒绝覆盖: {session_id}")

        messages = messages_from_dict(payload["messages"])
        await asyncio.to_thread(
            store.create_session,
            session_id,
            session["title"],
            session["working_dir"],
            session["model"],
        )
        try:
            await _write_thread_messages(db_path, session_id, messages)
        except BaseException:
            # 回滚元数据：不留「有检查点无元数据」的半导入会话
            await store.adelete(session_id)
            raise
    finally:
        await asyncio.to_thread(store.close)
    return session_id
