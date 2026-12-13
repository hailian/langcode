"""会话元数据存储（SQLite）：列表、标题、恢复索引。

消息内容本身由 LangGraph checkpointer（AsyncSqliteSaver）按 thread_id
持久化，这里只管会话级元数据与列表展示。

连接允许跨线程使用（REPL 的事件循环会把同步 sqlite 操作经
asyncio.to_thread 移出主线程），内部用锁保证同一连接上的操作串行。
"""

from __future__ import annotations

import asyncio
import datetime
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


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
