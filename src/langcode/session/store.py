"""会话元数据存储（SQLite）：列表、标题、恢复索引。

消息内容本身由 LangGraph checkpointer（AsyncSqliteSaver）按 thread_id
持久化，这里只管会话级元数据与列表展示。
"""

from __future__ import annotations

import datetime
import sqlite3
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


class SessionStore:
    def __init__(self, db_path: Path | None = None) -> None:
        path = Path(db_path) if db_path else default_store_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now().isoformat(timespec="seconds")

    def create_session(self, session_id: str, title: str, working_dir: str, model: str) -> SessionRecord:
        now = self._now()
        self.conn.execute(
            "INSERT INTO sessions (id, title, working_dir, model, created_at, updated_at) VALUES (?,?,?,?,?,?)",
            (session_id, title, working_dir, model, now, now),
        )
        self.conn.commit()
        return SessionRecord(session_id, title, working_dir, model, now, now)

    def touch(self, session_id: str, title: str | None = None) -> None:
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
        row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return SessionRecord(**dict(row)) if row else None

    def find(self, id_prefix: str) -> SessionRecord | None:
        """按前缀查找（REPL /resume ab12 短 id 便利性）。"""
        rows = self.conn.execute(
            "SELECT * FROM sessions WHERE id LIKE ? ORDER BY updated_at DESC", (f"{id_prefix}%",)
        ).fetchall()
        if len(rows) != 1:
            return None
        return SessionRecord(**dict(rows[0]))

    def list_sessions(self, limit: int = 20) -> list[SessionRecord]:
        rows = self.conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [SessionRecord(**dict(row)) for row in rows]

    def delete(self, session_id: str) -> bool:
        cursor = self.conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        self.conn.commit()
        return cursor.rowcount > 0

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
