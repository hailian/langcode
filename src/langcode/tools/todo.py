"""todo 工具：会话内任务清单。

状态保存在 ToolContext.extra["todo_store"]（会话生命周期内共享），
仅存在于内存：不跨会话持久化（重启/换会话即清空），模型可通过
todo_read 重新读取清单内容。
"""

from __future__ import annotations

from typing import Any

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec


class TodoItem(pydantic.BaseModel):
    content: str
    status: str = pydantic.Field(default="pending", description="pending | in_progress | completed")
    priority: str = pydantic.Field(default="medium", description="high | medium | low")


class EmptyArgs(pydantic.BaseModel):
    """无参工具的入参模型（pydantic 不允许直接实例化 BaseModel）。"""



def _get_store(ctx: ToolContext) -> list[dict[str, Any]]:
    store = ctx.extra.setdefault("todo_store", [])
    return store


def _render(store: list[dict[str, Any]]) -> str:
    if not store:
        return "（清单为空）"
    marks = {"pending": " ", "in_progress": ">", "completed": "x"}
    lines = [f"[{marks.get(item.get('status'), ' ')}] {item.get('content')}（{item.get('priority')}）" for item in store]
    return "\n".join(lines)


class TodoWriteArgs(pydantic.BaseModel):
    todos: list[TodoItem] = pydantic.Field(description="完整清单（整体替换写法）")


async def _run_todo_write(args: dict, ctx: ToolContext) -> str:
    store = _get_store(ctx)
    # handler 收到的已是 model_dump 后的 dict 列表
    store.clear()
    store.extend(args["todos"])
    in_progress = sum(1 for item in store if item.get("status") == "in_progress")
    if in_progress > 1:
        return f"警告: {in_progress} 个条目处于 in_progress，应保持同一时刻只有一个\n\n{_render(store)}"
    return _render(store)


async def _run_todo_read(_args: dict, ctx: ToolContext) -> str:
    return _render(_get_store(ctx))


def todo_write_tool() -> ToolSpec:
    return ToolSpec(
        name="todo_write",
        description="写任务清单（整体替换）。用于多步任务前的计划与进度维护；同一时刻只应有一个 in_progress 条目。",
        handler=_run_todo_write,
        args_model=TodoWriteArgs,
        read_only=False,
        # 只写会话内 todo 内存（无文件/命令副作用），plan 只读探索模式同样放行
        allowed_in_plan_mode=True,
        concurrent_safe=True,
        risk_level=RiskLevel.LOW,
        side_effect_scope=SideEffectScope.SESSION,
    )


def todo_read_tool() -> ToolSpec:
    return ToolSpec(
        name="todo_read",
        description="读取当前任务清单。",
        handler=_run_todo_read,
        args_model=EmptyArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.LOW,
        side_effect_scope=SideEffectScope.SESSION,
    )
