"""agent 图状态定义。"""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """LangGraph 状态：messages 用 add_messages 累积；turns 计数。"""

    messages: Annotated[list[AnyMessage], add_messages]
    # 已执行的完整轮数（call_model 次数），安全上限用
    turns: int


def tool_events_of(state: dict[str, Any]) -> list[dict[str, Any]]:
    """从状态里取本轮工具事件（渲染层用），无则返回空列表。"""
    return list(state.get("tool_events", []))
