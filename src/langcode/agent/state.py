"""agent 图状态定义。"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """LangGraph 状态：messages 用 add_messages 累积；turns 计数。"""

    messages: Annotated[list[AnyMessage], add_messages]
    # 已执行的完整轮数（call_model 次数），安全上限用
    turns: int
