"""LangGraph 核心 agent 图：call_model ↔ run_tools 循环。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from langcode.agent.prompts import build_system_prompt
from langcode.agent.scheduler import execute_tool_calls
from langcode.agent.state import AgentState
from langcode.tools.base import ToolContext
from langcode.tools.registry import ToolRegistry

# 默认安全上限：正常任务远达不到；防止模型工具循环失控
DEFAULT_MAX_TURNS = 200


def build_agent_graph(
    model: BaseChatModel,
    registry: ToolRegistry,
    ctx: ToolContext,
    max_turns: int = DEFAULT_MAX_TURNS,
    on_tool_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
) -> CompiledStateGraph:
    """构建 agent 图。

    on_tool_event(kind, payload) 用于 UI：kind ∈ tool_call / tool_result。
    """
    specs = {spec.name: spec for spec in registry.all()}
    lc_tools = registry.to_langchain_tools(ctx)
    model_with_tools = model.bind_tools(lc_tools)

    async def call_model(state: AgentState) -> dict[str, Any]:
        if state.get("turns", 0) >= max_turns:
            # 不走硬停止的正常路径，但防御模型陷入循环
            return {
                "messages": [AIMessage(content=f"已达单轮 turn 上限（{max_turns}），停止执行。请检查任务是否过于宽泛。")],
                "turns": state.get("turns", 0),
            }
        messages = list(state["messages"])
        system = SystemMessage(content=build_system_prompt(ctx.working_dir, getattr(model, "model_name", "unknown")))
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [system, *messages]
        response = await model_with_tools.ainvoke(messages)
        return {"messages": [response], "turns": state.get("turns", 0) + 1}

    async def run_tools(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage) and last.tool_calls
        if on_tool_event:
            for call in last.tool_calls:
                await on_tool_event("tool_call", {"name": call["name"], "args": call.get("args") or {}})
        executed = await execute_tool_calls(last.tool_calls, specs, ctx)
        tool_messages: list[ToolMessage] = []
        for item in executed:
            call, outcome = item["call"], item["outcome"]
            if on_tool_event:
                await on_tool_event(
                    "tool_result",
                    {"name": call["name"], "args": call.get("args") or {}, "ok": outcome.ok, "output": outcome.output},
                )
            tool_messages.append(
                ToolMessage(
                    content=outcome.output,
                    tool_call_id=call["id"] or "",
                    name=call["name"],
                )
            )
        return {"messages": tool_messages}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "run_tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("run_tools", run_tools)
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", should_continue, {"run_tools": "run_tools", END: END})
    graph.add_edge("run_tools", "call_model")
    return graph.compile()
