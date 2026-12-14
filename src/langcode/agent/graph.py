"""LangGraph 核心 agent 图：call_model ↔ run_tools 循环。"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from langcode.agent.prompts import build_system_prompt, load_project_instructions
from langcode.agent.scheduler import execute_tool_calls
from langcode.agent.state import AgentState
from langcode.config.models import CompactionConfig
from langcode.tools.base import ToolContext, ToolOutcome
from langcode.tools.registry import ToolRegistry

# 默认安全上限：正常任务远达不到；防止模型工具循环失控
DEFAULT_MAX_TURNS = 200


def build_agent_graph(
    model: BaseChatModel,
    registry: ToolRegistry,
    ctx: ToolContext,
    max_turns: int = DEFAULT_MAX_TURNS,
    on_tool_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    gate: Callable[[Any, dict[str, Any]], Awaitable[Any]] | None = None,
    checkpointer: Any | None = None,
    compaction_config: CompactionConfig | None = None,
    compaction_model: BaseChatModel | None = None,
    system_prefix: str = "",
    agent_catalog: list[tuple[str, str]] | None = None,
    skill_catalog: list[tuple[str, str]] | None = None,
    pre_tool_hook: Callable[[str, dict[str, Any]], Awaitable[Any]] | None = None,
    post_tool_hook: Callable[[str, dict[str, Any], str], Awaitable[str | None]] | None = None,
    on_compaction: Callable[[str], Awaitable[None]] | None = None,
) -> CompiledStateGraph:
    """构建 agent 图。

    on_tool_event(kind, payload) 用于 UI：kind ∈ tool_call / tool_result。
    gate(spec, args) 为权限闸门：返回 None 放行；返回 ToolOutcome 则以该
    结果作为工具消息（拒绝/拦截），不执行工具。
    checkpointer 传入 LangGraph saver 时，状态按 thread_id 持久化。
    compaction_config 提供 auto compact（摘要替换旧消息）与 microcompact；
    compaction_model 用于摘要生成，缺省复用主模型（生产可配更便宜的模型）。
    system_prefix 前置身份提示词（子代理 profile），并进系统提示词组装。
    token_counter 参数由调用方构造；缺省由 runner 自建，本函数经 holder
    引用每轮 call_model 读取最新实例。
    """
    from langcode.agent.compaction import (
        IncrementalTokenCounter,
        adaptive_microcompact,
        apply_auto_compact,
        estimate_tokens,
    )

    compaction_model = compaction_model or model

    specs = {spec.name: spec for spec in registry.all()}
    lc_tools = registry.to_langchain_tools(ctx)
    model_with_tools = model.bind_tools(lc_tools)
    # 系统提示词在图构建时组装一次：依赖项（工作目录/模型名/agent/skill 目录）
    # 全部在构建期固定，call_model 每轮重新组装是纯浪费（长任务数百轮
    # 每轮重复拼接 + 读 .git/HEAD）。日期跨天才变，会话内忽略。
    # 项目指令（AGENTS.md）同样构建期加载一次：会话内项目指令不变；
    # /reload 或子代理 profile 变更会重建图，自然拿到最新内容。
    system_content = build_system_prompt(
        ctx.working_dir,
        getattr(model, "model_name", "unknown"),
        system_prefix=system_prefix,
        agent_catalog=agent_catalog,
        skill_catalog=skill_catalog,
        project_instructions=load_project_instructions(ctx.working_dir),
    )

    # 增量 token 计数器：call_model 每轮只算新增消息的估算，替代全量遍历
    # （长上下文下每轮对全部消息做 CJK 字符分类是 O(n) 纯浪费；add_messages
    # 累积语义下消息列表是单调超集，按 id 缓存即可）。经 holder 间接引用：
    # 手动 /compact、切换会话线程后外部（runner.rebuild_token_counter）会
    # 整体换掉实例，闭包若直接捕获旧对象，重建就落空——每轮调用取最新。
    counter_holder: dict[str, Any] = {
        "current": IncrementalTokenCounter(
            compaction_config.estimate_scale if compaction_config else 1.0
        )
    }

    async def call_model(state: AgentState) -> dict[str, Any]:
        if state.get("turns", 0) >= max_turns:
            # 不走硬停止的正常路径，但防御模型陷入循环
            return {
                "messages": [AIMessage(content=f"已达单轮 turn 上限（{max_turns}），停止执行。请检查任务是否过于宽泛。")],
                "turns": state.get("turns", 0),
            }
        messages = list(state["messages"])
        system = SystemMessage(content=system_content)
        # auto compact：上下文逼近窗口时用摘要替换旧消息（RemoveMessage 持久化删除）
        # 系统提示词每次请求都占窗口但不随消息持久化，作为固定开销计入触发判断
        compact_delta: dict[str, Any] | None = None
        if compaction_config is not None:
            overhead = estimate_tokens(system.content, compaction_config.estimate_scale)
            token_counter = counter_holder["current"]
            # 增量计数替代全量估算：触发判断用缓存总量（压缩改写过状态时
            # apply_auto_compact 的 chunk 切分仍按全量算——只发生在触发后）
            if token_counter.add_messages(messages) > (
                compaction_config.context_window_tokens
                - compaction_config.buffer_tokens
                - compaction_config.reserve_output_tokens
                - overhead
            ):
                # 压缩摘要是一次可能很慢的 LLM 请求（摘要模型响应慢时用户感知卡顿），
                # 先经回调告知 UI「正在压缩」，避免静默等待
                if on_compaction is not None:
                    result = on_compaction(f"上下文逼近窗口，正在压缩（摘要 {len(messages)} 条旧消息）…")
                    if inspect.isawaitable(result):
                        await result
            compact_delta = await apply_auto_compact(
                compaction_model, messages, compaction_config, overhead_tokens=overhead
            )
            if compact_delta is not None:
                # 状态被压缩改写（RemoveMessage + 摘要注入）：计数器按压缩后的
                # 新状态重建。旧实现 reset 后重新计入压缩前全量——而 delta 里的
                # RemoveMessage 随后把旧消息从状态删掉，计数器没有移除接口，
                # 被删消息的估算永久留在总数里，触发条件每轮恒真：之后每轮都
                # 误报「正在压缩」并白跑一次全量重算（apply_auto_compact 返回 None）
                from langchain_core.messages import RemoveMessage as _RemoveMessage

                removed_ids = {
                    m.id for m in compact_delta["messages"] if isinstance(m, _RemoveMessage)
                }
                token_counter.reset()
                token_counter.add_messages(
                    [m for m in messages if getattr(m, "id", None) not in removed_ids]
                )
                counter_holder["current"] = token_counter
                # 摘要消息在增量里；本轮发模型用压缩后的视图
                from langcode.agent.compaction import split_for_compaction

                # 摘要是 HumanMessage（请求必须含 user 消息，见 compaction.summarize_messages）
                summary = next(m for m in compact_delta["messages"] if isinstance(m, HumanMessage))
                _, recent = split_for_compaction(messages, compaction_config.keep_recent_messages)
                messages = [summary, *recent]
        # microcompact：视图级裁剪旧工具结果（不改持久状态）；
        # 自适应收缩：keep_recent 内仍有超大消息（64K bash 输出）时逐步收缩，
        # 保证视图不超窗口预算
        if compaction_config is not None:
            messages = adaptive_microcompact(messages, compaction_config, overhead_tokens=overhead)
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [system, *messages]
        response = await model_with_tools.ainvoke(messages)
        result: dict[str, Any] = {"messages": [response], "turns": state.get("turns", 0) + 1}
        if compact_delta is not None:
            result["messages"] = [*compact_delta["messages"], response]
        return result

    async def run_tools(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage) and last.tool_calls
        if on_tool_event:
            for call in last.tool_calls:
                await on_tool_event("tool_call", {"name": call["name"], "args": call.get("args") or {}})
        # 先过 PreToolUse hook（可阻断）与权限闸门（ask 可在此时挂起等用户），通过者才进入调度执行
        plan: list[tuple[dict[str, Any], Any]] = []  # (call, 预置结果或 None)
        pending: list[dict[str, Any]] = []
        for call in last.tool_calls:
            spec = specs.get(call["name"])
            pre: Any = None
            if spec is None:
                pre = ToolOutcome(ok=False, output=f"未知工具: {call['name']}（检查工具名拼写）")
            elif pre_tool_hook is not None:
                pre = await pre_tool_hook(call["name"], call.get("args") or {})
            if pre is None and spec is not None and gate is not None:
                pre = await gate(spec, call.get("args") or {})
            if pre is None:
                pending.append(call)
            plan.append((call, pre))
        executed = await execute_tool_calls(pending, specs, ctx)
        executed_iter = iter(executed)
        tool_messages: list[ToolMessage] = []
        for call, pre in plan:
            outcome = pre if pre is not None else next(executed_iter)["outcome"]
            content = outcome.output
            if post_tool_hook is not None and outcome.ok:
                feedback = await post_tool_hook(call["name"], call.get("args") or {}, content)
                if feedback:
                    content = f"{content}\n\n[hooks 反馈]\n{feedback}"
            if on_tool_event:
                await on_tool_event(
                    "tool_result",
                    {"name": call["name"], "args": call.get("args") or {}, "ok": outcome.ok, "output": content},
                )
            tool_messages.append(
                ToolMessage(
                    content=content,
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
    compiled = graph.compile(checkpointer=checkpointer)
    # 挂编译图实例 + holder 引用：REPL 手动 /compact、runner 切换会话时经
    # runner.rebuild_token_counter() 换掉 holder 里的实例，下一轮 call_model
    # 即用新计数器（auto 路径内的重建只覆盖自动压缩场景）
    compiled.token_counter = counter_holder  # type: ignore[attr-defined]
    return compiled
