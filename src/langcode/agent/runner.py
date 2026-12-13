"""AgentRunner：持有模型与工具注册表，建图并把执行流转成 UI 回调事件。

REPL 与 -p 模式共用。token 来自 stream_mode="messages" 的 LLM 分片；
最终 assistant 消息取自 stream_mode="values" 状态快照（节点内构造的
消息不经 LLM 流）；工具调用/结果事件来自图内桥接（run_tools 节点）。
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from langcode.agent.graph import DEFAULT_MAX_TURNS, build_agent_graph
from langcode.tools.base import ToolContext
from langcode.tools.registry import ToolRegistry

ChunkCallback = Callable[[str], None]
ToolEventCallback = Callable[[str, dict[str, Any]], None]
MessageCallback = Callable[[AIMessage], None]
ErrorCallback = Callable[[Exception], None]


class DenyAllStub:
    """无 broker 注入时的兜底（fail-closed）：有权限服务但未指定 broker 时拒绝。

    与 REPL headless（DenyAllBroker）及 workflow 引擎的「宁拒勿放」口径一致：
    嵌入方忘记传 broker 时放行会静默放大授权，拒绝则让调用方显式接线审批通道。
    """

    async def request_approval(self, tool_name: str, args: dict[str, Any], reason: str) -> str:
        return "deny"


@dataclass
class AgentCallbacks:
    """REPL / headless 消费的事件集合；None 表示忽略。"""

    on_token: ChunkCallback | None = None
    on_tool_call: ToolEventCallback | None = None
    on_tool_result: ToolEventCallback | None = None
    on_assistant_message: MessageCallback | None = None
    on_error: ErrorCallback | None = None
    # 扩展载荷：todo_store 等跨轮共享对象
    extra: dict[str, Any] = field(default_factory=dict)


class AgentRunner:
    """驱动 agent 图执行单轮用户输入并回调事件。"""

    def __init__(
        self,
        model: BaseChatModel,
        registry: ToolRegistry,
        ctx: ToolContext,
        thread_id: str | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        permission_service: Any | None = None,
        approval_broker: Any | None = None,
        checkpointer: Any | None = None,
        compaction_config: Any | None = None,
        compaction_model: BaseChatModel | None = None,
        agent_catalog: list[tuple[str, str]] | None = None,
        skill_catalog: list[tuple[str, str]] | None = None,
        pre_tool_hook: Any | None = None,
        post_tool_hook: Any | None = None,
        on_compaction: Any | None = None,
    ) -> None:
        self.thread_id = thread_id or uuid.uuid4().hex
        self._callbacks: AgentCallbacks | None = None
        # 无 checkpointer 时的跨轮上下文：最近一次运行的完整状态（REPL 用）
        self.last_values: dict[str, Any] = {}
        self.gate: Any | None = None
        if permission_service is not None:
            from langcode.permission.pipeline import PermissionGate

            broker = approval_broker or DenyAllStub()
            self.gate = PermissionGate(permission_service, broker)
        # 外部注入计数器实例：图闭包内外共用，手动压缩/切换会话后可重建
        self._compaction_config = compaction_config
        self.graph: CompiledStateGraph = build_agent_graph(
            model,
            registry,
            ctx,
            max_turns=max_turns,
            on_tool_event=self._bridge_tool_event,
            gate=self.gate.check if self.gate is not None else None,
            checkpointer=checkpointer,
            compaction_config=compaction_config,
            compaction_model=compaction_model,
            agent_catalog=agent_catalog,
            skill_catalog=skill_catalog,
            pre_tool_hook=pre_tool_hook,
            post_tool_hook=post_tool_hook,
            on_compaction=on_compaction,
        )
        self._token_counter = getattr(self.graph, "token_counter", None)
        self.config = {"configurable": {"thread_id": self.thread_id}}

    def rebuild_token_counter(self) -> None:
        """重建增量 token 计数器（清空按消息 id 的缓存估算）。

        手动 /compact 真删了旧消息、/resume 切换到另一条会话线程——两种
        场景下旧缓存全部失效，不清会让累计估算虚高，之后每轮误触发
        auto compact（与图内 auto 压缩后的重建同口径）。
        """
        from langcode.agent.compaction import IncrementalTokenCounter

        scale = self._compaction_config.estimate_scale if self._compaction_config else 1.0
        holder = getattr(self.graph, "token_counter", None)
        if isinstance(holder, dict) and "current" in holder:
            holder["current"] = IncrementalTokenCounter(scale)
        else:
            self.graph.token_counter = IncrementalTokenCounter(scale)  # type: ignore[attr-defined]

    def switch_thread(self, thread_id: str) -> None:
        """切换会话线程（/resume 用）。"""
        self.thread_id = thread_id
        self.config = {"configurable": {"thread_id": thread_id}}
        # 另一条线程的消息与旧计数缓存无关，残留会累加出虚高估算
        self.rebuild_token_counter()

    def set_broker(self, broker: Any) -> None:
        """切换审批 broker（/mode 切换权限模式时同步）。"""
        if self.gate is not None:
            self.gate.broker = broker

    async def _bridge_tool_event(self, kind: str, payload: dict[str, Any]) -> None:
        """图内工具事件 → 同步 UI 回调。"""
        callbacks = self._callbacks
        if callbacks is None:
            return
        if kind == "tool_call" and callbacks.on_tool_call:
            callbacks.on_tool_call(payload["name"], payload)
        elif kind == "tool_result" and callbacks.on_tool_result:
            callbacks.on_tool_result(
                payload["name"], {"ok": payload["ok"], "output": payload["output"]}
            )

    async def run(
        self,
        user_text: str,
        callbacks: AgentCallbacks | None = None,
        history: list | None = None,
        multimodal_content: list[dict] | None = None,
    ) -> AIMessage:
        """执行一轮对话。history 传入此前轮次的完整消息列表（无 checkpointer 时维持上下文）。

        multimodal_content 非空时作为用户消息的多模态内容块（text + image_url），
        供 /image 等命令发送图片输入；模型不支持多模态时由上游报错。
        """
        callbacks = callbacks or AgentCallbacks()
        self._callbacks = callbacks
        try:
            if multimodal_content is not None:
                human = HumanMessage(content=multimodal_content)
            else:
                human = HumanMessage(content=user_text)
            messages = [*(history or []), human]
            state_input: dict[str, Any] = {"messages": messages, "turns": 0}
            latest_values: dict[str, Any] = {}
            async for mode, payload in self.graph.astream(
                state_input, config=self.config, stream_mode=["messages", "values"]
            ):
                if mode == "values":
                    latest_values = payload
                    continue
                # messages 模式的 payload 是 (message_chunk, metadata) 元组
                chunk = payload[0] if isinstance(payload, tuple) else payload
                if isinstance(chunk, AIMessageChunk) and callbacks.on_token:
                    text = chunk.content if isinstance(chunk.content, str) else ""
                    if text:
                        callbacks.on_token(text)
        except Exception as exc:  # noqa: BLE001 —— 上层 UI 决定如何呈现
            if callbacks.on_error:
                callbacks.on_error(exc)
            raise
        finally:
            self._callbacks = None
        final_ai = self._final_message(latest_values)
        self.last_values = latest_values
        if callbacks.on_assistant_message:
            callbacks.on_assistant_message(final_ai)
        return final_ai

    @staticmethod
    def _final_message(values: dict[str, Any]) -> AIMessage:
        """从状态取最后一条 AIMessage；取不到时给占位。"""
        messages = values.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                return message
        return AIMessage(content="（模型未返回内容）")
