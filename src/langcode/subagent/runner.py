"""子代理运行时：按 profile 构建独立子图并跑到完成。"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from langcode.agent.graph import build_agent_graph
from langcode.config.models import CompactionConfig, langcodeConfig
from langcode.llm.factory import build_model
from langcode.permission.pipeline import PermissionGate
from langcode.permission.service import PermissionService
from langcode.subagent.profile import AgentProfile
from langcode.tools.base import ToolContext
from langcode.tools.registry import ToolRegistry
from langcode.tools.task import SubagentDispatcher

ModelFactory = Callable[[AgentProfile], BaseChatModel]
ToolEventForwarder = Callable[[str, str, dict[str, Any]], Awaitable[None]]
CleanupErrorNotifier = Callable[[str], Awaitable[None]]


class SubagentRunner:
    """父会话持有的子代理工厂：按 profile 隔离运行。"""

    def __init__(
        self,
        config: langcodeConfig,
        registry: ToolRegistry,
        approval_broker: Any,
        parent_mode: str = "build",
        checkpointer: Any | None = None,
        model_factory: ModelFactory | None = None,
        event_forwarder: ToolEventForwarder | None = None,
        compaction_config: CompactionConfig | None = None,
        cleanup_error_notifier: CleanupErrorNotifier | None = None,
        permission_service: Any | None = None,
        dispatcher: SubagentDispatcher | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.approval_broker = approval_broker
        self.parent_mode = parent_mode
        self.checkpointer = checkpointer
        self.model_factory = model_factory or self._default_model_factory
        self.event_forwarder = event_forwarder
        self.compaction_config = compaction_config
        self.cleanup_error_notifier = cleanup_error_notifier
        # 父会话活动权限服务（可选注入）：会话级「总是允许」规则与子代理互通。
        # 未注入时（headless/测试）退化为一次性服务，行为与旧版一致
        self.permission_service = permission_service
        # task 派发入口（可选）：allow_subagents=true 的 profile 在子代理 ctx
        # 接线后才能真正再派发（旧实现 child_ctx 从未注入 dispatcher，
        # frontmatter 的 allow_subagents 是「schema 里有、执行必报错」的死标志）
        self.dispatcher = dispatcher

    def _default_model_factory(self, profile: AgentProfile) -> BaseChatModel:
        # 只浅拷贝变更的子模型（provider.model），不深拷贝整个 langcodeConfig：
        # build_model 只读 provider 字段，整树深拷贝是为改一个字段付全量开销；
        # profile.model 为空（未指定覆盖模型）时直接复用原配置
        if not profile.model:
            return build_model(self.config)
        sub_provider = self.config.provider.model_copy(update={"model": profile.model})
        return build_model(self.config.model_copy(update={"provider": sub_provider}))

    async def _forward_event(self, profile: AgentProfile, kind: str, payload: dict[str, Any]) -> None:
        if self.event_forwarder is not None:
            await self.event_forwarder(profile.name, kind, payload)

    async def run(self, profile: AgentProfile, task: str, parent_ctx: ToolContext) -> str:
        """为子代理构建独立子图（裁剪工具、独立 session/权限），跑到完成返回最终文本。"""
        child_session_id = uuid.uuid4().hex
        child_ctx = ToolContext(
            working_dir=parent_ctx.working_dir,
            session_id=child_session_id,
            extra={"todo_store": [], "parent_session": parent_ctx.session_id},
        )
        disallowed = set(profile.disallowed_tools)
        if not profile.allow_subagents:
            disallowed.add("task")
        elif self.dispatcher is not None:
            # 显式声明允许再派发的 profile：接线派发入口并记录深度
            # （task 工具按 ctx.extra["subagent_dispatcher"] 判可用性；
            # 深度上限的检查在派发入口 _dispatch_subagent 侧执行）
            child_ctx.extra["subagent_dispatcher"] = self.dispatcher
            child_ctx.extra["subagent_depth"] = int(parent_ctx.extra.get("subagent_depth", 0)) + 1
        child_registry = self.registry.filter_names(profile.tools, disallowed)
        if "skill" in child_registry.names() and "skill_loader" in parent_ctx.extra:
            # skill 工具按需读 SKILL.md：子代理保留该工具就必须接线 loader，
            # 否则是必然失败的死路径（skill_loader 无状态，跨 ctx 共享安全）
            child_ctx.extra["skill_loader"] = parent_ctx.extra["skill_loader"]
        if "on_output" in parent_ctx.extra:
            # bash 流式输出镜像到父 UI（同一回调，实时暗色行渲染）——
            # 此前子代理的长命令执行期间对用户完全不可见
            child_ctx.extra["on_output"] = parent_ctx.extra["on_output"]

        mode = "plan" if profile.permission_mode == "plan" else self.parent_mode
        if profile.permission_mode == "plan":
            # plan 子代理强制只读判定（判定序第 2 步直接 DENY 非只读，不能改
            # 父服务的 mode）：包一层 plan 服务，会话规则共享（plan 下非只读
            # 规则本就不触达）；未注入父服务时会话规则为空，行为不变
            shared_rules = self.permission_service.session_rules if self.permission_service is not None else None
            service = PermissionService(config=self.config.permission, mode="plan", session_rules=shared_rules)
        elif self.permission_service is not None:
            # 注入父会话活动服务：mode 即父会话当前模式，会话级「总是允许」
            # 双向互通——父会话批准的 always 在子代理内同样放行，子代理内
            # 批准的 always 写回父服务而非随一次性服务丢弃（与 workflow
            # command 步骤同口径）；旧实现每次派发新建服务，父会话批准的
            # 规则在子代理内失效（重复弹确认/被拒），子代理内的批准直接丢弃
            service = self.permission_service
        else:
            service = PermissionService(config=self.config.permission, mode=mode)
        gate = PermissionGate(service, self.approval_broker).check
        child_graph = build_agent_graph(
            self.model_factory(profile),
            child_registry,
            child_ctx,
            max_turns=profile.max_turns,
            on_tool_event=lambda kind, payload: self._forward_event(profile, kind, payload),
            gate=gate,
            checkpointer=self.checkpointer,
            compaction_config=self.compaction_config,
            system_prefix=profile.system_prompt,
        )
        try:
            result = await child_graph.ainvoke(
                {"messages": [HumanMessage(content=task)], "turns": 0},
                config={"configurable": {"thread_id": child_session_id}},
            )
        finally:
            # 子会话是临时的：最终文本已回传父会话，检查点数据不再复用，
            # 运行结束即清理，防子线程数据在库中只增不减（长期使用膨胀）。
            # 清理失败不影响子代理结果（文本已返回），但不再静默吞掉——
            # 静默会让检查点数据在库中只增不减且无任何线索，失败经
            # cleanup_error_notifier 上报给父级展示（运行器未接线时降级为日志）
            if self.checkpointer is not None and hasattr(self.checkpointer, "adelete_thread"):
                try:
                    await self.checkpointer.adelete_thread(child_session_id)
                except Exception as exc:  # noqa: BLE001 —— 清理失败不影响子代理结果
                    if self.cleanup_error_notifier is not None:
                        await self.cleanup_error_notifier(
                            f"子代理检查点清理失败（thread {child_session_id[:8]}）："
                            f"{type(exc).__name__}: {exc}——数据可能残留，长期使用建议检查存储"
                        )
                    else:
                        import logging

                        logging.getLogger(__name__).warning(
                            "子代理检查点清理失败（thread %s）：%s: %s",
                            child_session_id[:8], type(exc).__name__, exc,
                        )
        for message in reversed(result.get("messages", [])):
            if isinstance(message, AIMessage):
                text = message.content if isinstance(message.content, str) else str(message.content)
                return text or "（子代理无输出）"
        return "（子代理无输出）"
