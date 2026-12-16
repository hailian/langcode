"""hooks / MCP / 子代理 / 技能 / workflow 的桥接回调：REPLApp 的集成层职责。

从 repl/app.py 拆出的独立关注面（缺点 21 God class 拆分）：
- agent profile 与技能发现（含坏文件降级提示）
- MCP 工具桥接注册（mcp__<server>__<tool> 命名）
- hooks 生命周期回调（PreToolUse/PostToolUse/失败日志）
- task 工具子代理派发与事件镜像
- workflow 运行与步骤事件渲染
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langcode.tools.base import ToolContext

# task 派发深度上限：allow_subagents=true 的 profile 逐层声明才可再派发，
# 此上限兜底防配置失误的多层嵌套失控（正常任务远达不到）
MAX_SUBAGENT_DEPTH = 3


class IntegrationMixin:
    """外部集成桥接（状态经 _init_integrations 装配）。"""

    def _init_integrations(self) -> None:
        # 多 agent：发现 agent 类型并接入 task 工具派发
        from langcode.mcp_client import McpManager
        from langcode.subagent.profile import discover_agents

        agent_errors: list[str] = []
        self.agent_profiles = discover_agents(self.working_dir, errors=agent_errors)
        self._agent_discovery_errors = agent_errors
        self.ctx.extra["subagent_dispatcher"] = self._dispatch_subagent
        self._agent_catalog = [(p.name, p.description) for p in self.agent_profiles.values()]
        # MCP：管理器（连接在 _ensure_session 阶段）
        self.mcp = McpManager(self.config.mcp, self.working_dir)
        # hooks：进程级生命周期钩子
        from langcode.hooks.runner import HookRunner

        self.hooks = HookRunner(self.config.hooks, self.working_dir)
        # 技能：发现 + skill 工具加载器
        from langcode.skills import discover_skills, load_skill_body

        skill_errors: list[str] = []
        self.skills = discover_skills(self.working_dir, errors=skill_errors)
        self._skill_errors = skill_errors
        self._skill_catalog = [(s.name, s.description) for s in self.skills.values()]

        def _skill_loader(name: str) -> str:
            skill = self.skills.get(name)
            if skill is None:
                return f"错误: 未知技能 {name}（可用: {', '.join(self.skills) or '（无）'}）"
            self.renderer.info(f"已加载技能: {name}")
            return load_skill_body(skill)

        self.ctx.extra["skill_loader"] = _skill_loader

    def _log_hook_failures(self, outcome) -> None:
        for failure in getattr(outcome, "failures", []):
            self.renderer.info(f"hook 失败: {failure}")

    async def _pre_tool_hook(self, tool_name: str, args: dict[str, Any]):
        """PreToolUse hook：阻断返回 ToolOutcome，放行返回 None。"""
        if not self.hooks.is_enabled():
            return None
        from langcode.tools.base import ToolOutcome

        outcome = await self.hooks.run_event("PreToolUse", {"tool_name": tool_name, "args": args})
        self._log_hook_failures(outcome)
        if outcome.blocked:
            return ToolOutcome(
                ok=False, output=f"PreToolUse hook 阻断 {tool_name}: {outcome.reason}"
            )
        return None

    async def _post_tool_hook(
        self, tool_name: str, args: dict[str, Any], output: str
    ) -> str | None:
        """PostToolUse hook：返回附加上下文（回灌模型），无则 None。"""
        if not self.hooks.is_enabled():
            return None
        outcome = await self.hooks.run_event(
            "PostToolUse", {"tool_name": tool_name, "args": args, "output": output[:2000]}
        )
        self._log_hook_failures(outcome)
        return "\n".join(outcome.additional_context) or None

    async def _dispatch_subagent(
        self, prompt: str, profile_name: str, parent_ctx: ToolContext
    ) -> str:
        """task 工具的派发入口：按 profile 构建子代理并跑到完成。

        派发深度在此检查（而非 SubagentRunner）：每层 ctx 记录 subagent_depth，
        allow_subagents=true 的 profile 逐层声明才可能继续派发，深度上限兜底
        防配置失误导致的多层嵌套失控。
        """
        from langcode.subagent.runner import SubagentRunner

        if int(parent_ctx.extra.get("subagent_depth", 0)) >= MAX_SUBAGENT_DEPTH:
            return (
                f"错误: 子代理派发深度已达上限（{MAX_SUBAGENT_DEPTH}），"
                "停止继续派发；请在当前层完成任务后返回结论"
            )
        profile = self.agent_profiles.get(profile_name)
        if profile is None:
            return f"错误: 未知子代理类型 {profile_name}（可用: {', '.join(self.agent_profiles)}）"
        runner = SubagentRunner(
            config=self.config,
            registry=self.registry,
            approval_broker=self.approval_broker,
            parent_mode=self.permission_service.mode,
            checkpointer=self.checkpointer,
            compaction_config=self.config.compaction,
            event_forwarder=self._forward_subagent_event,
            cleanup_error_notifier=self._notify_checkpoint_cleanup_failure,
            # 注入父会话活动权限服务：会话级「总是允许」与子代理双向互通
            permission_service=self.permission_service,
            # allow_subagents=true 的子代理用同一入口再派发（防递归由
            # profile 显式声明 + 深度上限两层兜底）
            dispatcher=self._dispatch_subagent,
        )
        return await runner.run(profile, prompt, parent_ctx)

    async def _notify_checkpoint_cleanup_failure(self, message: str) -> None:
        """子代理检查点清理失败的 UI 通道（清理失败不影响结果，但不可静默）。"""
        self.renderer.info(message)

    async def _forward_subagent_event(
        self, agent_name: str, kind: str, payload: dict[str, Any]
    ) -> None:
        """子代理工具事件镜像到父会话 UI（名称加前缀区分）。"""
        if kind == "tool_call":
            self.renderer.on_tool_call(f"{agent_name}·{payload['name']}", payload)
        else:
            self.renderer.on_tool_result(f"{agent_name}·{payload['name']}", payload)

    def _on_tool_output(self, line: str) -> None:
        """bash 流式输出行渲染：执行期间实时显示（暗色，不带工具卡片前缀）。

        同步渲染即可——回调在图节点的事件循环内被 await 调用，rich 打印
        对短行不会阻塞；每行自成一个 print，保持滚动历史。
        """
        # 样式走 style 参数而非 markup 标签：markup=False 用于防 bash 输出中的
        # `[` 触发标签解析，若再拼 f"[dim]…[/dim]" 标签会原样打印成字面文本。
        self.console.print(line, style="dim", markup=False, highlight=False)

    async def _on_compaction(self, message: str) -> None:
        """auto compact 摘要生成前的 UI 提示：压缩是一次可能很慢的 LLM 请求，
        静默等待会让用户以为卡死。"""
        self.renderer.info(message)

    def _register_mcp_tools(self) -> None:
        """把 MCP 工具桥接为 ToolSpec 注册（mcp__<server>__<tool> 命名）。

        MCP 工具的副作用对本地不可知，元数据按保守上限声明：非并发安全、
        SYSTEM 副作用范围（edit 模式下仍需确认）；调用超时用 server 级
        `tool_timeout_ms` 配置。
        """
        import pydantic

        from langcode.mcp_client import json_schema_to_model
        from langcode.tools.base import EmptyArgs, RiskLevel, SideEffectScope, ToolSpec

        for server, tool in self.mcp.all_tools():
            spec_name = f"mcp__{server}__{tool.name}"
            if self.registry.get(spec_name) is not None:
                continue
            server_cfg = self.mcp.config.servers.get(server)
            tool_timeout_ms = server_cfg.tool_timeout_ms if server_cfg is not None else 120_000
            # server 级 read_only 声明：只读 server 的工具收窄声明
            # （build 模式免确认、plan 模式可用）；未声明的仍按保守上限
            server_read_only = bool(server_cfg.read_only) if server_cfg is not None else False
            args_schema = getattr(tool, "args_schema", None)
            if isinstance(args_schema, dict):
                args_schema = json_schema_to_model(spec_name, args_schema)
            elif args_schema is None or not (
                isinstance(args_schema, type) and issubclass(args_schema, pydantic.BaseModel)
            ):
                args_schema = pydantic.create_model(f"{spec_name}_Args", __base__=EmptyArgs)

            def _make_handler(t):
                async def _handler(args: dict, ctx: ToolContext) -> str:
                    result = await t.ainvoke(args)
                    return str(result)

                return _handler

            self.registry.register(
                ToolSpec(
                    name=spec_name,
                    description=f"[MCP:{server}] {getattr(tool, 'description', '') or tool.name}",
                    handler=_make_handler(tool),
                    args_model=args_schema,
                    read_only=server_read_only,
                    concurrent_safe=False,
                    risk_level=RiskLevel.LOW if server_read_only else RiskLevel.MEDIUM,
                    side_effect_scope=(
                        SideEffectScope.NONE if server_read_only else SideEffectScope.SYSTEM
                    ),
                    timeout_ms=tool_timeout_ms,
                )
            )

    async def run_workflow(
        self, name_or_path: str, inputs: dict[str, str], model_factory: Any | None = None
    ):
        """按名称（发现目录）或路径运行 workflow；model_factory 可注入（测试/嵌入）。"""
        from langcode.workflow.engine import WorkflowEngine
        from langcode.workflow.loader import discover_workflows, load_workflow

        path = Path(name_or_path)
        if path.is_file():
            wf = load_workflow(path)
        else:
            found = discover_workflows(self.working_dir)
            if name_or_path not in found:
                available = ", ".join(found) or "（无）"
                raise ValueError(f"未找到 workflow: {name_or_path}（可用: {available}）")
            wf = load_workflow(found[name_or_path])
        engine = WorkflowEngine(
            config=self.config,
            registry=self.registry,
            profiles=self.agent_profiles,
            working_dir=self.working_dir,
            approval_broker=self.approval_broker,
            parent_mode=self.permission_service.mode,
            on_step_event=self._render_step_event,
            model_factory=model_factory,
            permission_service=self.permission_service,
        )
        return await engine.run(wf, inputs, self.ctx)

    async def _render_step_event(self, kind: str, payload: dict[str, Any]) -> None:
        """workflow 步骤事件渲染。"""
        from rich.rule import Rule

        if kind == "step_start":
            self.console.print(
                Rule(
                    f"[bold magenta]workflow 步骤: {payload['step']}[/bold magenta]（{payload['type']}）"
                )
            )
        elif kind == "step_done":
            output = str(payload.get("output", ""))
            preview = output[:400] + ("…" if len(output) > 400 else "")
            self.console.print(f"[dim]步骤 {payload['step']} 完成:\n{preview}[/dim]")
        elif kind == "step_skip":
            self.renderer.info(f"跳过步骤 {payload['step']}: {payload['reason']}")
        elif kind == "step_retry":
            self.renderer.info(
                f"步骤 {payload['step']} 第 {payload['attempt']}/{payload['max']} 次重试: {payload['error']}"
            )
        elif kind == "step_error":
            self.renderer.error(str(payload.get("message", "")))
        elif kind == "artifact":
            self.renderer.info(f"产出文件: {payload['path']}")

    def build_callbacks(self):
        from langcode.agent.runner import AgentCallbacks

        renderer = self.renderer

        def on_token(text: str) -> None:
            renderer.on_token(text)

        def on_tool_call(name: str, payload: dict[str, Any]) -> None:
            renderer.on_tool_call(name, payload)

        def on_tool_result(name: str, payload: dict[str, Any]) -> None:
            renderer.on_tool_result(name, payload)

        return AgentCallbacks(
            on_token=on_token,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
        )
