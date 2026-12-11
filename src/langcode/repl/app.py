"""REPL 应用：装配 配置→模型→工具→runner，处理输入循环与 slash 命令。"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage
from rich.console import Console

from langcode.config.models import langcodeConfig
from langcode.llm.factory import build_model
from langcode.repl.commands import BUILTIN_COMMANDS, SlashCommand, parse_command
from langcode.repl.renderer import Renderer
from langcode.tools.base import ToolContext
from langcode.tools.registry import ToolRegistry, create_default_registry


class REPLApp:
    """一个应用实例对应一个会话；交互循环与 -p 单轮模式共用。"""

    def __init__(
        self,
        config: langcodeConfig,
        working_dir: Path | None = None,
        console: Console | None = None,
        registry: ToolRegistry | None = None,
        verbose: bool = False,
        thread_id: str | None = None,
        headless: bool = False,
    ) -> None:
        self.config = config
        self.console = console or Console()
        self.registry = registry or create_default_registry()
        self.ctx = ToolContext(
            working_dir=working_dir or Path.cwd(),
            session_id=uuid.uuid4().hex,
            extra={"todo_store": []},
        )
        self.renderer = Renderer(self.console, verbose=verbose)
        self.verbose = verbose
        self.commands: list[SlashCommand] = list(BUILTIN_COMMANDS)
        self.request_quit = False
        self.history: list[AnyMessage] = []
        self.streamed_last_turn = False
        self._thread_id = thread_id
        self._runner = None  # 惰性构建：模型缺 key 时把报错留给调用方处理
        self._model = None
        # 权限：服务 + broker（可由测试/嵌入方注入覆盖）
        from langcode.permission.broker import (
            AllowAllBroker,
            DenyAllBroker,
            InteractiveApprovalBroker,
        )
        from langcode.permission.service import PermissionService

        self.permission_service = PermissionService(
            config=config.permission,
            mode=config.permission.mode,
        )
        if config.permission.mode == "yolo":
            self.approval_broker = AllowAllBroker()
        elif headless:
            self.approval_broker = DenyAllBroker()
        else:
            self.approval_broker = InteractiveApprovalBroker(self.console)

    @property
    def runner(self):
        if self._runner is None:
            self._model = build_model(self.config)
            from langcode.agent.runner import AgentRunner

            self._runner = AgentRunner(
                self._model,
                self.registry,
                self.ctx,
                thread_id=self._thread_id,
                permission_service=self.permission_service,
                approval_broker=self.approval_broker,
            )
        return self._runner

    # ---- 输入处理 ----

    def clear_history(self) -> None:
        """清空对话上下文（todo 清单保留）。"""
        self.history = []
        if self._runner is not None:
            self._runner.last_values = {}

    def handle_command(self, text: str) -> bool:
        """执行 slash 命令；返回 False 表示命令未识别。"""
        parsed = parse_command(text)
        if parsed is None:
            return False
        name, args = parsed
        for cmd in self.commands:
            if cmd.name == name:
                cmd.handler(self, args)
                return True
        self.renderer.info(f"未知命令 /{name}，/help 查看可用命令")
        return True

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

    async def process_input(self, user_text: str) -> AIMessage | None:
        """处理一条用户输入（命令或对话），返回最终 assistant 消息。"""
        stripped = user_text.strip()
        if not stripped:
            return None
        if stripped.startswith("/"):
            if self.handle_command(stripped):
                return None
        try:
            final = await self.runner.run(stripped, self.build_callbacks(), history=self.history)
        except Exception as exc:  # noqa: BLE001
            self.renderer.error(f"{type(exc).__name__}: {exc}")
            return None
        self.history = list(self.runner.last_values.get("messages", self.history))
        self.streamed_last_turn = self.renderer.end_stream()
        return final

    async def run_once(self, prompt: str) -> str | None:
        """-p 无交互模式：单轮执行，返回最终文本。"""
        final = await self.process_input(prompt)
        if final is None:
            return None
        if final.content and not self.streamed_last_turn:
            # 没有走 token 流（如非流式模型）时整段输出
            self.renderer.assistant_markdown(final.content)
        else:
            self.renderer.end_stream()
        return final.content

    async def run_interactive(self) -> int:
        """REPL 主循环。"""
        provider = self.config.provider
        model_label = f"{provider.model}（mock）" if provider.mock else provider.model
        self.renderer.info(f"langcode 已就绪 · {model_label} · /help 查看命令 · /quit 退出")
        while not self.request_quit:
            try:
                user_text = self.console.input("[bold green]you >[/bold green] ")
            except (KeyboardInterrupt, EOFError):
                break
            await self.process_input(user_text)
            if self.request_quit:
                break
        self.renderer.info("再见")
        return 0
