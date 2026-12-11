"""工具注册表：名字查重、LangChain 工具投影、按名过滤。"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

from langcode.tools.base import ToolContext, ToolSpec


class ToolRegistry:
    """统一注册表：内置工具、子代理工具、MCP 工具都注册到这里。"""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"工具重名注册: {spec.name}")
        self._specs[spec.name] = spec

    def register_all(self, specs: list[ToolSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return sorted(self._specs)

    def all(self) -> list[ToolSpec]:
        return [self._specs[name] for name in self.names()]

    def filter_names(self, allowed: set[str] | None, disallowed: set[str] | None = None) -> ToolRegistry:
        """派生子注册表（子代理按 profile 裁剪工具用）。"""
        child = ToolRegistry()
        for spec in self.all():
            if allowed is not None and spec.name not in allowed:
                continue
            if disallowed and spec.name in disallowed:
                continue
            child.register(spec)
        return child

    def to_langchain_tools(self, ctx: ToolContext) -> list[StructuredTool]:
        """投影为 LangChain StructuredTool（供 bind_tools 下发模型）。

        每个 Spec 包一层把 kwargs dict 转给统一执行入口 run_tool，
        保证校验/超时/截断对所有工具一致。
        """
        from langcode.tools.base import run_tool

        tools: list[StructuredTool] = []
        for spec in self.all():

            def _make_runner(current: ToolSpec):
                async def _runner(**kwargs: Any) -> str:
                    outcome = await run_tool(current, kwargs, ctx)
                    return outcome.output

                return _runner

            tools.append(
                StructuredTool(
                    name=spec.name,
                    description=spec.description,
                    args_schema=spec.args_model,
                    coroutine=_make_runner(spec),
                )
            )
        return tools


def create_default_registry() -> ToolRegistry:
    """内置工具注册表（各工具模块在此挂载）。"""
    from langcode.tools.bash import bash_tool
    from langcode.tools.fs import edit_file_tool, read_file_tool, write_file_tool
    from langcode.tools.search import glob_tool, grep_tool
    from langcode.tools.skill import skill_tool
    from langcode.tools.task import task_tool
    from langcode.tools.todo import todo_read_tool, todo_write_tool
    from langcode.tools.webfetch import webfetch_tool

    registry = ToolRegistry()
    registry.register_all(
        [
            bash_tool(),
            read_file_tool(),
            write_file_tool(),
            edit_file_tool(),
            glob_tool(),
            grep_tool(),
            webfetch_tool(),
            todo_write_tool(),
            todo_read_tool(),
            task_tool(),
            skill_tool(),
        ]
    )
    return registry
