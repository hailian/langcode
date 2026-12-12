"""rich 渲染：流式 token、工具调用卡片、最终消息。"""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel


def summarize_args(args: dict[str, Any], limit: int = 120) -> str:
    """工具参数摘要：单行 JSON，超长截断。"""
    try:
        text = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(args)
    return text if len(text) <= limit else text[:limit] + "…"


def summarize_output(output: str, limit: int = 400) -> str:
    """工具输出预览：首行 + 超长截断。"""
    first_line = output.splitlines()[0] if output else ""
    if len(output) > limit:
        return first_line[:limit] + f" …[共 {len(output)} 字符]"
    return output


class Renderer:
    """把 AgentCallbacks 事件渲染到终端。"""

    def __init__(self, console: Console | None = None, verbose: bool = False) -> None:
        self.console = console or Console()
        self.verbose = verbose
        self._streaming = False

    def on_token(self, text: str) -> None:
        if not self._streaming:
            self.console.print("[bold cyan]assistant[/bold cyan] ", end="")
            self._streaming = True
        self.console.print(text, end="", markup=False, highlight=False, soft_wrap=True)

    def end_stream(self) -> bool:
        """结束 token 流式输出；返回本轮是否发生过流式打印。"""
        streamed = self._streaming
        if self._streaming:
            self.console.print()
            self._streaming = False
        return streamed

    def on_tool_call(self, name: str, payload: dict[str, Any]) -> None:
        self.end_stream()
        args = payload.get("args") or {}
        # 参数/输出是外部内容，可能含 [xx] 形式的富文本标记：标记只用于前缀，正文 markup=False 打印防吞字
        self.console.print(f"[magenta]→ {name}[/magenta]", end=" ")
        self.console.print(summarize_args(args), markup=False, highlight=False, soft_wrap=True)

    def on_tool_result(self, name: str, payload: dict[str, Any]) -> None:
        ok = payload.get("ok", True)
        output = payload.get("output", "")
        style = "dim" if ok else "bold red"
        prefix = "✓" if ok else "✗"
        if self.verbose:
            self.console.print(f"[{style}]{prefix} {name}[/]", markup=True)
            self.console.print(output, markup=False, highlight=False, soft_wrap=True)
        else:
            self.console.print(f"[{style}]{prefix} {name}:[/]", markup=True, end=" ")
            self.console.print(summarize_output(output), markup=False, highlight=False, soft_wrap=True)

    def assistant_markdown(self, text: str) -> None:
        """整段 Markdown 渲染（verbose 或无 token 流时用）。"""
        self.end_stream()
        self.console.print(Panel(Markdown(text), border_style="cyan", title="assistant", title_align="left"))

    def error(self, message: str) -> None:
        self.end_stream()
        # message 来自异常/外部内容，可能含 [Errno 2] 等 markup 形式文本：markup=False 防吞字
        self.console.print("[bold red]错误:[/bold red]", markup=True, end=" ")
        self.console.print(message, markup=False, highlight=False, soft_wrap=True)

    def info(self, message: str) -> None:
        # 同 error：外部文本不经 markup 解析，dim 样式经 style 参数施加
        self.console.print(message, markup=False, highlight=False, soft_wrap=True, style="dim")
