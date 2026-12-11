"""slash 命令解析与内置命令表。

返回 (handled, should_quit)；handled=False 表示按普通输入交给 agent。
后续功能提交（permission/session/workflow/mcp）会向此表注册新命令。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langcode.repl.app import REPLApp


@dataclass
class SlashCommand:
    name: str
    help: str
    handler: Callable[[REPLApp, str], None]


def parse_command(text: str) -> tuple[str, str] | None:
    """解析 "/cmd args"；非命令返回 None。"""
    if not text.startswith("/"):
        return None
    parts = text[1:].split(maxsplit=1)
    if not parts:
        return None
    return parts[0], parts[1] if len(parts) > 1 else ""


def _cmd_help(app: REPLApp, _args: str) -> None:
    lines = [f"  /{cmd.name:<12} {cmd.help}" for cmd in app.commands]
    app.console.print("[bold]可用命令[/bold]")
    app.console.print("\n".join(lines))


def _cmd_quit(app: REPLApp, _args: str) -> None:
    app.request_quit = True


def _cmd_clear(app: REPLApp, _args: str) -> None:
    app.clear_history()


def _cmd_model(app: REPLApp, _args: str) -> None:
    provider = app.config.provider
    source = "mock（离线）" if provider.mock else provider.base_url
    app.console.print(f"模型: [bold]{provider.model}[/bold]  端点: {source}")


def _cmd_tools(app: REPLApp, _args: str) -> None:
    specs = app.registry.all()
    lines = [f"  {spec.name:<12} {spec.description[:56]}" for spec in specs]
    app.console.print(f"[bold]工具（{len(specs)}）[/bold]")
    app.console.print("\n".join(lines))


def _cmd_version(app: REPLApp, _args: str) -> None:
    from langcode import __version__

    app.console.print(f"langcode {__version__}")


BUILTIN_COMMANDS: list[SlashCommand] = [
    SlashCommand("help", "显示本帮助", _cmd_help),
    SlashCommand("model", "查看当前模型配置", _cmd_model),
    SlashCommand("tools", "列出已注册工具", _cmd_tools),
    SlashCommand("clear", "清空本轮会话上下文", _cmd_clear),
    SlashCommand("version", "显示版本", _cmd_version),
    SlashCommand("quit", "退出（/exit 同义）", _cmd_quit),
    SlashCommand("exit", "退出", _cmd_quit),
]
