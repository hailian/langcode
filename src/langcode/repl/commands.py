"""slash 命令解析与内置命令表。

handler 签名统一为 (app, args)；命令由 REPL 主循环经 handle_command 分发。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langcode.config.models import PERMISSION_MODES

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
    # 清理 checkpointer 持久状态是异步操作；挂到 pending 协程槽由 process_input 等待
    app._pending_async = app.clear_history()


def _cmd_model(app: REPLApp, _args: str) -> None:
    provider = app.config.provider
    source = "mock（离线）" if provider.mock else provider.base_url
    # 端点/模型名来自配置（外部文本）：markup=False 防 `[/x]` 形态抛 MarkupError
    app.console.print(f"模型: {provider.model}  端点: {source}", markup=False)


def _cmd_tools(app: REPLApp, _args: str) -> None:
    specs = app.registry.all()
    lines = [f"  {spec.name:<12} {spec.description[:56]}" for spec in specs]
    app.console.print(f"[bold]工具（{len(specs)}）[/bold]")
    app.console.print("\n".join(lines))


def _cmd_version(app: REPLApp, _args: str) -> None:
    from langcode import __version__

    app.console.print(f"langcode {__version__}")


def _cmd_permissions(app: REPLApp, _args: str) -> None:
    from langcode.permission.service import PermissionService

    service: PermissionService = app.permission_service
    app.console.print(f"[bold]权限模式[/bold]: {service.mode}")
    for label, rules in (("allow", service.rules.allow), ("ask", service.rules.ask), ("deny", service.rules.deny)):
        if rules:
            # 规则文本来自配置（外部文本）：markup=False（与 /queue 同口径）
            app.console.print(f"{label}: {', '.join(rules)}", markup=False)
    entries = service.session_rules.list_entries()
    if entries:
        app.console.print("[bold]会话内放行[/bold]:")
        for tool, pattern in entries:
            # 会话放行 pattern 源自审批时的工具入参（模型可控文本）：markup=False
            app.console.print(f"  {tool}: {pattern}", markup=False)
    app.console.print("[dim]模式说明: plan=只读探索 build=默认确认写操作 edit=文件编辑免确认 yolo=全放行[/dim]")


def _cmd_mode(app: REPLApp, args: str) -> None:
    target = args.strip().lower()
    if not target:
        app.console.print(f"[bold]权限模式[/bold]: {app.permission_service.mode}")
        app.console.print(
            f"[dim]可选: {' / '.join(PERMISSION_MODES)}"
            f"（/mode <mode> 或 Shift+Tab 循环切换）[/dim]"
        )
        return
    if target not in PERMISSION_MODES:
        app.renderer.info(f"未知模式 {target}（可选: {' / '.join(PERMISSION_MODES)}）")
        return
    # 切换提示（含会话规则去向说明）由 set_permission_mode 统一输出，此处不再重复打印
    app.set_permission_mode(target)


def _list_sessions_coro(app: REPLApp):
    """会话列表协程（异步门面读库：同步 sqlite 不进事件循环）。

    独立构造协程供调用方直接 `app._pending_async = _list_sessions_coro(app)`：
    旧写法把列表逻辑内联在 _cmd_sessions 里，`/resume` 无参时经
    `_cmd_sessions(app, "")` 间接调用——函数内部先挂上协程、返回值 None
    又把 `_pending_async` 覆盖掉，列表不显示且协程从未被 await。
    """

    async def _list() -> None:
        sessions = await app.store.alist_sessions()
        if not sessions:
            app.console.print("（暂无会话）")
            return
        app.console.print("[bold]会话[/bold]（/resume <id 前缀> 恢复）")
        for record in sessions:
            current = " ←" if record.id == app.ctx.session_id else ""
            # 标题源自用户输入（外部文本）：markup=False（挂起协程段虽有兜底，渲染不吞字）
            app.console.print(f"  {record.id[:8]}  {record.updated_at}  {record.title}{current}", markup=False)

    return _list()


def _cmd_sessions(app: REPLApp, args: str) -> None:
    parts = args.split()
    if parts and parts[0] in ("delete", "rm"):
        if len(parts) < 2:
            app.renderer.info("用法: /sessions delete <id 前缀>（检查点数据与元数据一并删除）")
            return
        app._pending_async = app.delete_session_async(parts[1])
        return
    app._pending_async = _list_sessions_coro(app)


def _cmd_resume(app: REPLApp, args: str) -> None:
    target = args.strip()
    if not target:
        # 无参：列出会话供挑选（协程直接挂载，不经中间函数二次赋值）
        app._pending_async = _list_sessions_coro(app)
        return

    async def _resume() -> None:
        if await app.resume_session(target):
            record = await app.store.aget(app.ctx.session_id)
            app.renderer.info(f"已切换到会话 {record.id[:8]}: {record.title}")
        else:
            app.renderer.info(f"未找到会话（前缀不唯一或不存在）: {target}")

    app._pending_async = _resume()


def _cmd_new(app: REPLApp, _args: str) -> None:
    async def _new() -> None:
        session_id = await app.new_session()
        app.renderer.info(f"已开启新会话 {session_id[:8]}")

    app._pending_async = _new()


def _cmd_compact(app: REPLApp, _args: str) -> None:
    # 命令处理器是同步入口；把异步压缩挂到 app 的 pending 协程槽，由 process_input 等待
    app._pending_async = app.compact_now()


def _cmd_reload(app: REPLApp, _args: str) -> None:
    """/reload：重读配置文件并应用变化项（模型/权限/压缩），会话状态保留。"""
    app._pending_async = app.reload_config()


def _cmd_queue(app: REPLApp, args: str) -> None:
    """输入队列查看/清空：/queue 列序号队列项；/queue clear 清空。

    回合计中 Esc 监听捕获的按键入队（按 \\n/\\r 切行），回合结束后自动
    依次执行；用户可在此提前取消。
    """
    arg = args.strip().lower()
    if arg == "clear":
        app._input_queue = []
        app._queue_partial = ""
        app.renderer.info("已清空输入队列")
        return
    items = app._input_queue
    if not items:
        app.renderer.info("（输入队列为空）")
        return
    app.console.print(f"[bold]输入队列（{len(items)} 项）[/bold]")
    for idx, item in enumerate(items, start=1):
        preview = item if len(item) <= 60 else item[:60] + "…"
        # 队列项是回合期间捕获的用户按键（外部文本）：markup=False 防
        # rich 富文本标记（如 [/red]）抛 MarkupError——旧实现 markup=True
        # 渲染，handle_command 无 try 包裹时异常穿透 REPL 主循环崩溃
        app.console.print(f"  {idx}. {preview}", markup=False)
    app.console.print("[dim]（队列项在回合结束后自动执行；/queue clear 清空）[/dim]")


def _cmd_workflow(app: REPLApp, args: str) -> None:
    parts = args.split()
    if not parts or parts[0] in ("list", ""):
        from langcode.workflow.loader import discover_workflows

        found = discover_workflows(app.working_dir)
        if not found:
            app.console.print("（无可用 workflow；放在 .langcode/workflows/ 或 ~/.langcode/workflows/）")
            return
        app.console.print("[bold]可用 workflow[/bold]（/workflow run <name> [k=v ...]）")
        for name, path in found.items():
            app.console.print(f"  {name}: {path}", markup=False)  # 路径外部文本
        return
    if parts[0] == "run":
        if len(parts) < 2:
            app.renderer.info("用法: /workflow run <name|path> [key=value ...]")
            return
        inputs = dict(part.split("=", 1) for part in parts[2:] if "=" in part)
        app._pending_async = app.run_workflow(parts[1], inputs)
        return
    app.renderer.info(f"未知子命令 {parts[0]}（list | run）")


def _cmd_mcp(app: REPLApp, _args: str) -> None:
    if not app.mcp.config.enabled:
        app.console.print("MCP 未启用（config.mcp.enabled = true 开启）")
        return
    if not app.mcp.available():
        app.console.print('MCP 依赖未安装：pip install -e ".[mcp]"')
        return
    statuses = app.mcp.status_list()
    if not statuses:
        app.console.print("（未配置 MCP server；config.mcp.servers 添加）")
        return
    app.console.print("[bold]MCP server[/bold]")
    for status in statuses:
        style = "green" if status.connected else "red"
        state_text = f"已连接（{status.tool_count} 个工具）" if status.connected else f"未连接（{status.error}）"
        # 名称/错误均为外部文本：markup=False，颜色经 style 参数施加（0.2.0 既有口径）
        app.console.print(f"  {status.name} [{status.type}]: {state_text}", style=style, markup=False)


def _cmd_hooks(app: REPLApp, _args: str) -> None:
    cfg = app.hooks.config
    if not cfg.enabled:
        app.console.print("hooks 未启用（config.hooks.enabled = true 开启）")
        return
    app.console.print(f"[bold]hooks[/bold] timeout={cfg.timeout_ms}ms max_output={cfg.max_output_bytes}B")
    for event, groups in cfg.events.items():
        app.console.print(f"  [bold]{event}[/bold]: {len(groups)} 组")
        for group in groups:
            matcher = group.matcher or "（全部）"
            commands = ", ".join(h.command for h in group.hooks)
            app.console.print(f"    matcher={matcher} → {commands}", markup=False)  # 命令外部文本


def _cmd_skills(app: REPLApp, _args: str) -> None:
    if not app.skills:
        app.console.print("（无可用技能；放在 .langcode/skills/<name>/SKILL.md 或 ~/.langcode/skills/）")
        return
    app.console.print("[bold]技能[/bold]（skill 工具加载全文）")
    for skill in app.skills.values():
        # 名称/描述来自外部定义文件：markup=False（`[/x]` 形态防击穿 REPL）
        app.console.print(f"  {skill.name}（{skill.source}）: {skill.description}", markup=False)


def _cmd_agents(app: REPLApp, _args: str) -> None:
    app.console.print("[bold]子代理类型[/bold]（task 工具派发）")
    for profile in app.agent_profiles.values():
        mode = "plan/只读" if profile.permission_mode == "plan" else "auto"
        # 名称/描述来自外部定义文件：markup=False（`[/x]` 形态防击穿 REPL）
        app.console.print(f"  {profile.name}（{profile.source}, {mode}）: {profile.description}", markup=False)


BUILTIN_COMMANDS: list[SlashCommand] = [
    SlashCommand("help", "显示本帮助", _cmd_help),
    SlashCommand("model", "查看当前模型配置", _cmd_model),
    SlashCommand("tools", "列出已注册工具", _cmd_tools),
    SlashCommand("permissions", "查看权限模式与规则", _cmd_permissions),
    SlashCommand("mode", "查看/切换权限模式: /mode <plan|build|edit|yolo>", _cmd_mode),
    SlashCommand("sessions", "列出会话；/sessions delete <id 前缀> 删除", _cmd_sessions),
    SlashCommand("resume", "恢复会话 /resume <id 前缀>", _cmd_resume),
    SlashCommand("new", "开启新会话", _cmd_new),
    SlashCommand("agents", "列出子代理类型", _cmd_agents),
    SlashCommand("skills", "列出可用技能", _cmd_skills),
    SlashCommand("hooks", "查看 hooks 配置", _cmd_hooks),
    SlashCommand("mcp", "查看 MCP server 状态", _cmd_mcp),
    SlashCommand("workflow", "workflow 列表/运行: /workflow list | run <name> [k=v]", _cmd_workflow),
    SlashCommand("compact", "手动压缩上下文（摘要替换旧消息）", _cmd_compact),
    SlashCommand("reload", "重读配置文件并应用变化（模型/权限/压缩）", _cmd_reload),
    SlashCommand("queue", "查看/清空输入队列: /queue | /queue clear", _cmd_queue),
    SlashCommand("clear", "清空本轮会话上下文", _cmd_clear),
    SlashCommand("version", "显示版本", _cmd_version),
    SlashCommand("quit", "退出（/exit 同义）", _cmd_quit),
    SlashCommand("exit", "退出", _cmd_quit),
]
