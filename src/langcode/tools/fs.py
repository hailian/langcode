"""文件工具：read_file / write_file / edit_file（带先读后改校验）。"""

from __future__ import annotations

from pathlib import Path

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

# 会话内"已读"记录：Edit/Write 校验先读后改
_read_state: dict[str, int] = {}  # 绝对路径 -> 已读时的行数快照


def _resolve(ctx: ToolContext, raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = ctx.working_dir / path
    return path.resolve()


def _check_outside_workspace(ctx: ToolContext, path: Path) -> str | None:
    """越出工作目录的绝对路径写入返回警告说明（允许但要求模型有明确理由）。"""
    try:
        path.relative_to(ctx.working_dir.resolve())
    except ValueError:
        return f"（注意：路径 {path} 在工作目录 {ctx.working_dir} 之外）"
    return None


class ReadFileArgs(pydantic.BaseModel):
    file_path: str = pydantic.Field(description="文件路径（绝对或相对工作目录）")
    offset: int = pydantic.Field(default=1, ge=1, description="起始行号（1-based）")
    limit: int = pydantic.Field(default=2000, ge=1, description="最多读取行数")


async def _run_read(args: dict, ctx: ToolContext) -> str:
    path = _resolve(ctx, args["file_path"])
    if not path.is_file():
        raise ValueError(f"文件不存在: {path}")
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ValueError(f"读取失败: {exc}") from exc
    _read_state[str(path)] = len(lines)
    offset, limit = args["offset"] - 1, args["limit"]
    window = lines[offset : offset + limit]
    numbered = "\n".join(f"{offset + i + 1}\t{line}" for i, line in enumerate(window))
    header = f"{path}（共 {len(lines)} 行）"
    if offset > 0 or offset + limit < len(lines):
        header += f"，显示 {offset + 1}-{min(offset + limit, len(lines))} 行"
    return f"{header}\n{numbered}" if numbered else f"{path}（空文件）"


class WriteFileArgs(pydantic.BaseModel):
    file_path: str = pydantic.Field(description="目标文件路径")
    content: str = pydantic.Field(description="完整文件内容")


async def _run_write(args: dict, ctx: ToolContext) -> str:
    path = _resolve(ctx, args["file_path"])
    outside = _check_outside_workspace(ctx, path)
    exists = path.exists()
    if exists and str(path) not in _read_state:
        raise ValueError(f"文件已存在但未读过，拒绝盲目覆盖（先 read_file 再 write_file）: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(args["content"], encoding="utf-8")
    _read_state[str(path)] = len(args["content"].splitlines())
    note = outside or ""
    action = "覆盖" if exists else "创建"
    return f"已{action} {path}（{len(args['content'])} 字符）{note}"


class EditFileArgs(pydantic.BaseModel):
    file_path: str = pydantic.Field(description="目标文件路径（必填，绝对路径或从工作目录起的相对路径）")
    old_string: str = pydantic.Field(description="要替换的原文（必填，逐字复制自 read_file 输出并去掉行号，含缩进/空白）")
    new_string: str = pydantic.Field(description="替换后的文本（必填）")
    replace_all: bool = pydantic.Field(default=False, description="替换全部匹配而非仅第一处")


def _edit_mismatch_hint(content: str, old: str, path: Path) -> str:
    """old_string 未命中时，给出文件中真实的相关片段，帮助模型自我纠正。"""
    lines = content.splitlines()
    old_lines = old.splitlines()
    probe = (old_lines[0] if old_lines else "").strip()[:40]
    if not probe:
        return "请先用 read_file 读取该文件，再逐字复制真实原文作为 old_string。"
    hit = -1
    for needle in (probe, probe[:12]):
        if not needle:
            continue
        for i, line in enumerate(lines):
            if needle in line:
                hit = i
                break
        if hit >= 0:
            break
    if hit < 0:
        return "未找到相似内容，请先 read_file 重新读取文件，再逐字复制原文（含缩进/空白）。"
    start = max(0, hit - 1)
    snippet = "\n".join(f"{j + 1}\t{lines[j]}" for j in range(start, min(len(lines), start + 6)))
    return (
        f"找到可能相关的真实内容（第 {start + 1} 行起）：\n{snippet}\n"
        "请复制上面的原文（去掉行号）作为 old_string，或先 read_file 重新读取。"
    )


async def _run_edit(args: dict, ctx: ToolContext) -> str:
    path = _resolve(ctx, args["file_path"])
    if not path.is_file():
        raise ValueError(f"文件不存在: {path}")
    if str(path) not in _read_state:
        raise ValueError(f"编辑前必须先 read_file（先读后改）: {path}")
    content = path.read_text(encoding="utf-8", errors="replace")
    old, new = args["old_string"], args["new_string"]
    if old == new:
        raise ValueError("old_string 与 new_string 相同")
    count = content.count(old)
    if count == 0:
        hint = _edit_mismatch_hint(content, old, path)
        raise ValueError(f"old_string 在文件中未找到（注意精确匹配，含空白）: {path}\n{hint}")
    if count > 1 and not args["replace_all"]:
        raise ValueError(f"old_string 匹配 {count} 处，需唯一；可加 replace_all=true 或扩大上下文")
    if args["replace_all"]:
        content = content.replace(old, new)
    else:
        content = content.replace(old, new, 1)
    path.write_text(content, encoding="utf-8")
    _read_state[str(path)] = len(content.splitlines())
    return f"已编辑 {path}（{count if args['replace_all'] else 1} 处替换）"


def read_file_tool() -> ToolSpec:
    return ToolSpec(
        name="read_file",
        description="读取文件内容（带行号），可用 offset/limit 读大文件片段。编辑或覆盖文件前必须先读。",
        handler=_run_read,
        args_model=ReadFileArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.LOW,
        side_effect_scope=SideEffectScope.NONE,
    )


def write_file_tool() -> ToolSpec:
    return ToolSpec(
        name="write_file",
        description="创建或覆盖文件（完整内容）。已存在的文件必须先 read_file。",
        handler=_run_write,
        args_model=WriteFileArgs,
        read_only=False,
        concurrent_safe=False,
        risk_level=RiskLevel.MEDIUM,
        side_effect_scope=SideEffectScope.WORKSPACE,
    )


def edit_file_tool() -> ToolSpec:
    return ToolSpec(
        name="edit_file",
        description="对文件做精确字符串替换（old_string 必须唯一，可 replace_all）。编辑前必须先 read_file。",
        handler=_run_edit,
        args_model=EditFileArgs,
        read_only=False,
        concurrent_safe=False,
        risk_level=RiskLevel.MEDIUM,
        side_effect_scope=SideEffectScope.WORKSPACE,
    )
