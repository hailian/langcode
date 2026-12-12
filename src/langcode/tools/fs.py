"""文件工具：read_file / write_file / edit_file（带先读后改校验）。

"已读"状态保存在 ToolContext.extra["read_state"]（会话级），记录读取时的
mtime_ns/size/行数快照；write/edit 前校验：
1) 文件在本会话读过（新会话必须重新读，状态不跨会话残留）
2) 文件自读取后未被外部修改（mtime/size 不一致则拒绝，防基于过期内容编辑）

内容保真：读写一律走字节（decode/encode + write_bytes），不做通用换行
翻译（CRLF 原样保留）；非 UTF-8 文件 read_file 按替换字符显示并在快照里
记 utf8=False，edit_file 拒绝编辑（防 U+FFFD 写回永久损坏原字节）。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

READ_STATE_KEY = "read_state"


def _read_state_of(ctx: ToolContext) -> dict[str, dict[str, Any]]:
    return ctx.extra.setdefault(READ_STATE_KEY, {})


def _resolve(ctx: ToolContext, raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = ctx.working_dir / path
    return path.resolve()


def _stat_of(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _decode_file_bytes(path: Path) -> tuple[str, bool]:
    """读字节解码为文本，返回 (内容, 是否严格 UTF-8)。

    非 UTF-8 文件以 errors="replace" 解码仅供查看（read_file 显示），
    并在 read_state 里记 utf8=False——edit 据此拒绝：replace 产生的
    U+FFFD 一旦写回，原字节永久丢失。解码从字节进行（不走 text mode
    的通用换行翻译），\r\n 原样保留，配合 write_bytes 写回实现行尾保真。

    同步阻塞 I/O：调用方经 asyncio.to_thread 执行，避免大文件卡住事件循环。
    """
    data = path.read_bytes()
    try:
        return data.decode("utf-8"), True
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace"), False


def _check_stale(ctx: ToolContext, path: Path) -> str | None:
    """文件自读取后被外部修改返回提示；未读过返回 None（由调用方另行处理）。"""
    record = _read_state_of(ctx).get(str(path))
    if record is None:
        return None
    try:
        mtime_ns, size = _stat_of(path)
    except OSError:
        return None
    if (record["mtime_ns"], record["size"]) != (mtime_ns, size):
        return (
            f"文件在 read_file 之后被外部修改过（记录 {record['size']}B/{record['mtime_ns']}，"
            f"当前 {size}B/{mtime_ns}），内容快照已过期；请重新 read_file 获取最新内容后再操作: {path}"
        )
    return None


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


# read_file 全量读入前的字节上限（grep 回退路径有 2MB 防线，read_file 此前没有）：
# 超大文件（minidump/数据集/视频等）逐行编号没有意义，引导改用 bash 分段取
MAX_READ_FILE_BYTES = 10 * 1024 * 1024


async def _run_read(args: dict, ctx: ToolContext) -> str:
    path = _resolve(ctx, args["file_path"])
    if not path.is_file():
        raise ValueError(f"文件不存在: {path}")
    try:
        stat = path.stat()
        if stat.st_size > MAX_READ_FILE_BYTES:
            raise ValueError(
                f"文件过大（{stat.st_size} 字节 > {MAX_READ_FILE_BYTES} 上限），"
                f"拒绝全量读入：{path}。超大文件请用 bash 分段提取"
                f"（如 sed -n '1000,1100p' 或 head -c 1M 截取），或用 offset/limit 配合分页读小文件"
            )
        content, strict_utf8 = await asyncio.to_thread(_decode_file_bytes, path)
        mtime_ns, size = stat.st_mtime_ns, stat.st_size
    except OSError as exc:
        raise ValueError(f"读取失败: {exc}") from exc
    lines = content.splitlines()
    _read_state_of(ctx)[str(path)] = {
        "mtime_ns": mtime_ns, "size": size, "lines": len(lines), "utf8": strict_utf8,
    }
    offset, limit = args["offset"] - 1, args["limit"]
    window = lines[offset : offset + limit]
    numbered = "\n".join(f"{offset + i + 1}\t{line}" for i, line in enumerate(window))
    header = f"{path}（共 {len(lines)} 行）"
    if offset > 0 or offset + limit < len(lines):
        header += f"，显示 {offset + 1}-{min(offset + limit, len(lines))} 行"
    if not strict_utf8:
        header += "；注意：文件不是有效 UTF-8，内容按替换字符显示，edit_file 将拒绝编辑（请先转码）"
    return f"{header}\n{numbered}" if numbered else f"{path}（空文件）"


class WriteFileArgs(pydantic.BaseModel):
    file_path: str = pydantic.Field(description="目标文件路径")
    content: str = pydantic.Field(description="完整文件内容")


async def _run_write(args: dict, ctx: ToolContext) -> str:
    path = _resolve(ctx, args["file_path"])
    outside = _check_outside_workspace(ctx, path)
    exists = path.exists()
    if exists:
        record = _read_state_of(ctx).get(str(path))
        if record is None:
            raise ValueError(f"文件已存在但未读过，拒绝盲目覆盖（先 read_file 再 write_file）: {path}")
        stale = _check_stale(ctx, path)
        if stale:
            raise ValueError(stale)
    path.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(path.write_bytes, args["content"].encode("utf-8"))
    mtime_ns, size = _stat_of(path)
    _read_state_of(ctx)[str(path)] = {"mtime_ns": mtime_ns, "size": size, "lines": len(args["content"].splitlines()), "utf8": True}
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
    record = _read_state_of(ctx).get(str(path))
    if record is None:
        raise ValueError(f"编辑前必须先 read_file（先读后改）: {path}")
    stale = _check_stale(ctx, path)
    if stale:
        raise ValueError(stale)
    if not record.get("utf8", True):
        raise ValueError(
            f"文件不是有效 UTF-8 编码（read_file 时已按替换字符显示），拒绝编辑："
            f"部分替换会把 U+FFFD 写回、原字节永久丢失；请先转码（如 iconv -f gbk -t utf-8）或用 write_file 整体重写: {path}"
        )
    content, _ = await asyncio.to_thread(_decode_file_bytes, path)
    old, new = args["old_string"], args["new_string"]
    if old == new:
        raise ValueError("old_string 与 new_string 相同")
    count = content.count(old)
    if count == 0 and "\r\n" in content and "\r" not in old:
        # CRLF 文件：模型从 read_file 显示复制的是 LF 版本，按 \r\n 重试对齐
        crlf_old = old.replace("\n", "\r\n")
        count = content.count(crlf_old)
        if count:
            old, new = crlf_old, new.replace("\n", "\r\n")
    if count == 0:
        hint = _edit_mismatch_hint(content, old, path)
        raise ValueError(f"old_string 在文件中未找到（注意精确匹配，含空白）: {path}\n{hint}")
    if count > 1 and not args["replace_all"]:
        raise ValueError(f"old_string 匹配 {count} 处，需唯一；可加 replace_all=true 或扩大上下文")
    if args["replace_all"]:
        content = content.replace(old, new)
    else:
        content = content.replace(old, new, 1)
    # write_bytes 保真：不做编码转换，不翻译换行（\r\n 原样保留）
    await asyncio.to_thread(path.write_bytes, content.encode("utf-8"))
    mtime_ns, size = _stat_of(path)
    _read_state_of(ctx)[str(path)] = {"mtime_ns": mtime_ns, "size": size, "lines": len(content.splitlines()), "utf8": True}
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
        resume_hint="文件过大时用 offset/limit 分页读取后续内容。",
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
