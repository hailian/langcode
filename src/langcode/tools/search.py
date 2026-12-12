"""搜索工具：glob（路径匹配）与 grep（内容搜索）。

grep 为纯 Python 实现（无 ripgrep 依赖）：整文件读入、单文件 2MB 上限，
在小中型仓库可用性良好；超大仓库性能有限，属已知取舍。
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

# 搜索时跳过的目录
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".ruff_cache", ".pytest_cache", "dist", "build", ".zcode"}
SKIP_FILES = {".DS_Store"}


class GlobArgs(pydantic.BaseModel):
    pattern: str = pydantic.Field(description="glob 模式，如 src/**/*.py 或 *.md")
    path: str | None = pydantic.Field(default=None, description="搜索根目录（默认工作目录）")


async def _run_glob(args: dict, ctx: ToolContext) -> str:
    root = Path(args["path"]) if args.get("path") else ctx.working_dir
    if not root.is_absolute():
        root = ctx.working_dir / root
    matches: list[str] = []
    truncated = False
    for path in sorted(root.glob(args["pattern"])):
        rel = path.relative_to(ctx.working_dir) if path.is_relative_to(ctx.working_dir) else path
        matches.append(f"{rel}/" if path.is_dir() else str(rel))
        if len(matches) >= 200:
            truncated = True
            break
    if not matches:
        return f"无匹配: {args['pattern']}（根目录 {root}）"
    out = "\n".join(matches)
    if truncated:
        out += "\n…[匹配已达 200 条上限，已截断；请缩小 pattern 或指定更深的 path]"
    return out


class GrepArgs(pydantic.BaseModel):
    pattern: str = pydantic.Field(description="正则表达式（Python 语法）")
    path: str | None = pydantic.Field(default=None, description="搜索根目录或单文件（默认工作目录）")
    glob: str | None = pydantic.Field(default=None, description="文件名过滤，如 *.py")
    case_insensitive: bool = pydantic.Field(default=False, description="忽略大小写")
    max_results: int = pydantic.Field(default=100, ge=1, le=500, description="最多返回条数")


def _iter_files(root: Path, glob_filter: str | None):
    """递归产出待搜索文件（跳过常见噪音目录）。"""
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name in SKIP_FILES:
                continue
            if glob_filter and not fnmatch.fnmatch(name, glob_filter):
                continue
            yield Path(dirpath) / name


async def _run_grep(args: dict, ctx: ToolContext) -> str:
    root = Path(args["path"]) if args.get("path") else ctx.working_dir
    if not root.is_absolute():
        root = ctx.working_dir / root
    flags = re.IGNORECASE if args["case_insensitive"] else 0
    try:
        regex = re.compile(args["pattern"], flags)
    except re.error as exc:
        # 抛出走 run_tool 统一错误通道（ok=False），模型可据此自纠错
        raise ValueError(f"非法正则: {exc}") from exc
    lines_out: list[str] = []
    for file in _iter_files(root, args.get("glob")):
        try:
            if file.stat().st_size > 2 * 1024 * 1024:
                continue
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = file.relative_to(ctx.working_dir) if file.is_relative_to(ctx.working_dir) else file
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                lines_out.append(f"{rel}:{lineno}: {line.strip()[:300]}")
                if len(lines_out) >= args["max_results"]:
                    lines_out.append("…[结果已达上限，请缩小搜索范围]")
                    return "\n".join(lines_out)
    return "\n".join(lines_out) if lines_out else f"无匹配: {args['pattern']}"


def glob_tool() -> ToolSpec:
    return ToolSpec(
        name="glob",
        description="按 glob 模式匹配文件路径（支持 ** 递归），用于定位文件而不读内容。",
        handler=_run_glob,
        args_model=GlobArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.LOW,
        side_effect_scope=SideEffectScope.NONE,
    )


def grep_tool() -> ToolSpec:
    return ToolSpec(
        name="grep",
        description="在文件内容中做正则搜索，输出 文件:行号: 内容；支持文件名过滤与大小写开关。",
        handler=_run_grep,
        args_model=GrepArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.LOW,
        side_effect_scope=SideEffectScope.NONE,
    )
