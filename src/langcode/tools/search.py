"""搜索工具：glob（路径匹配）与 grep（内容搜索）。

grep 优先走系统 ripgrep（rg，存在且版本可用时的主路径，多线程、大仓库快一个
数量级），rg 缺失或执行失败时回退纯 Python 实现（无 ripgrep 依赖）：整文件
读入、单文件 2MB 上限，小中型仓库可用；超大仓库性能有限，属已知取舍。
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
from pathlib import Path

import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

# 搜索时跳过的目录
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".ruff_cache", ".pytest_cache", "dist", "build", ".zcode"}
SKIP_FILES = {".DS_Store"}

# rg 可用性探测结果缓存（进程内一次；同步 subprocess.run，探测仅一次、耗时可忽略）
_RG_INFO: tuple[bool, str] | None = None


def _rg_available() -> tuple[bool, str]:
    """探测 ripgrep：存在且 --version 可解析。返回 (可用, 版本或原因)。"""
    global _RG_INFO
    if _RG_INFO is not None:
        return _RG_INFO
    exe = shutil.which("rg")
    if exe is None:
        _RG_INFO = (False, "系统未安装 ripgrep（rg）")
        return _RG_INFO
    try:
        import subprocess

        proc = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, timeout=5, check=False,
        )
        version = proc.stdout.splitlines()[0] if proc.stdout else ""
    except Exception:  # noqa: BLE001 —— 探测失败一律回退纯 Python
        _RG_INFO = (False, "ripgrep 探测失败")
        return _RG_INFO
    _RG_INFO = (bool(version), version or "ripgrep 探测失败")
    return _RG_INFO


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


async def _grep_with_ripgrep(
    root: Path,
    pattern: str,
    glob_filter: str | None,
    case_insensitive: bool,
    max_results: int,
) -> str:
    """rg 快路径：多线程、大仓库快一个数量级；输出与纯 Python 版相同的 文件:行号: 内容格式。"""
    cmd: list[str] = [
        "rg", "--line-number", "--with-filename", "--no-ignore", "--hidden",
        "--max-count", str(max_results), "-e", pattern, str(root),
    ]
    if case_insensitive:
        cmd.append("-i")
    if glob_filter:
        cmd += ["--glob", glob_filter]
    for skip in SKIP_DIRS:
        cmd += ["--glob", f"!{skip}"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        # 流式读行：达到 max_results 即停并杀进程——--max-count 是每文件
        # 上限，大仓库整段读入内存再截断会白白读海量结果
        lines: list[str] = []
        while len(lines) < max_results:
            line = await proc.stdout.readline()
            if not line:
                break
            lines.append(line.decode(errors="replace").strip()[:300])
        if lines:
            proc.kill()  # 已取够结果，剩余输出直接丢弃
        await proc.wait()
        if proc.returncode == 2:
            # rg 对非法正则等错误返回 2：回退纯 Python 走统一错误通道
            raise RuntimeError("ripgrep 解析失败")
    except (asyncio.TimeoutError, OSError) as exc:
        raise RuntimeError(f"ripgrep 执行失败: {exc}") from exc
    if not lines:
        return f"无匹配: {pattern}"
    if len(lines) == max_results:
        lines.append("…[结果已达上限，请缩小搜索范围]")
    return "\n".join(lines)


async def _grep_python(args: dict, root: Path, ctx: ToolContext) -> str:
    """纯 Python 回退：无 ripgrep 依赖，整文件读入、单文件 2MB 上限。"""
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


async def _run_grep(args: dict, ctx: ToolContext) -> str:
    root = Path(args["path"]) if args.get("path") else ctx.working_dir
    if not root.is_absolute():
        root = ctx.working_dir / root
    rg_ok, _reason = _rg_available()
    if rg_ok:
        try:
            return await _grep_with_ripgrep(
                root, args["pattern"], args.get("glob"), args["case_insensitive"], args["max_results"]
            )
        except (RuntimeError, OSError):
            pass  # rg 失败（非法正则/执行错误）回退纯 Python，错误走统一通道
    return await _grep_python(args, root, ctx)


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
