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

from langcode.proc_util import STREAM_LINE_LIMIT
from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

# 搜索时跳过的目录
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".ruff_cache", ".pytest_cache", "dist", "build", ".zcode"}
SKIP_FILES = {".DS_Store"}


def _effective_skip_dirs(ctx: ToolContext) -> set[str]:
    """内置 SKIP_DIRS + 用户配置的附加跳过目录（search.skip_dirs 经 ctx.extra 注入）。

    配置项支持两种写法：目录名（如 `fixtures`，按相对路径任一段匹配，与内置
    SKIP_DIRS 同口径）与相对路径（如 `tests/fixtures`，同时注册其末段名——
    两种写法都按名匹配，配置项按名注册后统一走段匹配）。
    """
    extra = ctx.extra.get("skip_dirs") or []
    effective = set(SKIP_DIRS)
    for entry in extra:
        if not entry:
            continue
        effective.add(entry)
        if "/" in entry:
            effective.add(entry.rsplit("/", 1)[-1])
    return effective

# glob 结果条数上限
GLOB_MAX_RESULTS = 200
# grep 单行输出截断长度
_LINE_CLIP = 300
# rg 子进程超时（秒）：快路径也应有时限，超时杀进程并回退纯 Python
RG_TIMEOUT_S = 30.0

# rg 可用性探测结果缓存（进程内一次）
_RG_INFO: tuple[bool, str] | None = None


async def _rg_available() -> tuple[bool, str]:
    """探测 ripgrep：存在且 --version 可解析。返回 (可用, 版本或原因)。

    异步探测（带超时与进程回收），不阻塞事件循环；失败一律回退纯 Python。
    """
    global _RG_INFO
    if _RG_INFO is not None:
        return _RG_INFO
    exe = shutil.which("rg")
    if exe is None:
        _RG_INFO = (False, "系统未安装 ripgrep（rg）")
        return _RG_INFO
    try:
        proc = await asyncio.create_subprocess_exec(
            exe, "--version",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            _RG_INFO = (False, "ripgrep 探测超时")
            return _RG_INFO
        version = stdout.decode(errors="replace").splitlines()[0] if stdout else ""
    except OSError:
        _RG_INFO = (False, "ripgrep 探测失败")
        return _RG_INFO
    _RG_INFO = (bool(version), version or "ripgrep 探测失败")
    return _RG_INFO


class GlobArgs(pydantic.BaseModel):
    pattern: str = pydantic.Field(description="glob 模式，如 src/**/*.py 或 *.md")
    path: str | None = pydantic.Field(default=None, description="搜索根目录（默认工作目录）")


def _resolve_root(ctx: ToolContext, args: dict) -> Path:
    """解析搜索根目录：相对路径拼 working_dir，默认工作目录。"""
    root = Path(args["path"]) if args.get("path") else ctx.working_dir
    if not root.is_absolute():
        root = ctx.working_dir / root
    return root


def _glob_walk(base: Path, parts: list[str], skip_dirs: set[str], out: list[Path]) -> None:
    """按段遍历 glob（pathlib.glob 同语义）：** 匹配零层或任意层目录，
    噪音目录在下降时剪枝——不再枚举 node_modules/.git 巨型树的每个条目。"""
    if not parts:
        out.append(base)
        return
    seg, rest = parts[0], parts[1:]
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return
    if seg == "**":
        # '**' 匹配零层目录：base 直接按其余段求值；每层下降剪除噪音目录
        # （'**' 留在段首递归，展开任意深度）。终段 '**' 经 rest=[] 产出
        # base 及其全部后代目录（pathlib 实测口径，目录本体不含普通文件）
        _glob_walk(base, rest, skip_dirs, out)
        for entry in entries:
            if entry.name in skip_dirs or not entry.is_dir():
                continue
            _glob_walk(entry, parts, skip_dirs, out)
        return
    for entry in entries:
        if entry.name in skip_dirs or not fnmatch.fnmatch(entry.name, seg):
            continue
        if rest:
            if entry.is_dir():
                _glob_walk(entry, rest, skip_dirs, out)
        else:
            out.append(entry)


def _glob_pruned(root: Path, pattern: str, skip_dirs: set[str]) -> list[Path]:
    """glob 全量匹配（噪音目录剪枝）：语义与 root.glob(pattern) 一致，
    巨型噪音目录不再被完整走完。"""
    # 空/点段剔除（'./src/*.py'、'src/' 等写法与 pathlib 归一化同口径）；
    # 剔除后为空说明模式不可用（pathlib 对 '' 报 ValueError，'.' 不可用）
    parts = [p for p in pattern.split("/") if p and p != "."]
    if not parts:
        raise ValueError(f"不可用的 glob 模式: {pattern!r}")
    out: list[Path] = []
    _glob_walk(root, parts, skip_dirs, out)
    return out


async def _run_glob(args: dict, ctx: ToolContext) -> str:
    root = _resolve_root(ctx, args)
    pattern = args["pattern"]
    working_dir = ctx.working_dir
    skip_dirs = _effective_skip_dirs(ctx)

    def _glob_sync() -> tuple[list[str], bool]:
        """返回 (匹配列表, 是否确有超限)。多读一条区分「恰好满额」与「真截断」：
        旧实现用 len >= 上限判定，恰好命中 200 条时误报「已截断」。

        遍历走 _glob_pruned：噪音目录在下降时剪枝——旧实现
        sorted(root.glob(pattern)) 全量物化后再过滤，node_modules/.git
        巨型树仍被完整走完并排序。剪枝后匹配集与旧实现一致（pathlib
        同语义 + 同一 skip 过滤），排序口径不变。
        """
        matches: list[str] = []
        truncated = False
        for path in sorted(_glob_pruned(root, pattern, skip_dirs)):
            # 剪枝已保证噪音目录不出现，此处保留同口径过滤作兜底
            rel_parts = path.relative_to(root).parts if path != root else ()
            if any(part in skip_dirs for part in rel_parts):
                continue
            if len(matches) >= GLOB_MAX_RESULTS:
                truncated = True  # 第 上限+1 个真实命中：确有超限
                break
            rel = path.relative_to(working_dir) if path.is_relative_to(working_dir) else path
            matches.append(f"{rel}/" if path.is_dir() else str(rel))
        return matches, truncated

    # 目录遍历是同步阻塞 I/O：放线程池执行，避免大目录树卡住事件循环
    matches, truncated = await asyncio.to_thread(_glob_sync)
    if not matches:
        return f"无匹配: {pattern}（根目录 {root}）"
    out = "\n".join(matches)
    if truncated:
        out += f"\n…[匹配已达 {GLOB_MAX_RESULTS} 条上限，已截断；请缩小 pattern 或指定更深的 path]"
    return out


class GrepArgs(pydantic.BaseModel):
    pattern: str = pydantic.Field(description="正则表达式（Python 语法）")
    path: str | None = pydantic.Field(default=None, description="搜索根目录或单文件（默认工作目录）")
    glob: str | None = pydantic.Field(default=None, description="文件名过滤，如 *.py")
    case_insensitive: bool = pydantic.Field(default=False, description="忽略大小写")
    max_results: int = pydantic.Field(default=100, ge=1, le=500, description="最多返回条数")


def _iter_files(root: Path, glob_filter: str | None, skip_dirs: set[str] | None = None):
    """递归产出待搜索文件（跳过常见噪音目录）。"""
    skip = skip_dirs if skip_dirs is not None else SKIP_DIRS
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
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
    skip_dirs: set[str] | None = None,
) -> str:
    """rg 快路径：多线程、大仓库快一个数量级；输出与纯 Python 版相同的 文件:行号: 内容格式。"""
    skip = skip_dirs if skip_dirs is not None else SKIP_DIRS
    cmd: list[str] = [
        "rg", "--line-number", "--with-filename", "--no-ignore", "--hidden",
        "--max-count", str(max_results), "-e", pattern, str(root),
    ]
    if case_insensitive:
        cmd.append("-i")
    if glob_filter:
        cmd += ["--glob", glob_filter]
    for skip_dir in skip:
        cmd += ["--glob", f"!{skip_dir}"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # 输出流单行上限调大（默认 64KiB）：rg 命中超长单行时 readline
            # 抛 ValueError 且 CPython 超限路径丢缓冲——常规超长行在此直接
            # 可读；病态行走 _run_grep 的 ValueError 回退纯 Python
            limit=STREAM_LINE_LIMIT,
        )
    except OSError as exc:
        raise RuntimeError(f"ripgrep 启动失败: {exc}") from exc

    # 流式读行：读满 max_results+1 才停（多读一条区分「恰好满额」与「真截断」，
    # 与 glob 同口径——旧实现读满 max_results 即停并附加截断说明，恰好满额
    # 误报「已达上限」）；整个读循环受 RG_TIMEOUT_S 约束——
    # rg 卡死（NFS/巨型仓库等）时杀掉进程并回退纯 Python，而不是无限等待
    lines: list[str] = []

    async def _read_lines() -> None:
        while len(lines) < max_results + 1:
            line = await proc.stdout.readline()
            if not line:
                break
            lines.append(line.decode(errors="replace").strip()[:_LINE_CLIP])

    try:
        await asyncio.wait_for(_read_lines(), timeout=RG_TIMEOUT_S)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"ripgrep 超时（>{RG_TIMEOUT_S}s）") from None
    except BaseException:
        # 读取路径取消/异常也回收进程，不留孤儿 rg
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        raise
    if proc.returncode is None:
        proc.kill()  # 已取够结果，剩余输出直接丢弃
    await proc.wait()
    if proc.returncode == 2:
        # rg 对非法正则等错误返回 2：回退纯 Python 走统一错误通道
        raise RuntimeError("ripgrep 解析失败")
    truncated = len(lines) > max_results
    if truncated:
        lines = lines[:max_results]
    if not lines:
        return f"无匹配: {pattern}"
    if truncated:
        lines.append("…[结果已达上限，请缩小搜索范围]")
    return "\n".join(lines)


def _grep_python_sync(args: dict, root: Path, ctx: ToolContext) -> str:
    """纯 Python 回退（同步实现）：无 ripgrep 依赖，整文件读入、单文件 2MB 上限。

    由调用方放线程池执行——os.walk + 逐文件读入是阻塞 I/O，直接跑在事件
    循环里会让整个 REPL 卡住。
    """
    flags = re.IGNORECASE if args["case_insensitive"] else 0
    regex = re.compile(args["pattern"], flags)
    lines_out: list[str] = []
    for file in _iter_files(root, args.get("glob"), _effective_skip_dirs(ctx)):
        try:
            if file.stat().st_size > 2 * 1024 * 1024:
                continue
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = file.relative_to(ctx.working_dir) if file.is_relative_to(ctx.working_dir) else file
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                lines_out.append(f"{rel}:{lineno}: {line.strip()[:_LINE_CLIP]}")
                if len(lines_out) > args["max_results"]:
                    # 多读一条区分「恰好满额」与「真截断」（glob 同口径）——
                    # 旧实现 len >= max 即附加截断说明，恰好满额误报
                    lines_out.pop()
                    lines_out.append("…[结果已达上限，请缩小搜索范围]")
                    return "\n".join(lines_out)
    return "\n".join(lines_out) if lines_out else f"无匹配: {args['pattern']}"


async def _grep_python(args: dict, root: Path, ctx: ToolContext) -> str:
    try:
        return await asyncio.to_thread(_grep_python_sync, args, root, ctx)
    except re.error as exc:
        # 抛出走 run_tool 统一错误通道（ok=False），模型可据此自纠错
        raise ValueError(f"非法正则: {exc}") from exc


async def _run_grep(args: dict, ctx: ToolContext) -> str:
    root = _resolve_root(ctx, args)
    skip_dirs = _effective_skip_dirs(ctx)
    rg_ok, _reason = await _rg_available()
    if rg_ok:
        try:
            return await _grep_with_ripgrep(
                root,
                args["pattern"],
                args.get("glob"),
                args["case_insensitive"],
                args["max_results"],
                skip_dirs,
            )
        except (RuntimeError, OSError, ValueError):
            # rg 失败（非法正则/执行错误/超时/输出超长行超流上限）回退纯 Python，
            # 错误走统一通道。ValueError：asyncio StreamReader limit=64KiB，
            # rg 命中超长单行时 readline 抛出——旧实现不在捕获表内，
            # 纯 Python 本可处理的文件整次失败
            pass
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
