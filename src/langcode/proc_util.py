"""子进程公共工具：输出流上限与进程组回收（bash / rg / hooks 同口径）。"""

from __future__ import annotations

import asyncio
import os
import signal
import sys

# 子进程输出流的单行上限：asyncio 默认 64KiB，超长单行（minified bundle、
# 生成代码、yes 刷屏）会使 readline 抛 ValueError，且 CPython 在超限路径
# clear 缓冲——已缓冲部分不可恢复。调大上限覆盖常规超长行；病态行（超过
# 此上限）由读取端的 ValueError 分块降级兜底（保进程回收，丢超限行前段）。
STREAM_LINE_LIMIT = 8 * 1024 * 1024


def kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """按进程组整体 SIGKILL；非 POSIX 平台退化为直接 kill。"""
    if sys.platform == "win32" or not hasattr(os, "killpg"):
        proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # start_new_session 下 pgid == pid
    except (ProcessLookupError, PermissionError):
        proc.kill()
