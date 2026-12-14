"""结构化日志：统一日志入口，支持 per-session 日志文件与工具调用审计。

设计原则：
- 零依赖（标准库 logging 即可），不引入 structlog 等重框架
- 默认 WARNING 级别（REPL 终端不刷屏），设置 `langcode_LOG_LEVEL=INFO` 开启
  工具调用/权限判定等调试日志；`langcode_LOG_FILE=/path/to.log` 落盘
- 日志格式 `时间 级别 模块 消息`，JSON 格式可选（`langcode_LOG_FORMAT=json`）
- REPL/CLI 初始化时调用 `setup_logging()` 一次；嵌入方可在创建 REPLApp
  前自行配置 logging（本模块不覆盖已有 handler）
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

# 模块级 logger 名称前缀，便于过滤 langcode 的日志
LOG_PREFIX = "langcode"

# 默认日志级别：WARNING（终端不刷屏）——INFO/DEBUG 走环境变量开启
_DEFAULT_LEVEL = logging.WARNING


class _JsonFormatter(logging.Formatter):
    """JSON 格式日志行：`{"time": ..., "level": ..., "module": ..., "message": ...}`。"""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


class _TextFormatter(logging.Formatter):
    """文本格式日志行：`2024-01-01T12:00:00 WARNING langcode.permission 消息`。"""

    def format(self, record: logging.LogRecord) -> str:
        return f"{self.formatTime(record, '%Y-%m-%dT%H:%M:%S')} {record.levelname:<8} {record.name} {record.getMessage()}"


def setup_logging(session_id: str | None = None) -> None:
    """初始化 langcode 日志：读取环境变量配置级别/格式/文件。

    幂等：已配置 handler 时不重复添加。子 logger（langcode.permission 等）
    通过 `getLogger("langcode.xxx")` 自动继承 root handler。
    """
    root = logging.getLogger(LOG_PREFIX)
    if root.handlers:
        return  # 已初始化，不覆盖

    level_name = os.environ.get("langcode_LOG_LEVEL", "WARNING").upper()
    level = getattr(logging, level_name, _DEFAULT_LEVEL)
    root.setLevel(level)

    log_file = os.environ.get("langcode_LOG_FILE")
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(str(path), encoding="utf-8")
    else:
        handler = logging.StreamHandler()

    fmt_name = os.environ.get("langcode_LOG_FORMAT", "text").lower()
    formatter: logging.Formatter = _JsonFormatter() if fmt_name == "json" else _TextFormatter()
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.propagate = False  # 不向 root logger 传播（避免重复输出）


def get_logger(name: str) -> logging.Logger:
    """获取 langcode 子 logger（自动加前缀）。

    调用方直接 logger.debug(...) 记录结构化事件（工具调用/权限判定等），
    审计日志推荐命名空间：tool.audit / permission.audit。
    """
    if not name.startswith(LOG_PREFIX):
        name = f"{LOG_PREFIX}.{name}"
    return logging.getLogger(name)
