"""子进程环境变量消毒：bash / MCP stdio / hooks 共用的纵深防御。

用户批准的 bash 命令、MCP server、hooks 脚本都能读进程环境——API key 等
凭据默认不传给子进程（只按变量名匹配：值过滤会误伤正常变量；密钥类用
具体名而非泛化 "_KEY"，后者误剥 GPG_KEY/KEYSTORE，宁漏勿误伤）。
调用方显式提供的键（如 MCP server.env）最后合并、不剥离：用户在配置里
显式给出的值视为有意提供。
"""

from __future__ import annotations

import os

# 按名包含这些片段的环境变量不传给子进程
SENSITIVE_ENV_NAME_PATTERNS = (
    "API_KEY", "ACCESS_KEY", "SECRET_KEY", "PRIVATE_KEY", "MASTER_KEY", "SESSION_KEY",
    "API_TOKEN", "ACCESS_TOKEN", "REFRESH_TOKEN", "AUTH_TOKEN", "BEARER_TOKEN",
    "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD", "_CREDENTIAL", "_CREDENTIALS",
)


def sanitized_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """剥离凭据类环境变量后返回子进程环境；extra 为调用方显式配置（优先且不剥离）。"""
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(pat in key.upper() for pat in SENSITIVE_ENV_NAME_PATTERNS)
    }
    if extra:
        env.update(extra)
    return env
