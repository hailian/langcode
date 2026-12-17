"""配置加载器：内置默认 < 用户配置 < 项目配置 < .venv 同级 .env < 环境变量，逐层深合并后统一校验。"""

from __future__ import annotations

import json
import os
import os.path
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from langcode.config.models import langcodeConfig

ENV_OVERRIDES: dict[str, tuple[tuple[str, ...], Any]] = {
    # 环境变量 -> (配置路径, 解析函数)
    "langcode_BASE_URL": (("provider", "base_url"), str),
    "langcode_MODEL": (("provider", "model"), str),
    "langcode_API_KEY": (("provider", "api_key"), str),
    "langcode_PERMISSION_MODE": (("permission", "mode"), str),
    "langcode_MOCK": (("provider", "mock"), lambda v: v == "1" or v.lower() == "true"),
    "langcode_COMPACTION_CONTEXT_WINDOW_TOKENS": (("compaction", "context_window_tokens"), int),
    "langcode_COMPACTION_BUFFER_TOKENS": (("compaction", "buffer_tokens"), int),
    "langcode_COMPACTION_RESERVE_OUTPUT_TOKENS": (("compaction", "reserve_output_tokens"), int),
    "langcode_COMPACTION_KEEP_RECENT_MESSAGES": (("compaction", "keep_recent_messages"), int),
    "langcode_COMPACTION_MODEL_WINDOW_TOKENS": (("compaction", "model_window_tokens"), int),
    "langcode_COMPACTION_ESTIMATE_SCALE": (("compaction", "estimate_scale"), float),
}


def default_config_path() -> Path:
    """用户级配置文件：~/.langcode/config.json。"""
    return Path.home() / ".langcode" / "config.json"


def project_config_path(cwd: Path | None = None) -> Path:
    """项目级配置文件：.langcode/config.json。"""
    base = Path(cwd) if cwd else Path.cwd()
    return base / ".langcode" / "config.json"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并；override 中的 dict 覆盖同名 dict 的键，其他类型整体覆盖。"""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_json_layer(path: Path) -> dict[str, Any]:
    """读取一层 JSON 配置；文件不存在返回空。损坏或非法内容直接报错，不静默吞掉。"""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"配置文件 JSON 解析失败 {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是 JSON 对象: {path}")
    return data


def _apply_env_overrides(data: dict[str, Any], env: dict[str, str] | None) -> None:
    env = dict(os.environ) if env is None else env
    for var, (path, parse) in ENV_OVERRIDES.items():
        raw = env.get(var)
        if raw is None or raw == "":
            continue
        section = data
        for key in path[:-1]:
            section = section.setdefault(key, {})
        section[path[-1]] = parse(raw)


def _venv_project_root() -> Path | None:
    """当前虚拟环境所在的项目根（.venv 的同级目录）；非 venv 返回 None。"""
    prefix = Path(sys.prefix)
    return prefix.parent if (prefix / "pyvenv.cfg").is_file() else None


def _parse_dotenv(content: str) -> dict[str, str]:
    """解析 .env 内容：KEY=VALUE、export 前缀、行内注释、成对引号去除、引号内换行。

    兼容其他工具（python-dotenv 风格）的常见写法：
    - `export KEY=value` 前缀剥除
    - 未加引号的值允许行内注释（`KEY=value # 注释`）
    - 单/双引号包裹的值可含换行（多行）、引号内的 # 不视为注释；
      闭引号后允许空白/行内注释（`KEY="v" # 注释`，python-dotenv 兼容），
      闭引号后跟其他内容视为非法行忽略
    - `KEY=`（空值）保留为空串；`KEY`（无 =）忽略
    """
    values: dict[str, str] = {}
    pending_key: str | None = None  # 引号未闭合时跨行累积
    pending_value: list[str] = []
    quote_char = ""
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if pending_key is None:
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
                if "=" not in line:
                    continue
            key, _, value = line.partition("=")
            key = key.strip()
            if not key:
                continue
            value = value.strip()
            quote_char = value[0] if value[:1] in ("'", '"') else ""
            if quote_char:
                closing = value.find(quote_char, 1)
                if closing != -1:
                    # 同行闭合：闭引号之后只允许空白/行内注释（python-dotenv 风格
                    # `KEY="v" # 注释`）；出现其他内容视为非法行，整行忽略
                    tail = value[closing + 1 :].strip()
                    if tail and not tail.startswith("#"):
                        continue
                    values[key] = value[1:closing]
                    continue
                # 引号跨行未闭合
                pending_key, pending_value = key, [value[1:]]
            else:
                # 未加引号：允许行内注释（必须空格+# 开头，避免误伤 URL 值）
                cut = value.find(" #")
                if cut >= 0:
                    value = value[:cut].rstrip()
                values[key] = value
        else:
            # 累积引号多行值
            closing = raw_line.find(quote_char)
            if closing != -1:
                tail = raw_line[closing + 1 :].strip()
                if tail and not tail.startswith("#"):
                    pending_value.append(raw_line)  # 非法闭合行：保守继续累积
                else:
                    pending_value.append(raw_line[:closing])
                    values[pending_key] = "\n".join(pending_value)
                    pending_key, pending_value, quote_char = None, [], ""
            else:
                pending_value.append(raw_line)
    if pending_key is not None:
        # 文件结束引号仍未闭合：显式报错而非静默丢弃该键——漏配的键
        # （如 API key、模型名）让用户以为配置已生效，排查时无迹可循
        raise ValueError(
            f"键 {pending_key!r} 的值以 {quote_char} 开头，但到文件结束引号仍未闭合"
        )
    return values


def _load_dotenv(cwd: Path | None) -> dict[str, str]:
    """按优先级读取 .env：venv 同级目录优先，缺失时回退 cwd。

    此前是二选一（`venv_root or cwd`）：venv 根被检测到但其下没有 .env
    时直接返回空——即使 cwd 有 .env 也不加载，自定义 venv 路径场景
    （venv 不在项目同级）静默丢失配置。现在 venv 同级优先（README
    声明的语义），无 .env 时回退 cwd，两个候选都不存在才返回空。"""
    base = cwd or Path.cwd()
    venv_root = _venv_project_root()
    for path in ((venv_root / ".env") if venv_root else None, base / ".env"):
        if path is not None and path.is_file():
            try:
                return _parse_dotenv(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
    return {}


def _effective_env(env: dict[str, str] | None, cwd: Path | None) -> dict[str, str]:
    """显式 env 保持隔离；否则以 .env 为底，真实环境变量优先覆盖。"""
    if env is not None:
        return dict(env)
    merged = _load_dotenv(cwd)
    merged.update(os.environ)
    return merged


def load_config(
    cwd: Path | None = None,
    home_config: Path | None = None,
    env: dict[str, str] | None = None,
) -> langcodeConfig:
    """按层级加载并校验配置。

    Args:
        cwd: 项目目录（默认当前目录），读取其 .langcode/config.json 与 .env
        home_config: 覆盖用户级配置路径（测试用）
        env: 覆盖环境变量来源（测试用）
    Raises:
        ValueError: JSON 损坏或校验失败，信息中带来源文件路径。
    """
    layers: list[tuple[str, dict[str, Any]]] = [("默认", {})]
    user_path = home_config if home_config else default_config_path()
    layers.append((str(user_path), _load_json_layer(user_path)))
    project_path = project_config_path(cwd)
    layers.append((str(project_path), _load_json_layer(project_path)))

    merged: dict[str, Any] = {}
    for _, data in layers:
        merged = _deep_merge(merged, data)
    _apply_env_overrides(merged, _effective_env(env, cwd))

    try:
        return langcodeConfig.model_validate(merged)
    except ValidationError as exc:
        sources = "、".join(str(p) for _, p in layers[1:] if p)
        raise ValueError(f"配置校验失败（来源: {sources or '默认值'}）:\n{exc}") from exc


def resolve_api_key(
    config: langcodeConfig,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> str | None:
    """解析 API key：显式配置优先，其次从 .env / 环境变量读取 api_key_env 指定项。

    cwd 用于定位 .env，应与 load_config 的 cwd 一致；缺省回退当前目录。
    """
    if config.provider.api_key:
        return config.provider.api_key
    return _effective_env(env, cwd).get(config.provider.api_key_env) or None
