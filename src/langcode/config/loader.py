"""配置加载器：内置默认 < 用户配置 < 项目配置 < 环境变量，逐层深合并后统一校验。"""

from __future__ import annotations

import json
import os
import os.path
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


def load_config(
    cwd: Path | None = None,
    home_config: Path | None = None,
    env: dict[str, str] | None = None,
) -> langcodeConfig:
    """按层级加载并校验配置。

    Args:
        cwd: 项目目录（默认当前目录），读取其 .langcode/config.json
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
    _apply_env_overrides(merged, env)

    try:
        return langcodeConfig.model_validate(merged)
    except ValidationError as exc:
        sources = "、".join(str(p) for _, p in layers[1:] if p)
        raise ValueError(f"配置校验失败（来源: {sources or '默认值'}）:\n{exc}") from exc


def resolve_api_key(config: langcodeConfig, env: dict[str, str] | None = None) -> str | None:
    """解析 API key：显式配置优先，其次读取 api_key_env 指定的环境变量。"""
    env = dict(os.environ) if env is None else env
    if config.provider.api_key:
        return config.provider.api_key
    return env.get(config.provider.api_key_env) or None
