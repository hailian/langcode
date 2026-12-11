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


def _load_dotenv(cwd: Path | None) -> dict[str, str]:
    """从 .venv 同级目录读取 .env，非 venv 回退到 cwd；忽略空行与 # 注释，去掉成对引号。"""
    path = (_venv_project_root() or (cwd or Path.cwd())) / ".env"
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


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
