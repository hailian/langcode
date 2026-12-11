"""配置系统测试。"""

import json

import pytest

from langcode.config.loader import load_config, resolve_api_key
from langcode.config.models import langcodeConfig


def test_defaults():
    config = load_config(env={})
    assert config.provider.base_url == "https://open.bigmodel.cn/api/paas/v4/"
    assert config.provider.model == "glm-4.7"
    assert config.permission.mode == "build"
    assert config.compaction.context_window_tokens == 131072


def test_layering_project_overrides_user(tmp_path):
    home_config = tmp_path / "home.json"
    home_config.write_text(
        json.dumps({"provider": {"model": "glm-4.6", "temperature": 0.1}}), encoding="utf-8"
    )
    project_dir = tmp_path / "proj"
    (project_dir / ".langcode").mkdir(parents=True)
    (project_dir / ".langcode" / "config.json").write_text(
        json.dumps({"provider": {"model": "deepseek-chat"}}), encoding="utf-8"
    )
    config = load_config(cwd=project_dir, home_config=home_config, env={})
    # 项目配置覆盖用户配置的 model，但保留用户配置里的 temperature
    assert config.provider.model == "deepseek-chat"
    assert config.provider.temperature == 0.1


def test_env_overrides_all_layers(tmp_path):
    project_dir = tmp_path / "proj"
    (project_dir / ".langcode").mkdir(parents=True)
    (project_dir / ".langcode" / "config.json").write_text(
        json.dumps({"provider": {"model": "glm-4.7"}, "permission": {"mode": "yolo"}}),
        encoding="utf-8",
    )
    config = load_config(
        cwd=project_dir,
        env={"langcode_MODEL": "deepseek-r1", "langcode_PERMISSION_MODE": "plan", "langcode_MOCK": "1"},
    )
    assert config.provider.model == "deepseek-r1"
    assert config.permission.mode == "plan"
    assert config.provider.mock is True


def test_invalid_mode_raises_with_context(tmp_path):
    project_dir = tmp_path / "proj"
    (project_dir / ".langcode").mkdir(parents=True)
    (project_dir / ".langcode" / "config.json").write_text(
        json.dumps({"permission": {"mode": "sudo"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="配置校验失败"):
        load_config(cwd=project_dir, env={})


def test_corrupt_json_raises(tmp_path):
    project_dir = tmp_path / "proj"
    (project_dir / ".langcode").mkdir(parents=True)
    (project_dir / ".langcode" / "config.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON 解析失败"):
        load_config(cwd=project_dir, env={})


def test_resolve_api_key_prefers_explicit_then_env(tmp_path):
    config = langcodeConfig(provider={"api_key": "explicit", "api_key_env": "MY_KEY"})
    assert resolve_api_key(config, env={"MY_KEY": "from-env"}) == "explicit"
    config = langcodeConfig(provider={"api_key_env": "MY_KEY"})
    assert resolve_api_key(config, env={"MY_KEY": "from-env"}) == "from-env"
    assert resolve_api_key(config, env={}) is None


def test_real_os_env_is_not_used_in_tests(monkeypatch):
    """load_config 不传 env 时读真实环境变量；测试中显式传空 dict 隔离。"""
    monkeypatch.setenv("langcode_MODEL", "should-not-leak")
    config = load_config(env={})
    assert config.provider.model == "glm-4.7"
