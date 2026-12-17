"""配置系统测试。"""

import json

import pytest

import langcode.config.loader as loader
from langcode.config.loader import load_config, resolve_api_key
from langcode.config.models import langcodeConfig


def test_defaults():
    config = load_config(env={})
    assert config.provider.base_url == "https://open.bigmodel.cn/api/paas/v4/"
    assert config.provider.model == "glm-4.7"
    assert config.permission.mode == "build"
    assert config.compaction.context_window_tokens == 1_000_000


def test_compaction_env_overrides():
    """compaction 阈值支持 langcode_COMPACTION_* 环境变量覆盖。"""
    config = load_config(
        env={
            "langcode_COMPACTION_CONTEXT_WINDOW_TOKENS": "32000",
            "langcode_COMPACTION_BUFFER_TOKENS": "2000",
            "langcode_COMPACTION_RESERVE_OUTPUT_TOKENS": "1024",
            "langcode_COMPACTION_KEEP_RECENT_MESSAGES": "3",
            "langcode_COMPACTION_ESTIMATE_SCALE": "1.2",
        }
    )
    assert config.compaction.context_window_tokens == 32000
    assert config.compaction.buffer_tokens == 2000
    assert config.compaction.reserve_output_tokens == 1024
    assert config.compaction.keep_recent_messages == 3
    assert config.compaction.estimate_scale == 1.2


def test_compaction_project_config_overrides_default(tmp_path):
    """配置文件 .langcode/config.json 可覆盖 compaction 默认值。"""
    project_dir = tmp_path / "proj"
    (project_dir / ".langcode").mkdir(parents=True)
    (project_dir / ".langcode" / "config.json").write_text(
        json.dumps({"compaction": {"context_window_tokens": 64000}}), encoding="utf-8"
    )
    config = load_config(cwd=project_dir, env={})
    assert config.compaction.context_window_tokens == 64000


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
    """load_config 不传 env 时读 .env 与真实环境变量；测试中显式传空 dict 隔离。"""
    monkeypatch.setenv("langcode_MODEL", "should-not-leak")
    config = load_config(env={})
    assert config.provider.model == "glm-4.7"


def test_dotenv_loaded_and_real_env_wins(tmp_path, monkeypatch):
    """.venv 同级 .env 自动加载，真实环境变量优先覆盖同名项。"""
    project_dir = tmp_path / "proj"
    (project_dir / ".langcode").mkdir(parents=True)
    (project_dir / ".env").write_text(
        "# 这是注释\nlangcode_MODEL=glm-from-dotenv\nlangcode_PERMISSION_MODE=plan\n"
        'langcode_BASE_URL="https://example.com/v1"\n\nlangcode_MOCK=1\n',
        encoding="utf-8",
    )
    env_keys = (
        "langcode_BASE_URL",
        "langcode_MODEL",
        "langcode_API_KEY",
        "langcode_PERMISSION_MODE",
        "langcode_MOCK",
    )
    for key in env_keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("langcode_MODEL", "glm-from-real-env")
    monkeypatch.setattr(loader, "_venv_project_root", lambda: project_dir)
    config = load_config(cwd=project_dir)
    assert config.provider.model == "glm-from-real-env"
    assert config.provider.base_url == "https://example.com/v1"
    assert config.permission.mode == "plan"
    assert config.provider.mock is True


def test_resolve_api_key_reads_dotenv(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "_venv_project_root", lambda: tmp_path)
    monkeypatch.delenv("MY_DOTENV_KEY", raising=False)
    (tmp_path / ".env").write_text("MY_KEY=ignored\nMY_DOTENV_KEY=from-dotenv\n", encoding="utf-8")
    config = langcodeConfig(provider={"api_key_env": "MY_DOTENV_KEY"})
    assert resolve_api_key(config) == "from-dotenv"


def test_resolve_api_key_uses_cwd(tmp_path, monkeypatch):
    """resolve_api_key 的 cwd 决定 .env 来源，与 load_config 的 cwd 语义一致。"""
    monkeypatch.setattr(loader, "_venv_project_root", lambda: None)
    monkeypatch.delenv("MY_CWD_KEY", raising=False)
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / ".env").write_text("MY_CWD_KEY=from-a\n", encoding="utf-8")
    (b / ".env").write_text("MY_CWD_KEY=from-b\n", encoding="utf-8")
    config = langcodeConfig(provider={"api_key_env": "MY_CWD_KEY"})
    assert resolve_api_key(config, cwd=a) == "from-a"
    assert resolve_api_key(config, cwd=b) == "from-b"


def test_venv_project_root(tmp_path, monkeypatch):
    """有 pyvenv.cfg 时定位到 .venv 同级目录，否则返回 None。"""
    fake_venv = tmp_path / ".venv"
    fake_venv.mkdir()
    (fake_venv / "pyvenv.cfg").write_text("", encoding="utf-8")
    monkeypatch.setattr(loader.sys, "prefix", str(fake_venv))
    assert loader._venv_project_root() == tmp_path
    (fake_venv / "pyvenv.cfg").unlink()
    assert loader._venv_project_root() is None


def test_dotenv_uses_venv_root_not_cwd(tmp_path, monkeypatch):
    """.env 取 .venv 同级目录，忽略 cwd 下的 .env。"""
    venv_root = tmp_path / "project"
    venv_root.mkdir()
    (venv_root / ".env").write_text("langcode_MODEL=from-venv-root\n", encoding="utf-8")
    cwd_dir = tmp_path / "other"
    cwd_dir.mkdir()
    (cwd_dir / ".env").write_text("langcode_MODEL=from-cwd\n", encoding="utf-8")
    monkeypatch.setattr(loader, "_venv_project_root", lambda: venv_root)
    monkeypatch.delenv("langcode_MODEL", raising=False)
    config = load_config(cwd=cwd_dir)
    assert config.provider.model == "from-venv-root"


def test_dotenv_falls_back_to_cwd_when_venv_root_empty(tmp_path, monkeypatch):
    """venv 根被检测到但其下无 .env 时回退 cwd（此前直接返回空，配置静默丢失）。"""
    venv_root = tmp_path / "project"
    venv_root.mkdir()  # venv 根存在但无 .env
    cwd_dir = tmp_path / "other"
    cwd_dir.mkdir()
    (cwd_dir / ".env").write_text("langcode_MODEL=from-cwd\n", encoding="utf-8")
    monkeypatch.setattr(loader, "_venv_project_root", lambda: venv_root)
    monkeypatch.delenv("langcode_MODEL", raising=False)
    config = load_config(cwd=cwd_dir)
    assert config.provider.model == "from-cwd"


def test_hooks_config_rejects_unknown_event_names():
    """hooks.events 事件名拼错在加载期报错，而非静默不执行。"""
    import pytest

    from langcode.config.models import HooksConfig

    with pytest.raises(ValueError, match="未知事件名.*sessionstart"):
        HooksConfig(events={"sessionstart": []})
    # 大小写敏感的合法事件名不报错
    HooksConfig(events={"SessionStart": []})


def test_dotenv_parser_export_prefix_and_inline_comment():
    """export 前缀剥除；未加引号的值允许行内注释（空格 + #）。"""
    from langcode.config.loader import _parse_dotenv

    content = (
        "# 头部注释\n"
        "export langcode_MODEL=deepseek-chat   # 行内注释被剥掉\n"
        "PLAIN=keep me as is\n"
        "# URL 值中的 # 不应误伤（需空格+#才算注释）\n"
        "URL=https://x.com/a#frag\n"
    )
    values = _parse_dotenv(content)
    assert values["langcode_MODEL"] == "deepseek-chat"
    assert values["PLAIN"] == "keep me as is"
    assert values["URL"] == "https://x.com/a#frag"


def test_dotenv_parser_multiline_quoted_values():
    """单/双引号包裹的值可含真实换行；引号内的 # 不视为注释。"""
    from langcode.config.loader import _parse_dotenv

    content = 'MSG="第一行\n第二行 # 不是注释"\nSINGLE=\'多行单引号\n第二行\'\n'
    values = _parse_dotenv(content)
    assert values["MSG"] == "第一行\n第二行 # 不是注释"
    assert values["SINGLE"] == "多行单引号\n第二行"


def test_dotenv_parser_quoted_value_with_trailing_comment():
    """闭引号后跟行内注释（python-dotenv 风格）：此前被误判为未闭合引号、
    吞掉后续所有行（实测 A、B 全丢）。"""
    from langcode.config.loader import _parse_dotenv

    values = _parse_dotenv('A="hello" # trailing comment\nB=world\n')
    assert values == {"A": "hello", "B": "world"}
    # 多行值闭合行带注释
    values2 = _parse_dotenv('MSG="第一行\n第二行" # note\nC=3\n')
    assert values2 == {"MSG": "第一行\n第二行", "C": "3"}
    # 闭引号后跟非注释内容：非法行整行忽略，不影响后续
    values3 = _parse_dotenv('KEY="a" junk\nD=4\n')
    assert values3 == {"D": "4"}


def test_dotenv_parser_empty_and_malformed_lines():
    """KEY= 空值保留；无 = 的行忽略；KEY（只有键）不崩。"""
    from langcode.config.loader import _parse_dotenv

    values = _parse_dotenv("EMPTY=\njust_a_key\n#comment\n")
    assert values == {"EMPTY": ""}
    assert "just_a_key" not in values


def test_unknown_key_rejected_with_source(tmp_path, monkeypatch):
    """配置未知键加载期报错（带来源路径），不再静默忽略。

    pydantic 默认忽略未知键：顶层拼错（persmission）或块内写错字段名
    都无声失效——与 hooks 事件名拼错加载期报错的标准不一致。
    """
    import pytest as _pytest

    from langcode.config.loader import load_config

    cfg_dir = tmp_path / ".langcode"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.json"

    # 顶层键拼错
    cfg_path.write_text('{"persmission": {"mode": "yolo"}}', encoding="utf-8")
    with _pytest.raises(ValueError, match="persmission"):
        load_config(cwd=tmp_path, home_config=tmp_path / "none.json", env={})

    # 块内字段拼错
    cfg_path.write_text('{"provider": {"modle": "glm-4.7"}}', encoding="utf-8")
    with _pytest.raises(ValueError, match="modle"):
        load_config(cwd=tmp_path, home_config=tmp_path / "none.json", env={})

    # 合法配置不受影响
    cfg_path.write_text('{"provider": {"model": "glm-4.7"}}', encoding="utf-8")
    config = load_config(cwd=tmp_path, home_config=tmp_path / "none.json", env={})
    assert config.provider.model == "glm-4.7"


# ---- 缺点 30：.env 未闭合引号显式报错（不再静默丢弃该键）----

def test_dotenv_unclosed_quote_raises_not_silently_dropped(tmp_path, monkeypatch):
    """引号未闭合到文件结束：显式报错并带键名与文件路径（旧代码静默丢弃）。

    漏配的键（API key/模型名）让用户以为配置已生效，排查无迹可循——
    违反项目「不静默吞」标准。
    """
    from langcode.config.loader import _parse_dotenv, load_config

    with pytest.raises(ValueError, match="KEY_A"):
        _parse_dotenv('KEY_A="未闭合的值\nNEXT=1\n')
    # 文件级：报错带路径（env=None 走 .env 加载路径；屏蔽 venv 根优先级，
    # 测试进程的 .venv 同级可能存在真实 .env 抢先命中）
    import langcode.config.loader as loader_mod

    monkeypatch.setattr(loader_mod, "_venv_project_root", lambda: None)
    (tmp_path / ".env").write_text('langcode_MODEL="glm\n', encoding="utf-8")
    monkeypatch.delenv("langcode_MODEL", raising=False)
    with pytest.raises(ValueError, match=r"\.env.*langcode_MODEL"):
        load_config(cwd=tmp_path)


def test_dotenv_closed_multiline_still_works():
    """正常多行引号值不受影响（闭合在后续行）。"""
    from langcode.config.loader import _parse_dotenv

    values = _parse_dotenv('MSG="第一行\n第二行"\nNEXT=1\n')
    assert values["MSG"] == "第一行\n第二行"
    assert values["NEXT"] == "1"
