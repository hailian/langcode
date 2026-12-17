"""CLI 与 REPLApp 日志/错误信息通道测试。"""

from __future__ import annotations

import logging

from langcode.agent.runner import AgentRunner
from langcode.config.models import langcodeConfig
from langcode.llm.mock import MockModel
from langcode.repl.app import REPLApp
from langcode.tools.base import ToolContext
from langcode.tools.registry import create_default_registry


def _app(tmp_path):
    return REPLApp(
        langcodeConfig(provider={"mock": True}),
        working_dir=tmp_path,
        headless=True,
    )


def test_setup_logging_reads_env(monkeypatch, tmp_path):
    """setup_logging：环境变量控制级别/格式/文件，幂等不重复加 handler。"""
    from langcode.logging import setup_logging

    monkeypatch.setenv("langcode_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("langcode_LOG_FORMAT", "json")
    log_file = tmp_path / "lc.log"
    monkeypatch.setenv("langcode_LOG_FILE", str(log_file))

    setup_logging()
    root = logging.getLogger("langcode")
    assert root.level == logging.DEBUG
    assert len(root.handlers) == 1
    # JSON 格式行可被 json.loads 解析
    from langcode.logging import get_logger

    get_logger("test").warning("hello")
    for handler in root.handlers:
        handler.flush()
    import json

    line = log_file.read_text(encoding="utf-8").strip().splitlines()[-1]
    entry = json.loads(line)
    assert entry["level"] == "WARNING"
    assert entry["message"] == "hello"

    # 幂等：第二次调用不重复添加 handler
    setup_logging()
    assert len(root.handlers) == 1


async def test_run_once_returns_error_on_exception(tmp_path):
    """run_once 异常路径：返回 (None, 错误信息) 而非裸抛，调用方可区分失败原因。"""
    app = _app(tmp_path)

    class BoomModel(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            raise ConnectionError("LLM 端点不可达")
            yield  # pragma: no cover —— 生成器函数签名

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            # 新版 langchain 的 ainvoke 可能走 _generate（非流式）路径——
            # 两条路径都要炸，否则占位回复漏出（CI 实测漏出过）
            raise ConnectionError("LLM 端点不可达")

    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
    app._runner = AgentRunner(BoomModel.from_steps([]), create_default_registry(), ctx)
    text, error = await app.run_once("触发网络错误")
    assert text is None
    assert "ConnectionError" in error
    assert "LLM 端点不可达" in error


async def test_run_once_returns_error_when_no_final(tmp_path, monkeypatch):
    """run_once 模型运行异常被 process_input 捕获后：错误信息透传真实异常而非通用文案。"""
    app = _app(tmp_path)
    # 先惰性构建 runner（真实模型），再替换 run 为抛异常的桩
    _ = app.runner

    async def _boom(*args, **kwargs):
        raise RuntimeError("模型调用失败")

    monkeypatch.setattr(app._runner, "run", _boom)
    text, error = await app.run_once("触发 run 异常")
    assert text is None
    assert "RuntimeError" in error
    assert "模型调用失败" in error


def test_cli_run_once_error_printed_to_stderr(monkeypatch, capsys):
    """-p 模式失败时：错误信息输出到 stderr，退出码 1（不再静默返回 None）。"""
    from langcode import cli
    from langcode.config.models import langcodeConfig

    config = langcodeConfig(provider={"mock": True})
    monkeypatch.setattr("langcode.config.loader.load_config", lambda **kwargs: config)

    class FakeApp:
        def __init__(self, config, working_dir, verbose, headless):
            pass

        async def resume_session(self, sid):
            return True

        async def run_once(self, prompt):
            return None, "ConnectionError: LLM 端点不可达"

    monkeypatch.setattr("langcode.repl.app.REPLApp", FakeApp)
    args = cli.build_parser().parse_args(["-p", "你好"])
    code = cli._run(args)
    assert code == 1
    assert "ConnectionError" in capsys.readouterr().err


# ---- 缺点 30：非法 LOG_LEVEL/FORMAT 显式提示、日志文件轮转 ----

def test_setup_logging_invalid_level_warns_not_silent(monkeypatch, capsys):
    """非法 langcode_LOG_LEVEL 显式告警后回落 WARNING（旧代码静默回落——
    用户以为开了 DEBUG 实际没有，排查被误导）；非法 FORMAT 同口径。"""
    import logging as _logging

    from langcode.logging import setup_logging

    root = _logging.getLogger("langcode")
    saved = root.handlers[:]
    try:
        root.handlers.clear()
        monkeypatch.setenv("langcode_LOG_LEVEL", "SUPERDEBUG")
        monkeypatch.setenv("langcode_LOG_FORMAT", "xml")
        monkeypatch.delenv("langcode_LOG_FILE", raising=False)
        setup_logging()
        assert root.level == _logging.WARNING  # 回落值
        err = capsys.readouterr().err
        assert "langcode_LOG_LEVEL" in err and "非法" in err
        assert "langcode_LOG_FORMAT" in err and "非法" in err
    finally:
        for h in root.handlers[:]:
            root.removeHandler(h)
        root.handlers.extend(saved)


def test_setup_logging_file_handler_rotates(monkeypatch, tmp_path):
    """日志文件用 RotatingFileHandler：常驻会话 DEBUG 日志不再无限增长写满磁盘。"""
    import logging as _logging
    from logging.handlers import RotatingFileHandler

    from langcode.logging import setup_logging

    root = _logging.getLogger("langcode")
    saved = root.handlers[:]
    try:
        root.handlers.clear()
        monkeypatch.setenv("langcode_LOG_LEVEL", "INFO")
        monkeypatch.setenv("langcode_LOG_FILE", str(tmp_path / "r.log"))
        setup_logging()
        handler = root.handlers[0]
        assert isinstance(handler, RotatingFileHandler)
        assert handler.maxBytes == 10 * 1024 * 1024
        assert handler.backupCount == 3
    finally:
        for h in root.handlers[:]:
            root.removeHandler(h)
        root.handlers.extend(saved)
