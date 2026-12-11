"""模型工厂测试（全部离线）。"""

import pytest
from langchain_core.messages import AIMessage

from langcode.config.models import langcodeConfig
from langcode.llm.factory import build_model
from langcode.llm.mock import MockModel


def test_mock_flag_builds_mock_model():
    config = langcodeConfig(provider={"mock": True})
    assert isinstance(build_model(config), MockModel)


def test_missing_api_key_raises_with_hint():
    config = langcodeConfig(provider={"api_key_env": "NO_SUCH_KEY"})
    with pytest.raises(RuntimeError, match="缺少 API key"):
        build_model(config)


def test_mock_model_steps_and_exhaustion():
    model = MockModel.from_steps(
        [AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": "ls"}, "id": "c1"}]),
         AIMessage(content="done")]
    )
    first = model.invoke([])
    assert first.tool_calls[0]["name"] == "bash"
    second = model.invoke([])
    assert second.content == "done"
    third = model.invoke([])
    assert "脚本已耗尽" in third.content


def test_mock_model_stream_emits_chunks_and_tool_calls_at_tail():
    """按消费方真实方式聚合分片：文本拼接 + tool_calls 聚合。"""
    model = MockModel.from_steps([AIMessage(content="hello", tool_calls=[
        {"name": "bash", "args": {"command": "pwd"}, "id": "c1"}])])
    merged = None
    for chunk in model.stream([]):
        merged = chunk if merged is None else merged + chunk
    assert merged is not None
    assert isinstance(merged.content, str) and merged.content == "hello"
    assert merged.tool_calls and merged.tool_calls[0]["name"] == "bash"
    assert merged.tool_calls[0]["args"] == {"command": "pwd"}


def test_mock_model_supports_bind_tools():
    model = MockModel.reply("ok")
    bound = model.bind_tools([{"type": "function", "function": {"name": "noop"}}])
    result = bound.invoke([])
    assert result.content == "ok"
