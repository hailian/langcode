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


def test_build_model_passes_cwd_to_key_resolution(monkeypatch, tmp_path):
    """build_model 把 cwd 透传给 resolve_api_key，避免两处 .env 定位不一致。"""
    import langcode.llm.factory as factory

    seen = {}

    def fake_resolve(config, env=None, cwd=None):
        seen["cwd"] = cwd
        return "k"

    monkeypatch.setattr(factory, "resolve_api_key", fake_resolve)
    monkeypatch.setattr(factory, "ChatOpenAI", lambda **kwargs: kwargs)
    config = langcodeConfig(provider={"api_key": None})
    factory.build_model(config, cwd=tmp_path)
    assert seen["cwd"] == tmp_path


def test_build_model_passes_max_retries(monkeypatch):
    """瞬时错误重试次数透传给 ChatOpenAI：流式长任务不被单次网络抖动击穿。"""
    import langcode.llm.factory as factory

    captured = {}

    def fake_chatopenai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(factory, "resolve_api_key", lambda config, env=None, cwd=None: "k")
    monkeypatch.setattr(factory, "ChatOpenAI", fake_chatopenai)
    config = langcodeConfig(provider={"max_retries": 5})
    factory.build_model(config)
    assert captured["max_retries"] == 5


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


def test_mock_model_stream_parallel_tool_calls_aggregated_by_index():
    """模拟真实 API 的并行调用流式下发：多个 tool_call 各带独立 index，
    同一调用的 args 跨分片分段下发，聚合后还原为完整 args。"""
    model = MockModel.from_steps([AIMessage(content="并行执行两件事", tool_calls=[
        {"name": "bash", "args": {"command": "ls"}, "id": "c1"},
        {"name": "read_file", "args": {"file_path": "a.txt"}, "id": "c2"},
    ])])
    merged = None
    tool_chunks = []
    for chunk in model.stream([]):
        merged = chunk if merged is None else merged + chunk
        if chunk.tool_call_chunks:
            tool_chunks.append(chunk)
    assert merged is not None
    assert merged.content == "并行执行两件事"
    calls = {tc["name"]: tc["args"] for tc in merged.tool_calls}
    assert calls == {
        "bash": {"command": "ls"},
        "read_file": {"file_path": "a.txt"},
    }
    # args 确实跨分片下发（每个调用 2 段，合计 ≥2 个 tool 分片），锁定跨分片聚合被真实执行
    assert len(tool_chunks) >= 2


def test_mock_model_supports_bind_tools():
    model = MockModel.reply("ok")
    bound = model.bind_tools([{"type": "function", "function": {"name": "noop"}}])
    result = bound.invoke([])
    assert result.content == "ok"
