"""熔断器与真实流式端点兼容性测试。

需要真实 API key（.env 配置）时运行；CI 离线环境自动跳过。
覆盖真实端点暴露的三个兼容问题：
1. ChatOpenAI(streaming=True) 的 _agenerate 对部分 OpenAI 兼容端点
   返回 AsyncStream 而非 dict——熔断器需聚合流分片
2. 聚合结果是 ChatGenerationChunk 而非 ChatResult——需统一转换
3. 位置参数构造 pydantic v2 模型抛 TypeError——需关键字参数
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from langcode.config.models import CircuitBreakerConfig


def _has_real_key() -> bool:
    """真实 key 判定：环境变量或工作区 .env 文件（二选一即可）。"""
    if os.environ.get("langcode_API_KEY"):
        return True
    try:
        env_path = Path(__file__).resolve().parent.parent / ".env"
        return "langcode_API_KEY=" in env_path.read_text(encoding="utf-8")
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_real_key(),
    reason="需要真实 API key（环境变量 langcode_API_KEY 或 .env 配置）",
)


def _real_model():
    """加载真实模型；key 缺失时由 pytestmark 拦截，此处仅构造。"""
    from langcode.config.loader import load_config
    from langcode.llm.factory import build_model

    return build_model(load_config())


async def test_circuit_breaker_wraps_real_model():
    """真实端点往返：熔断器包装的真实模型能完成一次完整调用。"""
    model = _real_model()
    from langchain_core.messages import HumanMessage

    resp = await asyncio.wait_for(
        model.ainvoke([HumanMessage(content="回复'OK'")]),
        timeout=60,
    )
    assert resp.content, "真实 API 应返回非空内容"


async def test_circuit_breaker_records_success():
    """成功调用后熔断计数归零（closed 状态维持）。"""
    model = _real_model()
    # 私有状态经 PrivateAttr 管理
    assert model._failures == 0
    from langchain_core.messages import HumanMessage

    await asyncio.wait_for(
        model.ainvoke([HumanMessage(content="回复'1'")]),
        timeout=60,
    )
    assert model._failures == 0, "成功调用后失败计数应归零"


async def test_circuit_breaker_keyword_construction():
    """构造签名：pydantic v2 位置参数抛 TypeError，关键字参数成功。"""
    from langcode.llm.factory import CircuitBreakerChatModel
    from langcode.llm.mock import MockModel

    inner = MockModel.reply("ok")
    # 位置参数（旧 bug）：抛 TypeError
    with pytest.raises(TypeError):
        CircuitBreakerChatModel(inner, CircuitBreakerConfig())
    # 关键字参数（当前实现）：成功
    cb = CircuitBreakerChatModel(inner=inner, config=CircuitBreakerConfig())
    assert cb.inner is inner


async def test_agenerate_stream_aggregation():
    """流式端点兼容：_agenerate 返回 AsyncStream 时聚合为 ChatResult。

    真实 endpoint（streaming=True）暴露的路径——用桩复现：内层 _agenerate
    返回可异步迭代的 chunk 序列，熔断器聚合后 langchain 能消费。
    """
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk, ChatResult

    from langcode.llm.factory import CircuitBreakerChatModel

    class _ChunkStream:
        """模拟端点返回的 AsyncStream：异步可迭代的 ChatGenerationChunk 序列。"""

        def __init__(self, chunks):
            self._chunks = chunks

        def __aiter__(self):
            self._iter = iter(self._chunks)
            return self

        async def __anext__(self):
            try:
                return next(self._iter)
            except StopIteration:
                raise StopAsyncIteration from None

    class _StreamingInner:
        """模拟 streaming=True 端点：_agenerate 返回 chunk 流对象。"""

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            return _ChunkStream([
                ChatGenerationChunk(message=AIMessageChunk(content="部分1")),
                ChatGenerationChunk(message=AIMessageChunk(content="部分2")),
            ])

    model = CircuitBreakerChatModel(inner=_StreamingInner(), config=CircuitBreakerConfig())
    result = await model._agenerate([], run_manager=None)
    # 聚合结果必须是 ChatResult（langchain _agenerate_with_cache 期望）
    assert isinstance(result, ChatResult), f"聚合结果类型: {type(result).__name__}"
    assert result.generations[0].message.content == "部分1部分2"


async def test_agenerate_value_error_fallback():
    """内层 ValueError（Unexpected response type）时走 _astream 聚合回退。"""
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    from langcode.llm.factory import CircuitBreakerChatModel

    class _BrokenThenStreamingInner:
        """_agenerate 抛 Unexpected response type，_astream 正常流式。"""

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            raise ValueError("Unexpected response type from OpenAI-compatible endpoint.")

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            yield ChatGenerationChunk(message=AIMessageChunk(content="回退聚合"))
            yield ChatGenerationChunk(message=AIMessageChunk(content="OK"))

    model = CircuitBreakerChatModel(inner=_BrokenThenStreamingInner(), config=CircuitBreakerConfig())
    result = await model._agenerate([], run_manager=None)
    assert "回退聚合" in result.generations[0].message.content
    assert "OK" in result.generations[0].message.content
