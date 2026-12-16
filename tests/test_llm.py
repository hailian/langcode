"""模型工厂测试（全部离线）。"""

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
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
    # 熔断包装会把 mock 结果包一层：禁用熔断让 build_model 直接返回内层（本测试只验证透传）
    config = langcodeConfig(provider={"api_key": None, "circuit_breaker": {"enabled": False}})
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
    config = langcodeConfig(provider={"max_retries": 5, "circuit_breaker": {"enabled": False}})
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


# ---- 熔断器 ----

class _FlakyInner:
    """记录调用次数的桩内层模型（模拟持续失败）。"""

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("模拟端点不可达")
        return "ok-result"

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("模拟端点不可达")
        yield "chunk"

    def bind_tools(self, tools, tool_choice=None, strict=None, **kwargs):
        return self


def test_circuit_breaker_opens_after_threshold(monkeypatch):
    """连续失败达阈值后熔断：后续调用快速失败（不发起真实请求）。"""
    from langcode.config.models import CircuitBreakerConfig
    from langcode.llm.factory import CircuitBreakerChatModel, CircuitBreakerOpenError

    inner = _FlakyInner(fail_times=3)
    breaker = CircuitBreakerChatModel(inner=inner, config=CircuitBreakerConfig(failure_threshold=3, recovery_seconds=60))
    # 前 3 次失败（触发熔断）
    for _ in range(3):
        try:
            breaker._generate([], run_manager=None)
        except ConnectionError:
            pass
    # 第 4 次：熔断开启，快速失败（内层不再被调用）
    with pytest.raises(CircuitBreakerOpenError, match="熔断"):
        breaker._generate([], run_manager=None)
    assert inner.calls == 3  # 熔断后不再打真实端点


def test_circuit_breaker_closes_after_recovery(monkeypatch):
    """恢复窗口后放探测请求：探测成功则关闭熔断恢复正常。"""
    from langcode.config.models import CircuitBreakerConfig
    from langcode.llm.factory import CircuitBreakerChatModel

    fake_now = [1000.0]
    monkeypatch.setattr("langcode.llm.factory.time.monotonic", lambda: fake_now[0])

    inner = _FlakyInner(fail_times=2)
    breaker = CircuitBreakerChatModel(
        inner=inner, config=CircuitBreakerConfig(failure_threshold=2, recovery_seconds=10)
    )
    for _ in range(2):
        try:
            breaker._generate([], run_manager=None)
        except ConnectionError:
            pass
    # 熔断中
    try:
        breaker._generate([], run_manager=None)
        raise AssertionError("应熔断拒绝")
    except RuntimeError as exc:
        assert "熔断" in str(exc)
    # 恢复窗口已过：探测成功（inner 第 3 次调用返回 ok）→ 熔断关闭
    fake_now[0] += 11
    result = breaker._generate([], run_manager=None)
    assert result == "ok-result"
    # 关闭后不再拒绝
    assert breaker._generate([], run_manager=None) == "ok-result"


class _FlakyBindableInner(BaseChatModel):
    """带 bind_tools 的失败桩：返回形态对齐 ChatOpenAI（kwargs 绑定的 RunnableBinding）。

    需真为 Runnable（RunnableBinding 校验 bound 类型），故继承 BaseChatModel。
    """

    fail_times: int = 10
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky-bindable"

    def _ok_result(self):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("模拟端点不可达")
        return self._ok_result()

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("模拟端点不可达")
        return self._ok_result()

    def bind_tools(self, tools, tool_choice=None, strict=None, **kwargs):
        from langchain_core.runnables import RunnableBinding

        return RunnableBinding(bound=self, kwargs={"tools": list(tools)})


def test_circuit_breaker_covers_bind_tools_path():
    """bind_tools 后的调用必须仍经熔断器：主循环（图构建期绑定）不再旁路。

    旧实现 bind_tools 直接返回 self.inner.bind_tools(...)——agent 图的
    model_with_tools 打在内层 Runnable 上，_check/_record 永不执行。
    """
    from langchain_core.messages import HumanMessage

    from langcode.config.models import CircuitBreakerConfig
    from langcode.llm.factory import CircuitBreakerChatModel, CircuitBreakerOpenError

    inner = _FlakyBindableInner(fail_times=10)
    breaker = CircuitBreakerChatModel(
        inner=inner, config=CircuitBreakerConfig(failure_threshold=2, recovery_seconds=60)
    )
    bound = breaker.bind_tools([{"type": "function", "function": {"name": "noop"}}])
    # 绑定结果必须仍指向熔断包装层（而非内层模型）——旧实现此处直接失败
    assert getattr(bound, "bound", None) is breaker, "bind_tools 旁路了熔断器"
    with pytest.raises(ConnectionError):
        bound.invoke([HumanMessage("x")])
    with pytest.raises(ConnectionError):
        bound.invoke([HumanMessage("x")])
    # 两连败后熔断：绑定路径同样快速失败，内层不再被调用
    with pytest.raises(CircuitBreakerOpenError, match="熔断"):
        bound.invoke([HumanMessage("x")])
    assert inner.calls == 2
    # 工具 schema 透传不丢：内层拿到的 tools 与绑定的一致
    assert bound.kwargs.get("tools") == [{"type": "function", "function": {"name": "noop"}}]


def test_circuit_breaker_rearms_after_failed_probe(monkeypatch):
    """探测失败必须重新计时：首个恢复窗口过后熔断器不得永久失效。

    旧实现只在首次熔断（_opened_at == 0.0）时计时，探测失败不刷新
    _opened_at——首个恢复窗口过后 _check 永远放行，持续故障全部穿透。
    """
    from langcode.config.models import CircuitBreakerConfig
    from langcode.llm.factory import CircuitBreakerChatModel, CircuitBreakerOpenError

    fake_now = [1000.0]
    monkeypatch.setattr("langcode.llm.factory.time.monotonic", lambda: fake_now[0])

    inner = _FlakyInner(fail_times=10)
    breaker = CircuitBreakerChatModel(
        inner=inner, config=CircuitBreakerConfig(failure_threshold=2, recovery_seconds=10)
    )
    for _ in range(2):
        try:
            breaker._generate([], run_manager=None)
        except ConnectionError:
            pass
    with pytest.raises(RuntimeError, match="熔断"):
        breaker._generate([], run_manager=None)
    assert inner.calls == 2
    fake_now[0] += 11  # 窗口过：放探测，探测失败（inner.calls=3）→ 必须重新计时
    with pytest.raises(ConnectionError):
        breaker._generate([], run_manager=None)
    assert inner.calls == 3
    # 重新计时生效：立即再调用必须快速失败（旧实现此处永久放行真实请求）
    with pytest.raises(CircuitBreakerOpenError, match="熔断"):
        breaker._generate([], run_manager=None)
    assert inner.calls == 3
    # 下一个恢复窗口过后仍可再探测（open → half-open 循环保持）
    fake_now[0] += 11
    with pytest.raises(ConnectionError):
        breaker._generate([], run_manager=None)
    assert inner.calls == 4


def test_circuit_breaker_disabled_by_config():
    """熔断关闭配置：失败不计数，行为等同裸模型。"""
    from langcode.config.models import CircuitBreakerConfig
    from langcode.llm.factory import CircuitBreakerChatModel

    inner = _FlakyInner(fail_times=10)
    breaker = CircuitBreakerChatModel(
        inner=inner, config=CircuitBreakerConfig(enabled=False, failure_threshold=1, recovery_seconds=1)
    )
    # 失败不触发熔断：连续失败也不拒绝
    for _ in range(5):
        try:
            breaker._generate([], run_manager=None)
        except ConnectionError:
            pass
    assert inner.calls == 5
    # 无 CircuitBreakerOpenError
    try:
        breaker._generate([], run_manager=None)
    except ConnectionError:
        pass
    except RuntimeError as exc:
        raise AssertionError(f"熔断禁用时不应拒绝: {exc}") from exc
