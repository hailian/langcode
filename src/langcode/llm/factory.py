"""OpenAI 兼容模型工厂。

默认指向智谱 GLM（OpenAI 兼容端点）；通过配置可切换 DeepSeek、Kimi
或任意兼容服务。mock=True 时返回离线 MockModel，供测试与零配置体验。

熔断包装：ChatOpenAI 外层包 CircuitBreakerChatModel——连续失败达阈值
后熔断开启，期间调用直接抛 CircuitBreakerOpenError（快速失败），恢复
窗口后放一个探测请求，成功则关闭熔断。MockModel 不包装（离线无失败
语义）。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr

from langcode.config.loader import resolve_api_key
from langcode.config.models import CircuitBreakerConfig, langcodeConfig
from langcode.llm.mock import MockModel


class CircuitBreakerOpenError(RuntimeError):
    """熔断开启中：LLM 持续失败，快速失败而非走完整重试链。"""

    def __init__(self, recovery_seconds: float) -> None:
        super().__init__(
            f"LLM 服务熔断中（连续失败达阈值），{recovery_seconds:.0f}s 后自动放探测请求；"
            "若持续不可用请检查网络/端点配置"
        )


class CircuitBreakerChatModel(BaseChatModel):
    """熔断包装的 ChatModel：委托内层模型，连续失败达阈值后快速失败。

    状态机：closed（正常）→ open（熔断，拒绝调用）→ half-open（探测）
    → closed（探测成功）/ open（探测失败，重新计时）。
    """

    inner: Any
    config: CircuitBreakerConfig
    # 私有状态（不参与序列化/校验，pydantic v2 用 PrivateAttr 声明可变计数）
    _failures: int = PrivateAttr(default=0)
    _opened_at: float = PrivateAttr(default=0.0)

    @property
    def _llm_type(self) -> str:
        return f"circuit_breaker({self.inner._llm_type})"

    def _check(self) -> None:
        if not self.config.enabled:
            return
        if self._failures < self.config.failure_threshold:
            return
        if time.monotonic() - self._opened_at < self.config.recovery_seconds:
            raise CircuitBreakerOpenError(self.config.recovery_seconds)
        # 恢复窗口已过：half-open 放探测（由调用方请求承担探测语义）

    def _record(self, ok: bool) -> None:
        if not self.config.enabled:
            return
        if ok:
            self._failures = 0
            self._opened_at = 0.0
            return
        self._failures += 1
        # 达阈值即（重）开熔断并重新计时。旧实现只在 _opened_at == 0.0（首次
        # 熔断）时计时：half-open 探测失败后 _opened_at 保持旧值，首个恢复窗口
        # 一过 _check 的窗口判断恒为 False——熔断器永久放行，持续故障全部穿透
        # 到完整重试链（docstring 声称的「探测失败，重新计时」未兑现）。
        # 熔断期间 _check 拒绝的调用不走 _record，这里的失败只可能是探测，
        # 重新计时不会误伤 closed 态的计数累积（failures < threshold 不触发）。
        if self._failures >= self.config.failure_threshold:
            self._opened_at = time.monotonic()

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self._check()
        try:
            result = await self.inner._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
            # streaming=True 的内层对部分 OpenAI 兼容端点返回流对象而非 dict：
            # 聚合分片为完整 AIMessage（langchain 官方聚合口径）
            if hasattr(result, "__aiter__"):
                final = None
                async for chunk in result:
                    final = chunk if final is None else final + chunk
                result = final
        except ValueError as exc:
            if "Unexpected response type" not in str(exc):
                self._record(False)
                raise
            # 内层 _generate 返回 AsyncStream：走 _astream 聚合回退
            final = None
            async for chunk in self.inner._astream(messages, stop=stop, run_manager=run_manager, **kwargs):
                final = chunk if final is None else final + chunk
            result = final
        except Exception:
            self._record(False)
            raise
        # 统一转换为 ChatResult（langchain _agenerate_with_cache 期望 ChatResult）
        if hasattr(result, "generations"):
            self._record(True)
            return result
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        if hasattr(result, "message"):
            # ChatGenerationChunk → ChatResult
            self._record(True)
            return ChatResult(generations=[ChatGeneration(message=result.message)])
        # AIMessage → ChatResult
        self._record(True)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=result.content))])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._check()
        try:
            result = self.inner._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except Exception:
            self._record(False)
            raise
        self._record(True)
        return result

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self._check()
        completed = False
        try:
            yield from self.inner._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
            completed = True
        except Exception:
            self._record(False)
            raise
        if completed:
            self._record(True)

    def bind_tools(self, tools, tool_choice=None, strict=None, **kwargs):
        """绑定工具但保留熔断包装：内层只做工具 schema 转换，调用仍经本层。

        旧实现直接 return self.inner.bind_tools(...)——agent 图在构建期经
        bind_tools 生成 model_with_tools（graph.call_model 每轮 ainvoke 的就是
        它），主循环全部请求打在内层 Runnable 上，_check/_record 永不执行，
        熔断器对主循环零保护（只覆盖了不经 bind_tools 的压缩摘要调用）。
        现在让内层完成工具转换，再以本层为 bound 重建绑定：调用路径经
        CircuitBreakerChatModel._agenerate，熔断计数/快速失败对主循环生效。
        """
        from langchain_core.runnables import RunnableBinding

        bound = self.inner.bind_tools(tools, tool_choice=tool_choice, strict=strict, **kwargs)
        return RunnableBinding(bound=self, kwargs=dict(getattr(bound, "kwargs", {})))


def build_model(config: langcodeConfig, cwd: Path | None = None) -> BaseChatModel:
    """按配置构建聊天模型；cwd 用于定位 .env，应与 load_config 的 cwd 一致。"""
    if config.provider.mock:
        return MockModel()
    api_key = resolve_api_key(config, cwd=cwd)
    if not api_key:
        raise RuntimeError(
            f"缺少 API key：请设置环境变量 {config.provider.api_key_env}（见 .env.example），"
            "或在配置文件 provider.api_key 中提供；离线测试可设置 langcode_MOCK=1"
        )
    chat = ChatOpenAI(
        model=config.provider.model,
        api_key=api_key,
        base_url=config.provider.base_url,
        temperature=config.provider.temperature,
        max_tokens=config.provider.max_tokens,
        timeout=config.provider.timeout_seconds,
        streaming=True,
        # 瞬时错误（429/5xx/连接失败）自动重试：流式长任务被单个网络抖动击穿整轮不可取
        max_retries=config.provider.max_retries,
    )
    # 熔断包装（mock 不包装：离线无失败语义）；熔断失败快速失败而非
    # 每轮走完整重试链空耗时间，持续不可用时给用户明确恢复窗口
    if config.provider.circuit_breaker.enabled:
        return CircuitBreakerChatModel(inner=chat, config=config.provider.circuit_breaker)
    return chat
