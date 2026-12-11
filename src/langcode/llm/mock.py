"""离线 MockModel：按脚本逐步返回预设的 AIMessage，无需网络与 API key。

用于 pytest 与 LANGCODE_MOCK=1 的零配置体验；脚本耗尽后固定返回提示文本。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class MockModel(BaseChatModel):
    """脚本化聊天模型。steps 中每项是一个 AIMessage（可带 tool_calls）。"""

    steps: list[AIMessage] = []
    _cursor: int = 0

    @classmethod
    def from_steps(cls, steps: list[AIMessage]) -> MockModel:
        return cls(steps=list(steps))

    @classmethod
    def reply(cls, text: str, **kwargs: Any) -> MockModel:
        """单轮文本回复的最简构造。"""
        return cls.from_steps([AIMessage(content=text, **kwargs)])

    @property
    def _llm_type(self) -> str:
        return "mock"

    def bind_tools(
        self,
        tools: Any,
        tool_choice: Any = None,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """基类默认未实现工具绑定；mock 只需返回绑定的 Runnable 以走通调用链。"""
        return self.bind(tools=tools)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self._next_message()
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """把文本按字符切片产出，模拟流式输出；tool_calls 在最后一个分片携带。"""
        message = self._next_message()
        pieces = list(message.content) if isinstance(message.content, str) else [message.content]
        # 空内容也必须产出至少一个分片，否则基类判为无生成结果
        chunks = pieces if pieces else [""]
        total = len(chunks)
        for i, piece in enumerate(chunks):
            kwargs_chunk: dict[str, Any] = {}
            if message.tool_calls and i == total - 1:
                # AIMessageChunk 通过 tool_call_chunks（args 为字符串）聚合 tool_calls
                kwargs_chunk["tool_call_chunks"] = [
                    {
                        "name": tc["name"],
                        "args": json.dumps(tc["args"], ensure_ascii=False),
                        "id": tc.get("id") or f"call_{i}",
                        "index": 0,
                    }
                    for tc in message.tool_calls
                ]
            if message.additional_kwargs.get("reasoning_content") and i == total - 1:
                kwargs_chunk["additional_kwargs"] = {
                    "reasoning_content": message.additional_kwargs["reasoning_content"]
                }
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=piece, id=message.id or "mock", **kwargs_chunk)
            )

    def _next_message(self) -> AIMessage:
        if self._cursor < len(self.steps):
            message = self.steps[self._cursor]
        else:
            message = AIMessage(content="[mock] 脚本已耗尽，此为占位回复。")
        self._cursor += 1
        return AIMessage(
            content=message.content,
            tool_calls=message.tool_calls,
            additional_kwargs=message.additional_kwargs,
        )
