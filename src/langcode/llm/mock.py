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
        """模拟真实 API 的流式产出：文本按字分片，tool_call 分片携带**分段 args**。

        与真实 API 对齐的关键点：
        - 多个 tool_call 各带独立 index（并行调用的聚合键）
        - 同一调用的 args 以字符串片段跨分片下发（基类按 index 拼接后解析 JSON），
          覆盖生产路径上"多分片批量聚合"的代码，否则该路径无测试锁定
        """
        message = self._next_message()
        pieces = list(message.content) if isinstance(message.content, str) else [message.content]
        # 空内容也必须产出至少一个分片，否则基类判为无生成结果
        chunks = pieces if pieces else [""]
        for piece in chunks:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece, id=message.id or "mock"))
        if not message.tool_calls:
            return
        for idx, tc in enumerate(message.tool_calls):
            args_str = json.dumps(tc["args"], ensure_ascii=False)
            half = max(1, len(args_str) // 2)
            # 同一 index 的两段 args 在聚合时拼接为完整 JSON——锁定跨分片聚合路径；
            # name/id 只在首段携带（基类按 index 聚合时拼接 name，全段携带会重复）
            for frag_idx, frag in enumerate((args_str[:half], args_str[half:])):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        id=message.id or "mock",
                        tool_call_chunks=[
                            {
                                "name": tc["name"] if frag_idx == 0 else "",
                                "args": frag,
                                "id": (tc.get("id") or f"call_{idx}") if frag_idx == 0 else "",
                                "index": idx,
                            }
                        ],
                    )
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
