"""OpenAI 兼容模型工厂。

默认指向智谱 GLM（OpenAI 兼容端点）；通过配置可切换 DeepSeek、Kimi
或任意兼容服务。mock=True 时返回离线 MockModel，供测试与零配置体验。
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from langcode.config.loader import resolve_api_key
from langcode.config.models import langcodeConfig
from langcode.llm.mock import MockModel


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
    return ChatOpenAI(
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
