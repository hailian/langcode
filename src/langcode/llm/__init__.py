"""模型接入：OpenAI 兼容工厂 + 离线 MockModel。"""

from langcode.llm.factory import build_model
from langcode.llm.mock import MockModel

__all__ = ["MockModel", "build_model"]
