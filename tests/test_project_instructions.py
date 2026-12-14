"""项目指令（AGENTS.md）注入系统提示词与 section 化组装的回归测试。"""

from __future__ import annotations

from pathlib import Path

from langcode.agent.graph import build_agent_graph
from langcode.agent.prompts import (
    build_system_prompt,
    load_project_instructions,
)
from langcode.tools.registry import ToolRegistry


def test_agents_md_lands_in_system_prompt(tmp_path: Path):
    """AGENTS.md 内容进入系统提示词，带覆盖声明。"""
    (tmp_path / "AGENTS.md").write_text(
        "# 项目规范\n所有测试必须使用 tmp_path。\n", encoding="utf-8", newline="\n"
    )
    assert load_project_instructions(tmp_path) == "# 项目规范\n所有测试必须使用 tmp_path。"
    prompt = build_system_prompt(tmp_path, "model-x", project_instructions=load_project_instructions(tmp_path))
    assert "# 项目指令" in prompt
    assert "所有测试必须使用 tmp_path" in prompt
    assert "覆盖默认行为" in prompt  # 覆盖声明存在
    # 指令段在工具规则之后、输出风格之前（用户提供上下文区，不伪装成系统级身份）
    assert prompt.index("# 工具使用规则") < prompt.index("# 项目指令") < prompt.index("# 回复风格")


async def test_graph_build_injects_agents_md(tmp_path: Path):
    """生产路径（build_agent_graph）直接把 AGENTS.md 注入系统消息。"""
    (tmp_path / "AGENTS.md").write_text("提交信息必须用中文。\n", encoding="utf-8", newline="\n")
    graph = build_agent_graph(model=_NilModel(), registry=ToolRegistry(), ctx=_ctx(tmp_path))
    await graph.ainvoke({"messages": []})
    first = _NilModel.seen[0]
    assert "提交信息必须用中文" in first.content
    assert "# 项目指令" in first.content


async def test_no_agents_md_keeps_prompt_clean(tmp_path: Path):
    """无 AGENTS.md 时不出现空的项目指令段。"""
    graph = build_agent_graph(model=_NilModel(), registry=ToolRegistry(), ctx=_ctx(tmp_path))
    await graph.ainvoke({"messages": []})
    assert "# 项目指令" not in _NilModel.seen[0].content


def test_agents_md_truncated_when_oversized(tmp_path: Path):
    """超长 AGENTS.md 截断并提示原始字符数（与工具输出截断同口径文案风格）。"""
    body = "行" * 25_000
    (tmp_path / "AGENTS.md").write_text(body, encoding="utf-8", newline="\n")
    loaded = load_project_instructions(tmp_path)
    assert len(loaded) < len(body)
    assert "项目指令已截断：原始 25000 字符 > 20000 上限" in loaded
    assert loaded.startswith("行")


def test_empty_agents_md_returns_none(tmp_path: Path):
    """空白 AGENTS.md 视为无指令（不注入空段）。"""
    (tmp_path / "AGENTS.md").write_text("   \n\n", encoding="utf-8", newline="\n")
    assert load_project_instructions(tmp_path) is None
    assert "# 项目指令" not in build_system_prompt(tmp_path, "m")


def test_identity_prefix_overrides_default(tmp_path: Path):
    """子代理 system_prefix 覆盖默认身份，其余段不受影响。"""
    prompt = build_system_prompt(tmp_path, "m", system_prefix="你是代码审查员。")
    assert prompt.startswith("你是代码审查员。")
    assert "langcode" not in prompt.split("# 环境信息")[0]
    assert "# 环境信息" in prompt and "# 工具使用规则" in prompt and "# 回复风格" in prompt


def _ctx(tmp_path: Path):
    from langcode.tools.base import ToolContext

    return ToolContext(working_dir=tmp_path)


class _NilModel:
    """最小假模型：记录收到的消息并回一条文本 AIMessage，供 graph 单次 ainvoke。"""

    model_name = "nil"
    seen: list = []

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    async def ainvoke(self, messages, *args, **kwargs):  # noqa: ANN001
        from langchain_core.messages import AIMessage

        type(self).seen = list(messages)
        return AIMessage(content="ok")
