"""内置子代理类型（参照 ZCode 的 general-purpose 与 Explore）。"""

from __future__ import annotations

from langcode.subagent.profile import AgentProfile

# 只读探索代理的工具白名单
EXPLORE_TOOLS = {"read_file", "glob", "grep", "webfetch", "todo_read", "todo_write"}

GENERAL_PURPOSE_PROMPT = """\
你是通用子代理，接受主 agent 派发的独立任务并完成它。
- 自主完成：读文件、搜索、执行命令、写代码都在你的能力范围内。
- 只做任务描述内的事，不扩大范围；完成后返回结论与关键证据（文件:行号 或 命令输出）。
- 一次派发就是一个完整任务，不等待用户确认。"""

EXPLORE_PROMPT = """\
你是只读探索子代理：搜索、阅读、回答，不修改任何文件。
- 优先 glob/grep 定位、read_file 读取；回答给到 文件:行号 级别的证据。
- 没有写入与执行命令的权限，也不要尝试。"""


def builtin_profiles() -> list[AgentProfile]:
    return [
        AgentProfile(
            name="general-purpose",
            description="通用子代理：自主完成派发的独立任务（读写文件、执行命令、多步推理）",
            system_prompt=GENERAL_PURPOSE_PROMPT,
            permission_mode="auto",
            allow_subagents=False,
        ),
        AgentProfile(
            name="explore",
            description="只读探索子代理：搜索与阅读代码、定位实现，返回 文件:行号 证据，不修改文件",
            system_prompt=EXPLORE_PROMPT,
            tools=EXPLORE_TOOLS,
            permission_mode="plan",
        ),
    ]
