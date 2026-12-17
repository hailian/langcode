"""核心 agent loop 测试（MockModel 全离线）。"""


import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langcode.agent.runner import AgentCallbacks, AgentRunner
from langcode.agent.scheduler import schedule_batches
from langcode.llm.mock import MockModel
from langcode.tools.base import ToolContext
from langcode.tools.registry import create_default_registry


@pytest.fixture()
def registry():
    return create_default_registry()


@pytest.fixture()
def ctx(tmp_path):
    return ToolContext(working_dir=tmp_path, session_id="test")


def test_schedule_batches_groups_concurrent_safe():
    specs = {
        "read_file": type("S", (), {"concurrent_safe": True, "name": "read_file"})(),
        "bash": type("S", (), {"concurrent_safe": False, "name": "bash"})(),
    }
    calls = [
        {"name": "read_file", "args": {}, "id": "1"},
        {"name": "read_file", "args": {}, "id": "2"},
        {"name": "bash", "args": {}, "id": "3"},
        {"name": "bash", "args": {}, "id": "4"},
        {"name": "unknown", "args": {}, "id": "5"},
        {"name": "read_file", "args": {}, "id": "6"},
    ]
    batches = schedule_batches(calls, specs)  # type: ignore[arg-type]
    assert [[c["id"] for c in b] for b in batches] == [["1", "2"], ["3"], ["4"], ["5"], ["6"]]


async def test_agent_loop_tool_then_answer(registry, ctx):
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": "echo loop-ok"}, "id": "c1"}]),
            AIMessage(content="命令输出已完成"),
        ]
    )
    runner = AgentRunner(model, registry, ctx, thread_id="t1")
    tokens, tool_calls, tool_results = [], [], []

    def on_token(t):
        tokens.append(t)

    def on_tool_call(name, payload):
        tool_calls.append((name, payload))

    def on_tool_result(name, payload):
        tool_results.append((name, payload))

    final = await runner.run("跑一下命令", AgentCallbacks(
        on_token=on_token, on_tool_call=on_tool_call, on_tool_result=on_tool_result
    ))
    assert final.content == "命令输出已完成"
    assert "".join(tokens) == "命令输出已完成"
    assert tool_calls and tool_calls[0][0] == "bash"
    assert tool_results and "loop-ok" in tool_results[0][1]["output"]


async def test_tool_message_fed_back_to_model(registry, ctx):
    """第二轮调用时模型应收到第一轮的 ToolMessage。"""
    seen: list = []

    class InspectMock(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    model = InspectMock.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "a.txt"}, "id": "c1"}]),
            AIMessage(content="读完"),
        ]
    )
    (ctx.working_dir / "a.txt").write_text("内容X\n", encoding="utf-8")
    runner = AgentRunner(model, registry, ctx, thread_id="t2")
    final = await runner.run("读文件", AgentCallbacks())
    assert final.content == "读完"
    second_call_messages = seen[1]
    tool_msgs = [m for m in second_call_messages if isinstance(m, ToolMessage)]
    assert tool_msgs and "内容X" in tool_msgs[0].content
    assert tool_msgs[0].tool_call_id == "c1"


async def test_system_message_prepended(registry, ctx):
    seen: list = []

    class InspectMock(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    model = InspectMock.reply("好的")
    runner = AgentRunner(model, registry, ctx, thread_id="t3")
    await runner.run("你好", AgentCallbacks())
    first = seen[0]
    assert isinstance(first[0], SystemMessage)
    assert "langcode" in first[0].content
    assert isinstance(first[-1], HumanMessage)


async def test_system_prompt_assembled_once_per_graph(registry, ctx, monkeypatch):
    """多轮循环中系统提示词只组装一次（此前每轮 call_model 重新组装）。"""
    import langcode.agent.graph as graph_mod
    from langcode.agent.runner import AgentCallbacks, AgentRunner

    original = graph_mod.build_system_prompt
    calls = []

    def counting_build(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(graph_mod, "build_system_prompt", counting_build)

    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "glob", "args": {"pattern": "*"}, "id": "c1"}]),
            AIMessage(content="done"),
        ]
    )
    runner = AgentRunner(model, registry, ctx, thread_id="t_prompt_once")
    await runner.run("你好", AgentCallbacks())
    # 两轮 call_model（首轮调工具 + 收尾）只组装一次
    assert len(calls) == 1


async def test_unknown_tool_returns_error_to_model(registry, ctx):
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "no_such_tool", "args": {}, "id": "c1"}]),
            AIMessage(content="工具不存在，任务无法完成"),
        ]
    )
    runner = AgentRunner(model, registry, ctx, thread_id="t4")
    final = await runner.run("用不存在的工具", AgentCallbacks())
    assert final.content == "工具不存在，任务无法完成"


async def test_max_turns_guard(registry, ctx, monkeypatch):
    """模型永远要求调工具时，turn 上限兜底终止。"""
    model = MockModel.from_steps([
        AIMessage(content="", tool_calls=[{"name": "glob", "args": {"pattern": "*"}, "id": f"c{i}"}])
        for i in range(10)
    ])
    runner = AgentRunner(model, registry, ctx, thread_id="t5", max_turns=3)
    final = await runner.run("无限循环", AgentCallbacks())
    assert "上限" in final.content


async def test_parallel_safe_tools_execute_in_batch(registry, ctx, tmp_path):
    """两个 read_file 并发安全，应合并执行（结果都返回）。"""
    (tmp_path / "1.txt").write_text("one\n", encoding="utf-8")
    (tmp_path / "2.txt").write_text("two\n", encoding="utf-8")
    model = MockModel.from_steps(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": {"file_path": "1.txt"}, "id": "a"},
                    {"name": "read_file", "args": {"file_path": "2.txt"}, "id": "b"},
                ],
            ),
            AIMessage(content="两个都读了"),
        ]
    )
    runner = AgentRunner(model, registry, ctx, thread_id="t6")
    results = []

    def on_tool_result(name, payload):
        results.append(payload["output"])

    final = await runner.run("读两个文件", AgentCallbacks(on_tool_result=on_tool_result))
    assert final.content == "两个都读了"
    assert any("one" in r for r in results) and any("two" in r for r in results)


def test_system_prompt_reports_real_platform(tmp_path):
    """环境信息里的平台取自 platform.system()，不再硬编码 linux。"""
    import platform

    from langcode.agent.prompts import build_system_prompt

    prompt = build_system_prompt(tmp_path, "test-model")
    assert f"平台: {platform.system()}" in prompt
    assert "平台: linux" not in prompt or platform.system() == "Linux"


def test_git_branch_reads_head_file(tmp_path):
    """_git_branch 直接读 .git/HEAD 而非 fork git 子进程。

    常规仓库（.git 目录 + ref: refs/heads/x）、worktree（.git 指向 gitdir 的
    文件）、detached HEAD（裸 commit id 返回短 id）、非 git 目录（None）四态。
    """
    from langcode.agent.prompts import _git_branch

    # 常规仓库
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    assert _git_branch(tmp_path) == "main"

    # detached HEAD：裸 commit id 返回前 12 位
    (tmp_path / ".git" / "HEAD").write_text("abcdef0123456789abcdef0123456789abcdef01\n", encoding="utf-8")
    assert _git_branch(tmp_path) == "abcdef012345"  # 短 hash 取 12 位

    # worktree：.git 是指向 gitdir 的文件（先清掉目录形态的 .git）
    import shutil

    shutil.rmtree(tmp_path / ".git")
    gitdir = tmp_path / "worktrees" / "wt"
    gitdir.mkdir(parents=True, exist_ok=True)
    (tmp_path / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    (gitdir / "HEAD").write_text("ref: refs/heads/feature/x\n", encoding="utf-8")
    assert _git_branch(tmp_path) == "x"

    # 非 git 目录
    assert _git_branch(tmp_path / "no-such-dir") is None


def test_git_branch_worktree_relative_gitdir_resolved_against_git_file(tmp_path, monkeypatch):
    """worktree 相对 gitdir 按 .git 文件所在目录解析（旧实现相对进程 cwd）。

    `git worktree add` 在 worktree 的 .git 文件里写相对路径（如
    `gitdir: ../main/.git/worktrees/wt`）——旧实现 Path(line) 相对进程
    cwd 解析，cwd ≠ worktree 根时 HEAD 读取失败，分支从系统提示词
    静默消失。
    """
    import os

    from langcode.agent.prompts import _git_branch

    repo = tmp_path / "repo"
    worktree = tmp_path / "tree"
    (repo / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (repo / ".git" / "worktrees" / "wt" / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: ../repo/.git/worktrees/wt\n", encoding="utf-8")

    # 进程 cwd 与 worktree 根不同（生产常态：REPL 可在任意目录启动）
    monkeypatch.chdir(tmp_path)
    assert os.getcwd() != worktree
    assert _git_branch(worktree) == "feature"

    # 绝对 gitdir 既有行为不变
    (worktree / ".git").write_text(f"gitdir: {repo / '.git' / 'worktrees' / 'wt'}\n", encoding="utf-8")
    assert _git_branch(worktree) == "feature"
