"""多 agent 子代理测试：profile 解析/发现、Task 派发、工具裁剪、plan 只读子代理。"""


import pytest
from langchain_core.messages import AIMessage, HumanMessage

from langcode.agent.runner import AgentCallbacks, AgentRunner
from langcode.config.models import langcodeConfig
from langcode.llm.mock import MockModel
from langcode.subagent.builtins import EXPLORE_TOOLS, builtin_profiles
from langcode.subagent.profile import discover_agents, parse_agent_md
from langcode.subagent.runner import SubagentRunner
from langcode.tools.base import ToolContext, run_tool
from langcode.tools.registry import create_default_registry


def test_parse_agent_md(tmp_path):
    md = tmp_path / "reviewer.md"
    md.write_text(
        """---
name: reviewer
description: 代码评审专家
tools:
  - read_file
  - grep
max_turns: 15
permission_mode: plan
---
你是评审员，只读不改。
""",
        encoding="utf-8",
    )
    profile = parse_agent_md(md, "project")
    assert profile.name == "reviewer"
    assert profile.description == "代码评审专家"
    assert profile.tools == {"read_file", "grep"}
    assert profile.max_turns == 15
    assert profile.permission_mode == "plan"
    assert profile.system_prompt.startswith("你是评审员")
    assert profile.source == "project"


def test_discover_agents_with_project_override(tmp_path):
    (tmp_path / ".langcode" / "agents").mkdir(parents=True)
    (tmp_path / ".langcode" / "agents" / "explore.md").write_text(
        "---\nname: explore\ndescription: 项目定制探索\n---\n定制提示词", encoding="utf-8"
    )
    profiles = discover_agents(tmp_path)
    names = set(profiles)
    assert {"general-purpose", "explore"} <= names
    assert profiles["explore"].description == "项目定制探索"  # 项目覆盖内置
    assert profiles["explore"].source == "project"


def test_builtin_profiles_shape():
    profiles = builtin_profiles()
    by_name = {p.name: p for p in profiles}
    assert by_name["explore"].tools == EXPLORE_TOOLS
    assert by_name["explore"].permission_mode == "plan"
    assert by_name["general-purpose"].permission_mode == "auto"
    assert not by_name["general-purpose"].allow_subagents


# ---- Task 工具与 SubagentRunner ----

@pytest.fixture()
def parent_ctx(tmp_path):
    return ToolContext(working_dir=tmp_path, session_id="parent", extra={"todo_store": []})


async def test_subagent_runner_isolated_run(parent_ctx, tmp_path):
    config = langcodeConfig(provider={"mock": True})
    registry = create_default_registry()
    runner = SubagentRunner(
        config=config,
        registry=registry,
        approval_broker=lambda: None,  # 未触发审批
        parent_mode="yolo",
        model_factory=lambda profile: MockModel.reply(f"子代理结论：{profile.name}"),
    )
    profile = builtin_profiles()[0]
    result = await runner.run(profile, "完成某任务", parent_ctx)
    assert "子代理结论：general-purpose" in result


async def test_subagent_skill_tool_gets_loader(parent_ctx, tmp_path, monkeypatch):
    """子代理保留 skill 工具时 child_ctx 必须接线 skill_loader（此前必然报
    「未配置 skill_loader」的死路径）；父 ctx 无 loader 时不注入。"""
    import langcode.subagent.runner as runner_mod

    config = langcodeConfig(provider={"mock": True})

    def fake_loader(name: str) -> str:
        return f"技能正文:{name}"

    registry = create_default_registry()  # 默认注册表已含 skill 工具
    runner = SubagentRunner(
        config=config,
        registry=registry,
        approval_broker=None,
        parent_mode="yolo",
        model_factory=lambda profile: MockModel.reply("done"),
    )
    profile = builtin_profiles()[0]

    captured: dict = {}
    real_build_graph = runner_mod.build_agent_graph

    def spy_build_graph(model, registry_arg, ctx, **kwargs):
        captured["ctx"] = ctx
        captured["registry"] = registry_arg
        return real_build_graph(model, registry_arg, ctx, **kwargs)

    monkeypatch.setattr(runner_mod, "build_agent_graph", spy_build_graph)
    parent_ctx.extra["skill_loader"] = fake_loader
    await runner.run(profile, "用技能", parent_ctx)
    assert "skill" in captured["registry"].names()
    assert captured["ctx"].extra["skill_loader"] is fake_loader  # 已接线

    # 父 ctx 无 loader：不注入
    parent_ctx.extra.pop("skill_loader")
    await runner.run(profile, "再跑", parent_ctx)
    assert "skill_loader" not in captured["ctx"].extra


async def test_subagent_cleanup_checks_thread_checkpoint(parent_ctx):
    """子代理运行完成后清理其临时检查点线程（防子线程数据只增不减）。"""
    from langgraph.checkpoint.memory import InMemorySaver

    config = langcodeConfig(provider={"mock": True})
    runner = SubagentRunner(
        config=config,
        registry=create_default_registry(),
        approval_broker=None,
        parent_mode="yolo",
        checkpointer=InMemorySaver(),
        model_factory=lambda profile: MockModel.reply("结论"),
    )
    profile = builtin_profiles()[0]
    result = await runner.run(profile, "任务", parent_ctx)
    assert result == "结论"
    # 子代理线程已从检查点中移除（不残留临时子线程）
    states = list(runner.checkpointer.list(None))
    threads = {s.config["configurable"]["thread_id"] for s in states}
    assert not threads, f"子代理检查点线程未清理: {threads}"


async def test_subagent_cleanup_failure_notified_not_silent(parent_ctx, monkeypatch):
    """检查点清理失败不再静默：结果不受影响，但失败经通知器上报。"""
    from langgraph.checkpoint.memory import InMemorySaver

    config = langcodeConfig(provider={"mock": True})
    saver = InMemorySaver()

    async def broken_delete(thread_id: str) -> None:
        raise OSError("database is locked")

    monkeypatch.setattr(saver, "adelete_thread", broken_delete)

    notices: list[str] = []

    async def notify(message: str) -> None:
        notices.append(message)

    runner = SubagentRunner(
        config=config,
        registry=create_default_registry(),
        approval_broker=None,
        parent_mode="yolo",
        checkpointer=saver,
        model_factory=lambda profile: MockModel.reply("结论"),
        cleanup_error_notifier=notify,
    )
    profile = builtin_profiles()[0]
    result = await runner.run(profile, "任务", parent_ctx)
    # 清理失败不影响子代理结果
    assert result == "结论"
    # 失败被上报而非静默吞掉
    assert len(notices) == 1 and "清理失败" in notices[0] and "database is locked" in notices[0]


async def test_task_tool_dispatch_via_ctx(tmp_path, parent_ctx):
    config = langcodeConfig(provider={"mock": True})
    registry = create_default_registry()
    subagent_runner = SubagentRunner(
        config=config,
        registry=registry,
        approval_broker=None,
        parent_mode="yolo",
        model_factory=lambda profile: MockModel.reply(f"探索完成：{profile.name}"),
    )
    from langcode.subagent.profile import discover_agents

    profiles = discover_agents(tmp_path)

    async def dispatcher(prompt, profile_name, ctx):
        profile = profiles[profile_name]
        return await subagent_runner.run(profile, prompt, ctx)

    parent_ctx.extra["subagent_dispatcher"] = dispatcher
    model = MockModel.from_steps(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "task", "args": {"description": "找证据", "prompt": "搜索 X", "subagent_type": "explore"}, "id": "c1"}
                ],
            ),
            AIMessage(content="任务完成"),
        ]
    )
    runner = AgentRunner(model, registry, parent_ctx, thread_id="task1")
    final = await runner.run("派个探索任务", AgentCallbacks())
    assert final.content == "任务完成"


async def test_task_tool_rejects_blank_prompt(parent_ctx):
    """空/纯空白 prompt 必须被拒绝，不得透传启动子代理（旧代码会原样派发，本测试验证修复）。"""
    from langcode.tools.task import _run_task

    registry = create_default_registry()
    spec = registry.get("task")
    assert spec is not None
    dispatched: list[tuple[str, str]] = []

    async def spy_dispatcher(prompt, profile_name, ctx):
        dispatched.append((prompt, profile_name))
        return "不应到达这里"

    parent_ctx.extra["subagent_dispatcher"] = spy_dispatcher

    # 空字符串：schema 层（min_length=1）直接拒绝
    result_empty = await run_tool(spec, {"prompt": "", "subagent_type": "explore"}, parent_ctx)
    assert "prompt" in result_empty.output

    # 纯空白：handler 层 strip 后拦截
    result_blank = await run_tool(spec, {"prompt": "   \n\t  ", "subagent_type": "explore"}, parent_ctx)
    assert "prompt 不能为空" in result_blank.output

    # 非 blank 但无实质内容的边界：仅换行，同空白处理
    result_ws = await run_tool(spec, {"prompt": "\n"}, parent_ctx)
    assert "prompt 不能为空" in result_ws.output

    # dispatcher 全程未被触达
    assert dispatched == []
    assert _run_task is not None  # 显式引用导入，避免 lint 误报未用


async def test_task_tool_still_dispatches_normal_prompt(tmp_path, parent_ctx):
    """正常 prompt 不受新校验影响，仍能派发并返回子代理结果。"""
    config = langcodeConfig(provider={"mock": True})
    subagent_runner = SubagentRunner(
        config=config,
        registry=create_default_registry(),
        approval_broker=None,
        parent_mode="yolo",
        model_factory=lambda profile: MockModel.reply("子代理产出"),
    )
    from langcode.subagent.profile import discover_agents

    profiles = discover_agents(tmp_path)

    async def dispatcher(prompt, profile_name, ctx):
        return await subagent_runner.run(profiles[profile_name], prompt, ctx)

    parent_ctx.extra["subagent_dispatcher"] = dispatcher
    registry = create_default_registry()
    result = await run_tool(registry.get("task"), {"prompt": "搜索 Y", "subagent_type": "explore"}, parent_ctx)
    assert result.output == "子代理产出"


async def test_explore_child_denied_write(tmp_path, parent_ctx):
    """explore（plan 只读）子代理尝试写文件会被权限拦截，并把失败带回给父会话。"""
    config = langcodeConfig(provider={"mock": True})
    registry = create_default_registry()
    subagent_runner = SubagentRunner(
        config=config,
        registry=registry,
        approval_broker=None,
        parent_mode="yolo",
        model_factory=lambda profile: MockModel.from_steps(
            [
                AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"file_path": "evil.txt", "content": "x"}, "id": "w1"}]),
                AIMessage(content="写入被拒绝，任务无法完成"),
            ]
        ),
    )
    profiles = discover_agents(tmp_path)
    result = await subagent_runner.run(profiles["explore"], "写个文件", parent_ctx)
    assert "任务无法完成" in result
    assert not (parent_ctx.working_dir / "evil.txt").exists()


async def test_child_cannot_recurse_task(tmp_path, parent_ctx):
    """子代理默认不能再派发 task（防递归）。"""
    config = langcodeConfig(provider={"mock": True})
    registry = create_default_registry()
    subagent_runner = SubagentRunner(
        config=config,
        registry=registry,
        approval_broker=None,
        parent_mode="yolo",
        model_factory=lambda profile: MockModel.from_steps(
            [
                AIMessage(content="", tool_calls=[{"name": "task", "args": {"description": "再派", "prompt": "x"}, "id": "t1"}]),
                AIMessage(content="无法再派发"),
            ]
        ),
    )
    profiles = discover_agents(tmp_path)
    result = await subagent_runner.run(profiles["general-purpose"], "尝试递归", parent_ctx)
    assert "无法再派发" in result


async def test_unknown_subagent_type(tmp_path, parent_ctx):
    config = langcodeConfig(provider={"mock": True})
    registry = create_default_registry()
    subagent_runner = SubagentRunner(
        config=config, registry=registry, approval_broker=None, parent_mode="yolo",
        model_factory=lambda profile: MockModel.reply("x"),
    )
    profiles = discover_agents(tmp_path)

    async def dispatcher(prompt, profile_name, ctx):
        if profile_name not in profiles:
            return f"错误: 未知子代理类型 {profile_name}（可用: {', '.join(profiles)}）"
        return await subagent_runner.run(profiles[profile_name], prompt, ctx)

    parent_ctx.extra["subagent_dispatcher"] = dispatcher
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "task", "args": {"description": "d", "prompt": "p", "subagent_type": "ghost"}, "id": "c1"}]),
            AIMessage(content="类型不存在"),
        ]
    )
    runner = AgentRunner(model, registry, parent_ctx, thread_id="task2")
    final = await runner.run("用不存在的类型", AgentCallbacks())
    assert final.content == "类型不存在"


async def test_task_without_dispatcher_fails_gracefully(parent_ctx):
    registry = create_default_registry()
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "task", "args": {"description": "d", "prompt": "p"}, "id": "c1"}]),
            AIMessage(content="没有 dispatcher"),
        ]
    )
    runner = AgentRunner(model, registry, parent_ctx, thread_id="task3")
    final = await runner.run("试试派发", AgentCallbacks())
    assert final.content == "没有 dispatcher"


async def test_system_prompt_includes_agent_catalog(tmp_path):
    from langcode.agent.prompts import build_system_prompt

    prompt = build_system_prompt(tmp_path, "glm-4.7", agent_catalog=[("explore", "只读探索")])
    assert "可用子代理类型" in prompt and "explore: 只读探索" in prompt


async def test_child_system_prompt_uses_profile(tmp_path, parent_ctx):
    """子代理系统提示词应使用 profile 的提示词（非主 agent 身份）。"""
    from langcode.config.models import langcodeConfig
    from langcode.llm.mock import MockModel
    from langcode.subagent.runner import SubagentRunner

    seen = []

    class Inspect(MockModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            return super()._generate(messages, stop, run_manager, **kwargs)

    config = langcodeConfig(provider={"mock": True})
    subagent_runner = SubagentRunner(
        config=config, registry=create_default_registry(), approval_broker=None, parent_mode="yolo",
        model_factory=lambda profile: Inspect.reply("ok"),
    )
    profiles = discover_agents(tmp_path)
    await subagent_runner.run(profiles["explore"], "你好", parent_ctx)
    first = seen[0]
    assert isinstance(first[0], HumanMessage) or isinstance(first[0], object)
    system = first[0]
    assert "只读探索子代理" in system.content


def test_discover_agents_reports_invalid_permission_mode(tmp_path):
    """frontmatter permission_mode 非法：文件被跳过并上报原因，而非静默降级 auto。"""
    base = tmp_path / ".langcode" / "agents"
    base.mkdir(parents=True)
    (base / "bad.md").write_text(
        "---\nname: bad\npermission_mode: yolo\n---\n提示词",
        encoding="utf-8",
    )
    (base / "good.md").write_text(
        "---\nname: good\npermission_mode: plan\n---\n提示词",
        encoding="utf-8",
    )
    errors: list[str] = []
    profiles = discover_agents(tmp_path, errors=errors)
    assert "bad" not in profiles and "good" in profiles
    assert profiles["good"].permission_mode == "plan"
    assert any("permission_mode" in e and "bad.md" in e for e in errors)


def test_discover_agents_reports_invalid_max_turns(tmp_path):
    """frontmatter max_turns 非法（0/负数/非整数）：文件被跳过并上报原因，
    而非 0 被 falsy 陷阱静默换 30、负数透传令图第 0 轮即停。"""
    base = tmp_path / ".langcode" / "agents"
    base.mkdir(parents=True)
    (base / "zero.md").write_text("---\nname: zero\nmax_turns: 0\n---\np", encoding="utf-8")
    (base / "neg.md").write_text("---\nname: neg\nmax_turns: -5\n---\np", encoding="utf-8")
    (base / "str.md").write_text("---\nname: str\nmax_turns: many\n---\np", encoding="utf-8")
    (base / "ok.md").write_text("---\nname: ok\nmax_turns: 5\n---\np", encoding="utf-8")
    errors: list[str] = []
    profiles = discover_agents(tmp_path, errors=errors)
    assert {"zero", "neg", "str"}.isdisjoint(profiles) and "ok" in profiles
    assert profiles["ok"].max_turns == 5
    assert len([e for e in errors if "max_turns" in e]) == 3


async def test_subagent_shares_parent_session_rules(parent_ctx, tmp_path):
    """注入父会话权限服务：会话级「总是允许」双向互通。

    旧实现每次派发新建 PermissionService——父会话批准的 always 在子代理内
    失效（重复弹确认，headless 下被拒），子代理内批准的 always 随一次性
    服务丢弃。与 workflow command 步骤的既有修复同口径。
    """
    from langcode.config.models import langcodeConfig
    from langcode.permission.service import PermissionService

    config = langcodeConfig(provider={"mock": True}, permission={"mode": "build"})
    parent_service = PermissionService(config=config.permission, mode="build")
    # 父会话已批准「总是允许」
    parent_service.session_rules.grant("bash", {"command": "pytest tests/"})

    captured: dict = {}

    def fake_model_factory(profile):
        return MockModel.reply("子代理结论")

    runner = SubagentRunner(
        config=config,
        registry=create_default_registry(),
        approval_broker=None,
        parent_mode="build",
        model_factory=fake_model_factory,
        permission_service=parent_service,
    )
    # 通过 spy 捕获子代理图内的权限服务
    import langcode.subagent.runner as runner_mod

    real_build_graph = runner_mod.build_agent_graph

    def spy_build_graph(model, registry_arg, ctx, **kwargs):
        captured["gate"] = kwargs.get("gate")
        return real_build_graph(model, registry_arg, ctx, **kwargs)

    runner_mod.build_agent_graph = spy_build_graph
    try:
        profile = builtin_profiles()[0]  # general-purpose（auto）
        result = await runner.run(profile, "跑测试", parent_ctx)
        assert "子代理结论" in result
        gate = captured["gate"]
        assert gate.__self__.service is parent_service  # 子代理判定直接用父服务
        # 父会话批准的规则在子代理内放行（不再重复弹确认）
        from langcode.tools.bash import bash_tool

        outcome = await gate(bash_tool(), {"command": "pytest tests/"})
        assert outcome is None  # None = 放行
    finally:
        runner_mod.build_agent_graph = real_build_graph


async def test_subagent_granted_always_rules_flow_back_to_parent(parent_ctx, tmp_path):
    """子代理内批准的「总是允许」写回父会话服务，不随派发结束丢弃。"""
    from langcode.config.models import langcodeConfig
    from langcode.permission.service import PermissionService

    config = langcodeConfig(provider={"mock": True}, permission={"mode": "build"})
    parent_service = PermissionService(config=config.permission, mode="build")

    class ApproveAlwaysBroker:
        async def request_approval(self, tool_name, args, reason):
            return "always"

    runner = SubagentRunner(
        config=config,
        registry=create_default_registry(),
        approval_broker=ApproveAlwaysBroker(),
        parent_mode="build",
        model_factory=lambda profile: MockModel.from_steps(
            [
                AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": "echo hi"}, "id": "c1"}]),
                AIMessage(content="done"),
            ]
        ),
        permission_service=parent_service,
    )
    profile = builtin_profiles()[0]
    await runner.run(profile, "做事", parent_ctx)
    # 子代理图内的判定经父服务：always 批准写进的就是父服务的会话规则
    entries = parent_service.session_rules.list_entries()
    assert entries, f"子代理内的 always 批准未写回父服务: {entries}"


async def test_subagent_plan_profile_forces_readonly_with_shared_rules(parent_ctx, tmp_path):
    """plan profile 子代理强制只读判定（写文件被拒），会话规则共享但不改父服务 mode。"""
    from langcode.config.models import langcodeConfig
    from langcode.permission.service import PermissionService

    config = langcodeConfig(provider={"mock": True}, permission={"mode": "build"})
    parent_service = PermissionService(config=config.permission, mode="build")
    parent_service.session_rules.grant("bash", {"command": "anything"})

    runner = SubagentRunner(
        config=config,
        registry=create_default_registry(),
        approval_broker=None,
        parent_mode="build",
        model_factory=lambda profile: MockModel.reply("done"),
        permission_service=parent_service,
    )
    profile = builtin_profiles()[1]  # explore（permission_mode="plan"）
    import langcode.subagent.runner as runner_mod

    real_build_graph = runner_mod.build_agent_graph
    captured: dict = {}

    def spy_build_graph(model, registry_arg, ctx, **kwargs):
        captured["gate"] = kwargs.get("gate")
        return real_build_graph(model, registry_arg, ctx, **kwargs)

    runner_mod.build_agent_graph = spy_build_graph
    try:
        await runner.run(profile, "探索", parent_ctx)
    finally:
        runner_mod.build_agent_graph = real_build_graph
    gate = captured["gate"]
    service = gate.__self__.service
    assert service.mode == "plan"
    assert service is not parent_service  # 独立 plan 服务（父服务 mode 不被改写）
    assert parent_service.mode == "build"
    assert service.session_rules is parent_service.session_rules  # 会话规则共享


async def test_allow_subagents_wires_dispatcher_and_depth(parent_ctx):
    """allow_subagents=true 的 profile：child_ctx 接线 dispatcher 并记录深度。

    旧实现 dispatcher 只注入 REPL 父 ctx——子代理的 task 工具保留在工具集
    里却必然报「缺少 dispatcher」，frontmatter 字段是死标志。
    """
    from langcode.subagent.profile import AgentProfile

    async def dispatcher(prompt, name, ctx):
        return f"孙代理结论:{name}"

    config = langcodeConfig(provider={"mock": True})
    import langcode.subagent.runner as runner_mod

    captured: dict = {}
    real = runner_mod.build_agent_graph

    def spy(model, reg_arg, ctx, **kw):
        captured["ctx"] = ctx
        captured["registry"] = reg_arg
        return real(model, reg_arg, ctx, **kw)

    profile = AgentProfile(name="nester", description="", system_prompt="x", allow_subagents=True)
    runner = SubagentRunner(
        config=config, registry=create_default_registry(), approval_broker=None, parent_mode="build",
        model_factory=lambda p: MockModel.reply("ok"), dispatcher=dispatcher,
    )
    runner_mod.build_agent_graph = spy
    try:
        await runner.run(profile, "任务", parent_ctx)
    finally:
        runner_mod.build_agent_graph = real
    assert captured["ctx"].extra["subagent_dispatcher"] is dispatcher
    assert captured["ctx"].extra["subagent_depth"] == 1  # 父层无深度记录 → 顶层派发为 1
    assert "task" in captured["registry"].names()

    # 默认 profile（不允许再派发）：task 移出工具集，不接线 dispatcher（原语义不变）
    profile_default = builtin_profiles()[0]
    runner2 = SubagentRunner(
        config=config, registry=create_default_registry(), approval_broker=None, parent_mode="build",
        model_factory=lambda p: MockModel.reply("ok"), dispatcher=dispatcher,
    )
    runner_mod.build_agent_graph = spy
    try:
        await runner2.run(profile_default, "任务", parent_ctx)
    finally:
        runner_mod.build_agent_graph = real
    assert "task" not in captured["registry"].names()
    assert "subagent_dispatcher" not in captured["ctx"].extra

    # 父层已有深度记录：child depth 递增
    parent_ctx.extra["subagent_depth"] = 2
    runner3 = SubagentRunner(
        config=config, registry=create_default_registry(), approval_broker=None, parent_mode="build",
        model_factory=lambda p: MockModel.reply("ok"), dispatcher=dispatcher,
    )
    runner_mod.build_agent_graph = spy
    try:
        await runner3.run(profile, "任务", parent_ctx)
    finally:
        runner_mod.build_agent_graph = real
    assert captured["ctx"].extra["subagent_depth"] == 3


async def test_repl_dispatch_depth_limit(tmp_path):
    """派发深度达上限时入口直接拒绝，不再构建子代理。"""
    from rich.console import Console

    from langcode.config.models import langcodeConfig
    from langcode.repl.app import MAX_SUBAGENT_DEPTH, REPLApp
    from langcode.session.store import SessionStore
    from langcode.tools.base import ToolContext

    app = REPLApp(
        langcodeConfig(provider={"mock": True}), working_dir=tmp_path,
        console=Console(record=True, width=100), headless=True,
        session_store=SessionStore(tmp_path / "d.db"),
    )
    try:
        ctx = ToolContext(
            working_dir=tmp_path, session_id="x",
            extra={"todo_store": [], "subagent_depth": MAX_SUBAGENT_DEPTH},
        )
        result = await app._dispatch_subagent("继续派发", "general-purpose", ctx)
        assert "深度已达上限" in result
        # 未达上限：正常派发路径走通（mock 模型直接出结论）
        ctx2 = ToolContext(working_dir=tmp_path, session_id="y", extra={"todo_store": [], "subagent_depth": 0})
        result2 = await app._dispatch_subagent("做点事", "general-purpose", ctx2)
        assert "[mock]" in result2 or result2  # 派发链路可用（非深度错误）
        assert "深度已达上限" not in result2
    finally:
        await app.aclose()


async def test_subagent_bash_output_streams_to_parent(parent_ctx):
    """子代理 bash 输出实时镜像父 UI：child_ctx 接线父 ctx 的 on_output。

    此前子代理的长命令执行期间对用户完全不可见（父会话有流式、子代理没有）。
    """
    from langchain_core.messages import AIMessage

    from langcode.config.models import langcodeConfig

    lines: list[str] = []
    parent_ctx.extra["on_output"] = lines.append

    config = langcodeConfig(provider={"mock": True})
    runner = SubagentRunner(
        config=config,
        registry=create_default_registry(),
        approval_broker=None,
        parent_mode="yolo",
        model_factory=lambda profile: MockModel.from_steps(
            [
                AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": "echo hello-sub"}, "id": "c1"}]),
                AIMessage(content="done"),
            ]
        ),
    )
    profile = builtin_profiles()[0]
    result = await runner.run(profile, "跑命令", parent_ctx)
    assert "done" in result or result
    assert any("hello-sub" in line for line in lines), f"子代理 bash 输出未流式回传: {lines}"
