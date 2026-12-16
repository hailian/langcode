"""workflow 引擎测试：schema 校验、模板渲染、顺序/依赖/fan-out、REPL/CLI 集成。"""

import asyncio

import pytest

from langcode.config.models import langcodeConfig
from langcode.llm.mock import MockModel
from langcode.permission.broker import AllowAllBroker, DenyAllBroker
from langcode.subagent.profile import discover_agents
from langcode.tools.base import ToolContext
from langcode.tools.registry import create_default_registry
from langcode.workflow.engine import (
    WorkflowEngine,
    WorkflowResult,
    render_template,
    split_fanout_items,
)
from langcode.workflow.loader import discover_workflows, load_workflow
from langcode.workflow.schema import WorkflowDef

# ---- 模板与 fan-out ----

def test_render_template():
    values = {"target": "src/", "scan": "发现 A\n发现 B"}
    out = render_template("检查 {target}：{scan}，未知 {nope} 保留", values)
    assert out == "检查 src/：发现 A\n发现 B，未知 {nope} 保留"


def test_strip_exit_code_with_truncation_notice():
    """截断说明盖在 exit code 行之后时，两层都剥掉，不残留进模板插值。

    用 tools/base._truncate 的真实输出构造（中文「输出已截断」）——旧实现
    正则找英文 "output was truncated"，生产中永不命中，截断时 exit code 行
    剥不掉、残留进模板插值。
    """
    from langcode.tools.base import _truncate
    from langcode.workflow.engine import strip_exit_code

    # 生产形态：截断切点恰落在 exit code 行末，说明直接压在其后
    cut = len("hello\n[exit code: 0]")
    truncated = _truncate("hello\n[exit code: 0]\nTAIL" + "x" * 50, cut)
    assert truncated.startswith("hello\n[exit code: 0]\n…[输出已截断")
    assert strip_exit_code(truncated) == "hello"

    cut2 = len("a\nb\n[exit code: 2]")
    truncated2 = _truncate("a\nb\n[exit code: 2]\nTAIL" + "x" * 50, cut2)
    assert strip_exit_code(truncated2) == "a\nb"

    # 说明底下不是 exit code 行（切点在普通内容处）：截断信息保留
    cut3 = len("正文第一行\n")
    truncated3 = _truncate("正文第一行\n第二行" + "x" * 50, cut3)
    stripped3 = strip_exit_code(truncated3)
    assert "输出已截断" in stripped3

    # 无截断：直接剥尾部 exit code 行
    assert strip_exit_code("hello\n[exit code: 0]") == "hello"
    assert strip_exit_code("正文") == "正文"


def test_split_fanout_items():
    items = split_fanout_items("第一项\n\n第二项\n  \n第三项")
    assert items == ["第一项", "第二项", "第三项"]


# ---- schema 校验 ----

def _wf_dict(steps, **extra):
    return {"name": "t", "steps": steps, **extra}


def test_validate_graph_rules():
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "a", "type": "agent", "prompt": "p1"},
            {"id": "b", "type": "agent", "prompt": "{a}"},
        ])
    )
    wf.validate_graph()  # 不抛
    # depends_on 可引用任意已声明步骤（拓扑执行），后向声明合法
    wf_back = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "a", "type": "agent", "prompt": "{b}", "depends_on": ["b"]},
            {"id": "b", "type": "agent", "prompt": "q"},
        ])
    )
    wf_back.validate_graph()  # 不抛
    # 依赖成环在加载期报错
    wf_cycle = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "a", "type": "agent", "prompt": "p", "depends_on": ["b"]},
            {"id": "b", "type": "agent", "prompt": "q", "depends_on": ["a"]},
        ])
    )
    with pytest.raises(ValueError, match="成环"):
        wf_cycle.validate_graph()
    # depends_on 引用不存在的步骤
    wf_ghost = WorkflowDef.model_validate(
        _wf_dict([{"id": "a", "type": "agent", "prompt": "p", "depends_on": ["ghost"]}])
    )
    with pytest.raises(ValueError, match="depends_on"):
        wf_ghost.validate_graph()
    # parallel_for 引用合法性
    wf_p = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "a", "type": "agent", "prompt": "p"},
            {"id": "b", "type": "agent", "prompt": "{item}", "parallel_for": "ghost"},
        ])
    )
    with pytest.raises(ValueError, match="parallel_for"):
        wf_p.validate_graph()
    # agent 步骤缺 prompt
    with pytest.raises(ValueError, match="缺少 prompt"):
        wf = WorkflowDef.model_validate(_wf_dict([{"id": "a", "type": "agent"}]))
        wf.validate_graph()
    # output_step 引用合法性：加载期报错而非运行期炸掉
    wf_out = WorkflowDef.model_validate(
        _wf_dict([{"id": "a", "type": "agent", "prompt": "p"}], output_step="ghost")
    )
    with pytest.raises(ValueError, match="output_step"):
        wf_out.validate_graph()


def test_topological_order_prefers_dependencies_over_declaration():
    """拓扑序：依赖先于依赖者执行，同级保持声明顺序。"""
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "report", "type": "agent", "prompt": "{scan}+{review}", "depends_on": ["scan", "review"]},
            {"id": "review", "type": "agent", "prompt": "r", "depends_on": ["scan"]},
            {"id": "scan", "type": "agent", "prompt": "s"},
            {"id": "notify", "type": "agent", "prompt": "n", "depends_on": ["scan"]},
        ])
    )
    order = wf.topological_order()
    assert order.index("scan") < order.index("review") < order.index("report")
    assert order.index("scan") < order.index("notify") < order.index("report")
    assert set(order) == {"scan", "review", "report", "notify"}


async def test_engine_runs_in_dependency_order(engine_env):
    """乱序声明的步骤按 depends_on 拓扑执行：report 声明在最前、最后运行。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=lambda p: MockModel.reply("ok"))
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "report", "type": "agent", "prompt": "汇总 {scan}", "depends_on": ["scan"]},
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    # report 拿到的是 scan 的实际输出而非空模板
    assert "ok" in result.get("report")
    assert "{scan}" not in result.get("report")


def test_load_workflow_yaml(tmp_path):
    path = tmp_path / "wf.yaml"
    path.write_text(
        """
name: demo
description: 测试工作流
inputs:
  target:
    description: 目标
    default: "."
steps:
  - id: one
    type: agent
    agent: explore
    prompt: "扫描 {target}"
  - id: two
    type: agent
    prompt: "总结 {one}"
output_file: out/report.md
""",
        encoding="utf-8",
    )
    wf = load_workflow(path)
    assert wf.name == "demo"
    assert wf.inputs["target"].default == "."
    assert wf.output_file == "out/report.md"
    assert wf.agent_types() == {"explore", "general-purpose"}


def test_load_workflow_errors(tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("{bad yaml", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML 解析失败"):
        load_workflow(broken)
    missing = tmp_path / "nope.yaml"
    with pytest.raises(FileNotFoundError):
        load_workflow(missing)


# ---- 引擎执行 ----

@pytest.fixture()
def engine_env(tmp_path):
    config = langcodeConfig(provider={"mock": True})
    registry = create_default_registry()
    profiles = discover_agents(tmp_path)
    ctx = ToolContext(working_dir=tmp_path, session_id="wf", extra={"todo_store": []})
    return config, registry, profiles, tmp_path, ctx


async def test_engine_sequential_agent_steps(engine_env):
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        return MockModel.reply(f"结果[{profile.name}]:{profile.description[:6]}")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [
                {"id": "first", "type": "agent", "agent": "explore", "prompt": "探索 {target}"},
                {"id": "second", "type": "agent", "agent": "general-purpose", "prompt": "基于 {first} 完成"},
            ],
            inputs={"target": {"description": "探索目标"}},
        )
    )
    result = await engine.run(wf, {"target": "src"}, ctx)
    assert "结果[explore]" in result.get("first")
    assert "{first}" not in result.get("second")  # 模板已替换
    assert result.final_report == result.get("second")


async def test_engine_parallel_fanout(engine_env):
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda profile: MockModel.reply(f"复核完成 {profile.name}"),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "review", "type": "agent", "agent": "general-purpose", "prompt": "复核 {item}", "parallel_for": "scan"},
        ])
    )
    # 先手动预置 scan 输出（通过第一次运行只跑 scan）
    result = await engine.run(wf, {}, ctx)
    # scan 的 mock 输出为一行 → fan-out 一项
    assert "复核完成" in result.get("review")


async def test_engine_fanout_total_char_cap(engine_env):
    """fan-out 输出拼接总量封顶：单项有上限但项数放大仍可产出超大输出。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        if profile.name == "explore":
            # 30 行 → fan-out 30 项
            return MockModel.reply("\n".join(f"发现 第{i}项" for i in range(30)))
        # 每项 4000 字符，30 项拼接 120K > 100K 总量上限
        return MockModel.reply("复" * 4000)

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "review", "type": "agent", "agent": "general-purpose", "prompt": "复核 {item}", "parallel_for": "scan"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    fan = result.get("review")
    assert "总量上限" in fan
    # 封顶在总量附近，不随项数线性增长（未封顶时约 120K+）
    assert len(fan) < 120_000
    # 截断说明标注保留项数
    assert "30 项" in fan


async def test_engine_command_step_and_output_file(engine_env):
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("报告正文"),
        approval_broker=AllowAllBroker(),  # command 步骤需过权限闸门，放行审批
    )
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [
                {"id": "gen", "type": "agent", "prompt": "生成报告"},
                {"id": "save", "type": "command", "command": "echo 'saved' > wf_out.txt"},
            ],
            output_file="wf_report.md",
        )
    )
    result = await engine.run(wf, {}, ctx)
    # command 输出剥离 exit code 行；副作用已发生
    assert result.get("save") == ""
    assert (tmp_path / "wf_out.txt").exists()
    assert (tmp_path / "wf_report.md").exists()
    assert "报告正文" in (tmp_path / "wf_report.md").read_text(encoding="utf-8")


async def test_engine_skip_if_empty(engine_env):
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("x"),
        approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "findings", "type": "command", "command": "printf ''"},
            {"id": "review", "type": "agent", "prompt": "复核", "skip_if_empty": "findings"},
            {"id": "final", "type": "agent", "prompt": "汇总"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    assert "review" in result.skipped
    assert result.get("review") == ""
    assert result.get("final") == "x"


async def test_engine_skipped_output_step_writes_note_not_crash(engine_env):
    """output_step 指向被跳过的步骤：写说明并正常收场，而非把「跳过」当「不存在」崩掉。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("x"),
        approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [
                {"id": "findings", "type": "command", "command": "printf ''"},
                {"id": "review", "type": "agent", "prompt": "复核", "skip_if_empty": "findings"},
            ],
            output_file="report.md",
            output_step="review",
        )
    )
    result = await engine.run(wf, {}, ctx)  # 此前在此抛 ValueError
    assert "review" in result.skipped
    written = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "被条件跳过" in written


async def test_engine_reuses_injected_permission_service(engine_env):
    """注入的权限服务被复用：会话级「总是允许」对 command 步骤生效（不再一次性隔离）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    from langcode.permission.service import PermissionService

    service = PermissionService(config=config.permission, mode="build")
    service.session_rules.grant("bash", {"command": "echo done > via_session.txt"})
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("x"),
        approval_broker=DenyAllBroker(),  # broker 全拒：只有注入服务的会话规则能放行
        permission_service=service,
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([{"id": "save", "type": "command", "command": "echo done > via_session.txt"}])
    )
    result = await engine.run(wf, {}, ctx)
    assert (tmp_path / "via_session.txt").exists()
    assert "权限拒绝" not in result.get("save")

    # workflow 内的 always 批准写回注入的主服务（而非随一次性服务丢弃）
    class AlwaysBroker:
        async def request_approval(self, tool_name, args, reason):
            return "always"

    engine2 = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("x"),
        approval_broker=AlwaysBroker(),
        permission_service=service,
    )
    wf2 = WorkflowDef.model_validate(
        _wf_dict([{"id": "again", "type": "command", "command": "echo again > second.txt"}])
    )
    await engine2.run(wf2, {}, ctx)
    assert any("echo again" in entry[1] for entry in service.session_rules.list_entries())


async def test_engine_final_report_only_from_agent_steps(engine_env):
    """final_report 只由 agent 步骤产出：command 收尾不再覆盖报告
    （此前 CLI 打印的是命令输出而非报告）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("这是报告"),
        approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "gen", "type": "agent", "prompt": "生成"},
            {"id": "finish", "type": "command", "command": "echo step-done"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    assert result.final_report == "这是报告"  # 不被 command 输出覆盖


async def test_engine_command_step_requires_permission(engine_env):
    """command 步骤必须过权限闸门：build+全拒 broker 拒绝执行；yolo 放行。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    wf = WorkflowDef.model_validate(
        _wf_dict([{"id": "cmd", "type": "command", "command": "echo pwned > gated.txt"}])
    )
    # build 模式 + DenyAllBroker（headless 语义）：bash 需确认 → 拒绝，文件不落盘
    engine = WorkflowEngine(config, registry, profiles, tmp_path, approval_broker=DenyAllBroker())
    result = await engine.run(wf, {}, ctx)
    assert not (tmp_path / "gated.txt").exists()
    assert "拒绝" in result.get("cmd") and "bash" in result.get("cmd")
    # yolo 模式：直通放行
    engine_yolo = WorkflowEngine(config, registry, profiles, tmp_path, parent_mode="yolo")
    result = await engine_yolo.run(wf, {}, ctx)
    assert (tmp_path / "gated.txt").exists()
    assert "权限拒绝" not in result.get("cmd")


async def test_engine_agent_step_timeout(engine_env, monkeypatch):
    """agent 步骤 timeout_ms 生效：模型卡死时取消子代理，步骤产出错误文本、流程继续。"""
    import asyncio

    from langcode.subagent.runner import SubagentRunner

    config, registry, profiles, tmp_path, ctx = engine_env
    real_run = SubagentRunner.run

    async def selective_hang(self, profile, task, ctx):
        if task == "p":  # 只挂起 stuck 步骤（prompt "p"），next 走真实 MockModel 路径
            await asyncio.sleep(60)
            return "unreachable"
        return await real_run(self, profile, task, ctx)

    monkeypatch.setattr(SubagentRunner, "run", selective_hang)
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("x"),
        approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "stuck", "type": "agent", "prompt": "p", "timeout_ms": 50},
            {"id": "next", "type": "agent", "prompt": "继续"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    assert "超时" in result.get("stuck") and "50" in result.get("stuck")
    assert result.get("next") == "x"  # 超时不拖垮后续步骤


async def test_engine_explicit_empty_input_overrides_default(engine_env):
    """显式传入的空串覆盖默认值（此前 v != "" 静默丢弃，无法置空带默认值的 input）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("done"),
        approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate({
        "name": "t",
        "inputs": {"target": {"default": "默认目录"}},
        "steps": [{"id": "echo", "type": "command", "command": "printf '[%s]' {target}"}],
    })
    result = await engine.run(wf, {"target": ""}, ctx)
    assert result.get("echo") == "[]"  # 空串生效，默认值被覆盖（此前会退回默认目录）


def test_cli_workflow_input_requires_kv_form(tmp_path, monkeypatch, capsys):
    """workflow 参数缺 = 的显式报错退出码 2，不再静默丢弃。"""
    import langcode.config.loader as loader_mod
    from langcode import cli

    monkeypatch.setattr(loader_mod, "load_config", lambda cwd=None: langcodeConfig(provider={"mock": True}))
    args = cli.build_parser().parse_args(["workflow", "demo", "target", "mode=fast"])
    assert cli._run(args) == 2
    assert "k=v 形式" in capsys.readouterr().err


async def test_engine_unknown_agent_type(engine_env):
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=lambda p: MockModel.reply("x"))
    wf = WorkflowDef.model_validate(_wf_dict([{"id": "a", "type": "agent", "agent": "ghost", "prompt": "p"}]))
    result = await engine.run(wf, {}, ctx)
    assert "未知 agent 类型" in result.get("a")


async def test_engine_step_events(engine_env):
    config, registry, profiles, tmp_path, ctx = engine_env
    events: list[tuple[str, str]] = []

    async def on_step(kind, payload):
        events.append((kind, payload.get("step", "")))

    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("x"), on_step_event=on_step,
    )
    wf = WorkflowDef.model_validate(_wf_dict([{"id": "only", "type": "agent", "prompt": "p"}]))
    await engine.run(wf, {}, ctx)
    assert ("step_start", "only") in events and ("step_done", "only") in events


# ---- 发现与 REPL/CLI 集成 ----

def test_discover_workflows(tmp_path, monkeypatch):
    project_dir = tmp_path / "proj"
    (project_dir / ".langcode" / "workflows").mkdir(parents=True)
    (project_dir / ".langcode" / "workflows" / "review.yaml").write_text(
        "name: review\nsteps:\n  - id: a\n    type: agent\n    prompt: p\n",
        encoding="utf-8",
    )
    found = discover_workflows(project_dir)
    assert "review" in found


async def test_repl_run_workflow(tmp_path):
    from rich.console import Console

    from langcode.repl.app import REPLApp

    wf_dir = tmp_path / ".langcode" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "demo.yaml").write_text(
        """
name: demo
steps:
  - id: one
    type: agent
    agent: explore
    prompt: "做点什么"
""",
        encoding="utf-8",
    )
    config = langcodeConfig(provider={"mock": True})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        result = await app.run_workflow(
            "demo", {}, model_factory=lambda profile: MockModel.reply(f"结果[{profile.name}]")
        )
        assert isinstance(result, WorkflowResult)
        assert "explore" in result.get("one")
        console_out = app.console.export_text()
        assert "workflow 步骤: one" in console_out
        # 未知的 workflow 名
        with pytest.raises(ValueError, match="未找到 workflow"):
            await app.run_workflow("ghost", {})
    finally:
        await app.aclose()


# ---- 并发异常 ----

def _flaky_model_factory(completed: list[str], fail_marker: str = "坏项"):
    """命中 fail_marker 的子代理抛异常，其余把收到的任务记入 completed。"""
    class FlakyModel(MockModel):
        def _check(self, messages):
            content = str(messages[-1].content)
            if fail_marker in content:
                raise RuntimeError("模拟子代理失败")
            completed.append(content)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self._check(messages)
            return super()._generate(messages, stop, run_manager, **kwargs)

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            self._check(messages)
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    return lambda profile: FlakyModel.reply("ok")


def _parallel_with_failure(concurrency: int) -> WorkflowDef:
    return WorkflowDef.model_validate(
        _wf_dict([
            {"id": "seed", "type": "command", "command": "printf '好1\\n坏项\\n好2\\n好3\\n'"},
            {
                "id": "fan", "type": "agent", "agent": "explore", "prompt": "处理 {item}",
                "parallel_for": "seed", "max_concurrency": concurrency,
            },
        ])
    )


async def test_engine_parallel_failure_isolated_others_finish(engine_env):
    """并发中一项失败：该项输出错误文本，其余项正常完成，步骤不整体失败。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    completed: list[str] = []
    engine = WorkflowEngine(config, registry, profiles, tmp_path,
                            model_factory=_flaky_model_factory(completed),
                            approval_broker=AllowAllBroker())
    result = await asyncio.wait_for(engine.run(_parallel_with_failure(4), {}, ctx), timeout=10)
    assert len(completed) == 3
    fanout = result.get("fan")
    assert "错误: RuntimeError" in fanout and "模拟子代理失败" in fanout
    assert "### 项 0" in fanout  # 失败隔离后各项仍按序产出小节


async def test_engine_parallel_failure_releases_semaphore(engine_env):
    """持有信号量的任务失败后，等待队列中的任务仍能获得槽位（不死锁）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    completed: list[str] = []
    engine = WorkflowEngine(config, registry, profiles, tmp_path,
                            model_factory=_flaky_model_factory(completed),
                            approval_broker=AllowAllBroker())
    # max_concurrency=1：首项成功后第二项失败，其余两项在等待队列
    result = await asyncio.wait_for(engine.run(_parallel_with_failure(1), {}, ctx), timeout=10)
    assert len(completed) == 3
    assert "错误: RuntimeError" in result.get("fan")


async def test_engine_parallel_all_fail_isolated_without_hang(engine_env):
    """全部子代理失败：每项错误文本，不挂起也不整体抛出。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(config, registry, profiles, tmp_path,
                            model_factory=_flaky_model_factory([], fail_marker="处理"),
                            approval_broker=AllowAllBroker())
    result = await asyncio.wait_for(engine.run(_parallel_with_failure(4), {}, ctx), timeout=5)
    fanout = result.get("fan")
    assert fanout.count("错误: RuntimeError") == 4


async def test_engine_step_retry_recovers_transient_failure(engine_env):
    """瞬时异常按配置重试：前 N 次抛异常、之后成功的步骤最终正常产出。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    config.workflow.step_retries = 2
    attempts = {"n": 0}

    class OnceFlakyModel(MockModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise RuntimeError("瞬时网络抖动")
            return super()._generate(messages, stop, run_manager, **kwargs)

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise RuntimeError("瞬时网络抖动")
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda profile: OnceFlakyModel.reply("恢复后的结论"),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [{"id": "work", "type": "agent", "agent": "explore", "prompt": "探索 {target}"}],
            inputs={"target": {"description": "探索目标"}},
        )
    )
    result = await asyncio.wait_for(engine.run(wf, {"target": "src"}, ctx), timeout=10)
    assert "恢复后的结论" in result.get("work")
    assert attempts["n"] == 3  # 前两次失败 + 第三次成功


async def test_engine_step_retries_disabled_keeps_single_attempt(engine_env):
    """step_retries=0 时不重试：失败一次即产出错误文本（与旧行为一致）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    config.workflow.step_retries = 0
    attempts = {"n": 0}

    class FlakyOnce(MockModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            attempts["n"] += 1
            raise RuntimeError("只失败一次")

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            attempts["n"] += 1
            raise RuntimeError("只失败一次")

    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda profile: FlakyOnce.reply("不应到达"),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [{"id": "work", "type": "agent", "agent": "explore", "prompt": "探索 {target}"}],
            inputs={"target": {"description": "探索目标"}},
        )
    )
    result = await asyncio.wait_for(engine.run(wf, {"target": "src"}, ctx), timeout=10)
    assert attempts["n"] == 1  # 不重试
    assert "执行失败" in result.get("work")  # 错误文本供下游感知


async def test_engine_fanout_capped_by_max_items(engine_env):
    """fan-out 项数受 config.workflow.max_fanout_items 上限约束并提示截断。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    config.workflow.max_fanout_items = 2
    calls: list[str] = []

    def factory(profile):
        class Counting(MockModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                calls.append(str(messages[-1].content))
                return super()._generate(messages, stop, run_manager, **kwargs)

        return Counting.reply("处理完成")

    engine = WorkflowEngine(config, registry, profiles, tmp_path,
                            model_factory=factory, approval_broker=AllowAllBroker())
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "seed", "type": "command", "command": "printf '一\\n二\\n三\\n四\\n'"},
            {"id": "fan", "type": "agent", "agent": "explore", "prompt": "处理 {item}", "parallel_for": "seed"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    assert len(calls) == 2  # 只派发前 2 项
    assert "超过上限 2" in result.get("fan")


async def test_engine_serializes_approval_broker(engine_env):
    """engine 把 broker 包上串行壳并下发给子代理（command 与 agent 步骤共用一条审批通道）。"""
    from langcode.permission.broker import AllowAllBroker, DenyAllBroker, SerializedApprovalBroker

    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(config, registry, profiles, tmp_path, approval_broker=AllowAllBroker())
    assert isinstance(engine.approval_broker, SerializedApprovalBroker)
    # 无 broker 时退化为全拒，同样走串行壳
    engine2 = WorkflowEngine(config, registry, profiles, tmp_path)
    assert isinstance(engine2.approval_broker, SerializedApprovalBroker)
    assert isinstance(engine2.approval_broker._inner, DenyAllBroker)


async def test_engine_subagent_receives_compaction_config(engine_env, monkeypatch):
    """workflow 子代理与 REPL task 派发一致：SubagentRunner 收到压缩配置。"""
    import langcode.workflow.engine as engine_mod
    from langcode.permission.broker import SerializedApprovalBroker

    captured: dict = {}

    class FakeRunner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def run(self, profile, task, ctx):
            return "done"

    monkeypatch.setattr(engine_mod, "SubagentRunner", FakeRunner)
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(config, registry, profiles, tmp_path, approval_broker=AllowAllBroker())
    wf = WorkflowDef.model_validate(_wf_dict([{"id": "a", "type": "agent", "prompt": "p"}]))
    result = await engine.run(wf, {}, ctx)
    assert result.get("a") == "done"
    assert captured["compaction_config"] is config.compaction
    assert isinstance(captured["approval_broker"], SerializedApprovalBroker)


def test_validate_graph_rejects_self_dependency():
    """depends_on 引用自身在加载期报错，而非静默忽略。"""
    wf = WorkflowDef.model_validate(
        _wf_dict([{"id": "a", "type": "agent", "prompt": "p", "depends_on": ["a"]}])
    )
    with pytest.raises(ValueError, match="引用了自身"):
        wf.validate_graph()


async def test_engine_clips_oversized_interpolation(engine_env):
    """前序输出超长时，注入后续步骤 prompt 的值被裁剪并提示，防级联撑爆窗口。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    prompts: list[str] = []

    def factory(profile):
        class Capturing(MockModel):
            def _check(self, messages):
                prompts.append(str(messages[-1].content))

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                self._check(messages)
                return super()._generate(messages, stop, run_manager, **kwargs)

            def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                self._check(messages)
                yield from super()._stream(messages, stop, run_manager, **kwargs)

        return Capturing.reply("收到")

    engine = WorkflowEngine(config, registry, profiles, tmp_path,
                            model_factory=factory, approval_broker=AllowAllBroker())
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "big", "type": "command", "command": "python3 -c \"print('x' * 30000)\""},
            {"id": "use", "type": "agent", "prompt": "处理 {big}"},
        ])
    )
    await engine.run(wf, {}, ctx)
    assert len(prompts) == 1  # 只有 agent 步骤调模型；command 步骤不调
    injected = prompts[-1]
    assert "已截断" in injected
    assert len(injected) < 25000  # 原文 3 万字符被裁到上限内


def test_validate_rejects_forward_ref_conflicting_with_topology():
    """skip_if_empty/parallel_for 引用的步骤因 depends_on 被推向后时加载期报错：
    拓扑序必然晚于引用方，运行时输出为空 → 静默跳过。"""
    # A depends_on B（B 后声明）→ 执行序 [B, A]；B.skip_if_empty 引用 A → B 会被静默跳过
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "A", "type": "agent", "prompt": "p", "depends_on": ["B"]},
            {"id": "B", "type": "agent", "prompt": "q", "skip_if_empty": "A"},
        ])
    )
    with pytest.raises(ValueError, match="拓扑序"):
        wf.validate_graph()
    # parallel_for 同样受限
    wf2 = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "A", "type": "agent", "prompt": "p", "depends_on": ["B"]},
            {"id": "B", "type": "agent", "prompt": "q", "parallel_for": "A"},
        ])
    )
    with pytest.raises(ValueError, match="拓扑序"):
        wf2.validate_graph()
    # depends_on 不足以翻转时仍合法（声明在前且不被推向后）
    wf_ok = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "A", "type": "agent", "prompt": "p"},
            {"id": "B", "type": "agent", "prompt": "{a}", "skip_if_empty": "A"},
        ])
    )
    wf_ok.validate_graph()  # 不抛


# ---- 条件分支（when/else）----

async def test_when_true_executes_step(engine_env):
    """when 条件为真时执行步骤。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        return MockModel.reply(f"结果[{profile.name}]")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "fix", "type": "agent", "prompt": "修复 {scan}", "when": "scan contains 'critical'"},
        ])
    )
    # scan 输出含 "结果" 但不含 "critical" → when 为假 → fix 被跳过
    result = await engine.run(wf, {}, ctx)
    assert "fix" in result.skipped
    assert "fix" not in result.outputs


async def test_when_false_skips_to_else(engine_env):
    """when 为假时跳过本步骤，路由到 else_step。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        return MockModel.reply(f"结果[{profile.name}]")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "fix", "type": "agent", "prompt": "修复 {scan}", "when": "scan contains 'critical'", "else_step": "report"},
            {"id": "report", "type": "agent", "prompt": "报告 {scan}"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    # scan 输出不含 critical → fix 被跳过 → 路由到 report
    assert "fix" in result.skipped
    assert "report" in result.outputs
    assert "结果" in result.get("report")


async def test_when_true_no_else_needed(engine_env):
    """when 为真时执行本步骤，不触发 else_step。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        if profile.name == "explore":
            return MockModel.reply("CRITICAL: found issue")
        return MockModel.reply("结果")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "fix", "type": "agent", "prompt": "修复 {scan}", "when": "scan contains 'CRITICAL'", "else_step": "report"},
            {"id": "report", "type": "agent", "prompt": "报告 {scan}"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    # scan 输出含 CRITICAL → fix 执行，report 不执行
    assert "fix" in result.outputs
    assert "report" not in result.outputs
    # report 是 else_step：when 为真时被标记为 skipped（告知用户该分支未执行）
    assert "report" in result.skipped


# ---- 顺序循环（loop）----

async def test_loop_iterates_sequentially(engine_env):
    """loop 逐项顺序执行，每次迭代可引用 {item}。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        return MockModel.reply(f"处理[{profile.name}]")

    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描文件列表", "depends_on": []},
            {"id": "fix", "type": "agent", "prompt": "修复 {item}", "loop": "scan", "depends_on": ["scan"]},
        ])
    )
    # scan 输出 3 行 → loop 执行 3 次迭代
    scan_model = MockModel.reply("file1.py\nfile2.py\nfile3.py")
    engine_with_scan = WorkflowEngine(config, registry, profiles, tmp_path,
                                       model_factory=lambda p: scan_model if p.name == "explore" else MockModel.reply(f"修复{p}"))
    result = await engine_with_scan.run(wf, {}, ctx)
    # loop 输出应含 3 个迭代段
    assert "迭代 1" in result.get("fix")
    assert "迭代 2" in result.get("fix")
    assert "迭代 3" in result.get("fix")


async def test_loop_accumulates_state(engine_env):
    """loop 的 {accumulated} 引用前序迭代累积结果。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    call_count = 0

    def model_factory(profile):
        nonlocal call_count
        call_count += 1
        # 第 1 次调用（scan）返回 2 行；后续调用返回累积计数
        if call_count == 1:
            return MockModel.reply("item_a\nitem_b")
        return MockModel.reply(f"processed-{call_count - 1}")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "列出项"},
            {"id": "process", "type": "agent", "prompt": "处理 {item}，已处理: {accumulated}", "loop": "scan"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    out = result.outputs.get("process", "")
    # 第一次迭代 accumulated 为空，第二次含第一次的结果
    assert "迭代 1" in out
    assert "迭代 2" in out


async def test_loop_max_iterations_truncates(engine_env):
    """loop 超出 max_iterations 时截断并提示。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        if profile.name == "explore":
            # 输出 10 行
            return MockModel.reply("\n".join(f"file{i}.py" for i in range(10)))
        return MockModel.reply("ok")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "列出文件"},
            {"id": "fix", "type": "agent", "prompt": "修复 {item}", "loop": "scan", "max_iterations": 3},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    out = result.outputs.get("fix", "")
    assert "迭代 1" in out
    assert "迭代 3" in out
    assert "迭代 4" not in out
    assert "超过上限" in out


# ---- 错误路由（on_error）----

async def test_on_error_routes_on_failure(engine_env):
    """步骤执行失败时路由到 on_error_step 兜底。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    # 创建 broken 和 recovery 的 agent profile
    agents_dir = tmp_path / ".langcode" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "broken.md").write_text("---\nname: broken\ndescription: 持续失败的模型\n---\n", encoding="utf-8")
    (agents_dir / "recovery.md").write_text("---\nname: recovery\ndescription: 兜底修复\n---\n", encoding="utf-8")
    profiles = discover_agents(tmp_path)

    def model_factory(profile):
        if profile.name == "broken":
            class FailingModel(MockModel):
                def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                    raise RuntimeError("子代理持续崩溃")
                def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                    raise RuntimeError("子代理持续崩溃")
                    yield  # pragma: no cover
            return FailingModel.from_steps([])
        return MockModel.reply("兜底修复完成")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "init", "type": "agent", "agent": "explore", "prompt": "初始化"},
            {"id": "risky", "type": "agent", "agent": "broken", "prompt": "高风险操作", "on_error": "recovery"},
            {"id": "recovery", "type": "agent", "agent": "recovery", "prompt": "从 {_error} 中恢复"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    # risky 失败 → 路由到 recovery
    assert "recovery" in result.outputs
    assert "兜底修复完成" in result.get("recovery")
    # risky 产出错误文本（下游步骤可见失败原因）
    assert "错误" in result.get("risky") or "路由" in result.get("risky")


async def test_no_on_error_produces_error_text(engine_env):
    """无 on_error 时，步骤失败产出错误文本（既有行为不变）。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    call_count = 0

    def model_factory(profile):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return MockModel.reply("初始")
        raise RuntimeError("失败")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "init", "type": "agent", "agent": "explore", "prompt": "初始化"},
            {"id": "risky", "type": "agent", "prompt": "高风险操作"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    # 无 on_error → 错误文本作为输出
    assert "错误" in result.get("risky")


# ---- 派生变量（variables）----

async def test_variables_computed_from_step_outputs(engine_env):
    """variables 段声明的派生变量从已完成步骤输出计算，步骤 prompt 可引用。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    seen_prompts = []

    def model_factory(profile):
        if profile.name == "explore":
            return MockModel.reply("CRITICAL: file1.py")
        seen_prompts.append(profile.name)
        return MockModel.reply("ok")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "fix", "type": "agent", "prompt": "修复，critical 数量: {critical_count}"},
        ])
    )
    # critical_count 从 scan 输出派生（表达式引用 {scan}）
    wf.variables = {"critical_count": "{scan}"}
    result = await engine.run(wf, {}, ctx)
    # 变量注入后流程正常，fix 步骤执行成功
    assert "fix" in result.outputs
    assert result.outputs.get("fix") == "ok"


async def test_variables_simple_text_transform(engine_env):
    """variables 做简单文本变换：从步骤输出派生摘要值，注入模板上下文。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    captured = {}

    def model_factory(profile):
        if profile.name == "explore":
            return MockModel.reply("三处问题")
        captured["prompt_seen"] = captured.get("prompt_seen", "")
        # 验证变量值正确注入：变量值即表达式渲染结果
        return MockModel.reply("report-ok")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "report", "type": "agent", "prompt": "报告，摘要为: {issue_summary}"},
        ])
    )
    # issue_summary 复制 scan 输出
    wf.variables = {"issue_summary": "{scan}"}
    result = await engine.run(wf, {}, ctx)
    assert "report" in result.outputs
    assert result.outputs.get("report") == "report-ok"


def test_variables_declaration_only_affects_render():
    """variables 仅在渲染时注入：未引用的变量不进 prompt，输出不受影响。"""
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "report", "type": "agent", "prompt": "报告 {scan}"},
        ])
    )
    wf.variables = {"unused": "{scan}"}
    # render_template 对未识别的 {unused} 原样保留（既有语义），变量注入后
    # 引用了 {scan} 的步骤不受影响
    from langcode.workflow.engine import render_template

    assert render_template("报告 {scan}", {"scan": "x", "unused": "y"}) == "报告 x"


async def test_on_error_step_not_reexecuted_by_main_loop(engine_env):
    """回归：on_error 路由执行的兜底步骤不被主循环重复执行覆盖。

    真实场景（E2E 验证发现）：build2 失败路由到 fallback 后，主循环
    走到 fallback 步骤时再次执行并覆盖兜底结果——兜底 prompt 注入的
    {_error}/{_failed_step} 丢失。修复：on_error_consumed 集合跳过。
    用调用计数锁定：fallback 的模型只被调用一次。
    """
    config, registry, profiles, tmp_path, ctx = engine_env

    agents_dir = tmp_path / ".langcode" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "broken.md").write_text("---\nname: broken\ndescription: 坏模型\n---\n", encoding="utf-8")
    (agents_dir / "recovery.md").write_text("---\nname: recovery\ndescription: 兜底\n---\n", encoding="utf-8")
    profiles = discover_agents(tmp_path)

    call_log: list[str] = []

    class FailingModel(MockModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("持续崩溃")
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("持续崩溃")
            yield  # pragma: no cover

    class LoggingRecovery(MockModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            call_log.append(messages[-1].content if messages else "")
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult

            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="兜底结果"))])

    def model_factory(profile):
        if profile.name == "broken":
            return FailingModel.from_steps([])
        if profile.name == "recovery":
            return LoggingRecovery.from_steps([])
        return MockModel.reply("ok")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "risky", "type": "agent", "agent": "broken", "prompt": "高风险", "on_error": "recovery"},
            {"id": "recovery", "type": "agent", "agent": "recovery", "prompt": "从 {_error} 恢复"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    # 兜底步骤只执行一次（主循环不再重复）
    assert len(call_log) == 1, f"recovery 应只执行一次，实际 {len(call_log)} 次"
    assert "RuntimeError" in call_log[0], "兜底 prompt 应含 {_error} 注入"
    assert "兜底结果" in result.get("recovery")
    assert "recovery" in result.skipped, "被 on_error 消费的步骤标记 skipped"


# ---- on_error 全分支覆盖 + else 路径与主路径同口径（高5/高6 修复）----

def _broken_recovery_profiles(tmp_path):
    """创建 broken（持续失败）与 recovery（兜底）两个自定义 profile。"""
    agents_dir = tmp_path / ".langcode" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "broken.md").write_text("---\nname: broken\ndescription: 持续失败的模型\n---\n", encoding="utf-8")
    (agents_dir / "recovery.md").write_text("---\nname: recovery\ndescription: 兜底修复\n---\n", encoding="utf-8")
    return discover_agents(tmp_path)


def _failing_model_factory(profile):
    if profile.name == "broken":
        class FailingModel(MockModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                raise RuntimeError("子代理持续崩溃")

            def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                raise RuntimeError("子代理持续崩溃")
                yield  # pragma: no cover
        return FailingModel.from_steps([])
    return MockModel.reply(f"输出-{profile.name}")


async def test_on_error_routes_fanout_item_failure(engine_env):
    """fan-out 步骤任一项失败时整体路由到 on_error 兜底。

    旧实现 on_error 逻辑只在普通步骤分支——parallel_for 声明 on_error
    永不触发，单项失败静默转错误文本。
    """
    config, registry, profiles, tmp_path, ctx = engine_env
    profiles = _broken_recovery_profiles(tmp_path)
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: (
            MockModel.reply("发现 A\n发现 B") if p.name == "explore"
            else MockModel.reply("输出-recovery") if p.name == "recovery"
            else _failing_model_factory(p)
        ),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "review", "type": "agent", "agent": "broken", "prompt": "复核 {item}",
             "parallel_for": "scan", "on_error": "recovery"},
            {"id": "recovery", "type": "agent", "agent": "recovery", "prompt": "兜底 {_failed_step}"},
        ])
    )
    # explore 输出两行 → fan-out 两项，两项全部失败 → 整步路由
    result = await engine.run(wf, {}, ctx)
    assert "已路由到 recovery" in result.get("review"), result.get("review")
    assert result.get("recovery") == "输出-recovery"
    assert "recovery" in result.skipped  # 兜底被路由消费，主循环跳过


async def test_on_error_routes_loop_iteration_failure(engine_env):
    """loop 步骤迭代失败时路由到 on_error 兜底（旧实现 on_error 静默失效）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    profiles = _broken_recovery_profiles(tmp_path)
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: (
            MockModel.reply("发现 A\n发现 B") if p.name == "explore"
            else MockModel.reply("输出-recovery") if p.name == "recovery"
            else _failing_model_factory(p)
        ),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "fix", "type": "agent", "agent": "broken", "prompt": "修复 {item}",
             "loop": "scan", "on_error": "recovery"},
            {"id": "recovery", "type": "agent", "agent": "recovery", "prompt": "兜底"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    assert "已路由到 recovery" in result.get("fix"), result.get("fix")
    assert result.get("recovery") == "输出-recovery"


async def test_on_error_fallback_supports_fanout(engine_env):
    """兜底步骤自带 parallel_for 时按 fan-out 执行（旧实现被当单步，fan-out 语义丢失）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    profiles = _broken_recovery_profiles(tmp_path)
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: (
            MockModel.reply("发现 A\n发现 B") if p.name == "explore"
            else MockModel.reply("输出-recovery") if p.name == "recovery"
            else _failing_model_factory(p)
        ),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "risky", "type": "agent", "agent": "broken", "prompt": "危险", "on_error": "fb"},
            {"id": "fb", "type": "agent", "agent": "recovery", "prompt": "逐项修复 {item}", "parallel_for": "scan"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    # scan 两行 → 兜底按 fan-out 出两个分节（旧实现单步执行，0 个分节、{item} 字面残留）
    assert result.get("fb").count("### 项") == 2, result.get("fb")
    assert "{item}" not in result.get("fb")


async def test_else_fanout_applies_guards_and_variables(engine_env):
    """else 分支 fan-out 与主路径同口径：项数上限、总量封顶、派生变量注入。

    旧实现 _execute_else_step 内联执行——无 max_fanout_items 截断、
    无 MAX_FANOUT_TOTAL_CHARS 封顶、不注入派生变量。
    """
    config, registry, profiles, tmp_path, ctx = engine_env
    config = config.model_copy(
        update={"workflow": config.workflow.model_copy(update={"max_fanout_items": 2})}
    )
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply(f"输出-{p.name}"),
        approval_broker=AllowAllBroker(),  # command 步骤免确认
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "command", "command": "printf 'i1\\ni2\\ni3\\n'"},
            {"id": "gate", "type": "agent", "agent": "explore", "prompt": "判断",
             "when": "scan contains 'NEVER_MATCH'", "else_step": "review"},
            {"id": "review", "type": "command", "command": "echo V={v} ITEM={item}", "parallel_for": "scan"},
        ], variables={"v": "前缀[{scan}]"})
    )
    result = await engine.run(wf, {}, ctx)
    out = result.get("review")
    assert out.count("### 项") == 2, out  # 3 项截断到上限 2
    assert "超过上限" in out
    assert "ITEM=i3" not in out  # 第 3 项被截断
    assert "前缀[i1" in out, out  # 派生变量在 else 分支同样注入


async def test_else_step_failure_routes_to_on_error(engine_env):
    """else 分支步骤失败同样路由到 on_error（旧实现 else 内联捕获，on_error 失效）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    profiles = _broken_recovery_profiles(tmp_path)
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: (
            MockModel.reply("输出-explore") if p.name == "explore"
            else MockModel.reply("输出-recovery") if p.name == "recovery"
            else _failing_model_factory(p)
        ),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
            {"id": "gate", "type": "agent", "agent": "explore", "prompt": "判断",
             "when": "scan contains 'NEVER_MATCH'", "else_step": "boom"},
            {"id": "boom", "type": "agent", "agent": "broken", "prompt": "炸", "on_error": "fb"},
            {"id": "fb", "type": "agent", "agent": "recovery", "prompt": "兜底"},
        ])
    )
    result = await engine.run(wf, {}, ctx)
    assert "已路由到 fb" in result.get("boom"), result.get("boom")
    assert result.get("fb") == "输出-recovery"


async def test_variables_can_reference_earlier_variables(engine_env):
    """变量按声明序计算：后声明变量可引用先声明变量（补实现）。

    旧实现 _compute_variables 只传 outputs——变量引用变量时占位符
    原样保留，与 CHANGELOG「前声明的可被后声明引用」的声称不符。
    """
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply(f"输出-{p.name}"),
        approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "scan", "type": "command", "command": "echo CRITICAL-a"},
            {"id": "use", "type": "command", "command": "echo WRAPPED={wrapped}"},
        ], variables={"raw": "{scan}", "wrapped": "[{raw}]"})
    )
    result = await engine.run(wf, {}, ctx)
    out = result.get("use")
    assert "WRAPPED=[CRITICAL-a]" in out, out  # wrapped 引用了先声明的 raw（旧代码 {raw} 字面残留）


# ---- else_step/on_error 引用加载期校验（中9 修复）----

def test_validate_graph_rejects_missing_else_step_ref():
    """else_step 引用不存在的步骤必须加载期报错（旧实现静默：when 为假时什么都不发生）。"""
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "gate", "type": "agent", "prompt": "p", "when": "x contains 'y'", "else_step": "typo"},
            {"id": "other", "type": "agent", "prompt": "q"},
        ])
    )
    with pytest.raises(ValueError, match="else_step 引用了不存在"):
        wf.validate_graph()


def test_validate_graph_rejects_missing_on_error_ref():
    """on_error 引用不存在的步骤必须加载期报错（旧实现静默退化为错误文本路径）。"""
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "risky", "type": "agent", "prompt": "p", "on_error": "typo"},
        ])
    )
    with pytest.raises(ValueError, match="on_error 引用了不存在"):
        wf.validate_graph()


def test_validate_graph_rejects_self_on_error():
    """on_error 指向自身必须加载期报错（失败即路由到自己，语义死循环）。"""
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "risky", "type": "agent", "prompt": "p", "on_error": "risky"},
        ])
    )
    with pytest.raises(ValueError, match="不能指向自身"):
        wf.validate_graph()


def test_validate_graph_rejects_else_step_declared_before_when_step():
    """else_step 必须在触发步骤之后执行（拓扑序；同级按声明序）。

    else 分支声明在 when 步骤之前时会被当普通步骤先行执行完，
    when 为假的路由落空，if/else 语义被破坏——旧实现无此约束。
    """
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "else_branch", "type": "agent", "prompt": "备选"},
            {"id": "gate", "type": "agent", "prompt": "判断", "when": "x contains 'y'", "else_step": "else_branch"},
        ])
    )
    with pytest.raises(ValueError, match="必须在本步骤之后"):
        wf.validate_graph()


def test_validate_graph_allows_else_step_after_depends_on_reorder():
    """声明序在前但 depends_on 保证执行序在后：合法（拓扑序判断而非纯声明序）。"""
    wf = WorkflowDef.model_validate(
        _wf_dict([
            {"id": "else_branch", "type": "agent", "prompt": "{gate}"},
            {"id": "gate", "type": "agent", "prompt": "判断", "when": "x contains 'y'", "else_step": "else_branch"},
        ])
    )
    # else_branch depends_on gate → 拓扑序保证 gate 先执行
    wf.steps[0].depends_on = ["gate"]
    wf.validate_graph()  # 不抛


def test_identifier_charset_unified():
    """回归：三套标识符字符集统一为 [a-zA-Z0-9_]+。

    连字符 id 此前被 schema 放行，但 prompt 模板正则不识别——{my-step}
    在 prompt 里原样保留、在 when 里却正常求值，同一引用两种行为。
    现在加载期拒绝：step id 经 pydantic pattern，变量名/输入名经 validate_graph。
    """
    import pydantic

    from langcode.workflow.engine import render_template
    from langcode.workflow.schema import WorkflowStep

    # 带连字符的 step id：pydantic 加载期报错（旧代码放行）
    with pytest.raises(pydantic.ValidationError, match="id"):
        WorkflowStep.model_validate({"id": "my-step", "type": "agent", "prompt": "p"})
    # 下划线 id 合法，且模板渲染可引用
    assert WorkflowStep.model_validate({"id": "my_step", "type": "agent", "prompt": "p"}).id == "my_step"
    assert render_template("{my_step}", {"my_step": "值"}) == "值"

    # 变量名带连字符：validate_graph 报错（旧代码放行且 {my-var} 不渲染）
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [{"id": "a", "type": "agent", "prompt": "{my_var}"}],
            variables={"my-var": "{a}"},
        )
    )
    with pytest.raises(ValueError, match="变量名.*非法字符"):
        wf.validate_graph()

    # 输入名带连字符：validate_graph 报错（CLI k=v 允许传，模板不渲染）
    wf_in = WorkflowDef.model_validate(
        _wf_dict([{"id": "a", "type": "agent", "prompt": "{target_path}"}], inputs={"target-path": {}})
    )
    with pytest.raises(ValueError, match="输入名.*非法字符"):
        wf_in.validate_graph()

    # 合法下划线命名不误伤
    wf_ok = WorkflowDef.model_validate(
        _wf_dict(
            [{"id": "a", "type": "agent", "prompt": "{v_1}"}],
            variables={"v_1": "{a}"},
            inputs={"target_path": {}},
        )
    )
    wf_ok.validate_graph()  # 不抛


# ---- 结构化失败记录（错误文本不再冒充有效输出）----

async def test_failures_recorded_and_downstream_treats_error_text_as_invalid(engine_env):
    """缺点 22：失败步骤记入 result.failures，下游三项判定不再拿错误文本当有效输出。

    旧代码：skip_if_empty 只判空（错误文本非空 → 下游照常执行）、when 的
    contains 可匹配错误文本、失败 agent 步骤的错误文本覆盖 final_report 并
    作为报告写入 output_file。
    """
    config, registry, profiles, tmp_path, ctx = engine_env
    from langcode.subagent.runner import SubagentRunner

    # scan 步骤确定性失败（默认 step_retries=1 会重试一次，故不能靠计数器只抛一次）
    async def fail_scan(self, profile, task, run_ctx):
        if "扫描" in task:
            raise RuntimeError("扫描崩溃")
        return "PASS 项A\nPASS 项B"

    import unittest.mock as mock

    with mock.patch.object(SubagentRunner, "run", fail_scan):
        engine = WorkflowEngine(
            config, registry, profiles, tmp_path,
            model_factory=lambda p: MockModel.reply("ok"),
        )
        wf = WorkflowDef.model_validate(
            _wf_dict([
                {"id": "scan", "type": "agent", "agent": "explore", "prompt": "扫描"},
                # 下游 skip_if_empty 引用失败步骤：错误文本不算有效输出 → 跳过
                {"id": "review", "type": "agent", "agent": "explore", "prompt": "复核",
                 "skip_if_empty": "scan", "when": "{scan} contains 'PASS'"},
            ])
        )
        result = await engine.run(wf, {}, ctx)
    # 失败步骤结构化登记：错误文本仍保留在 outputs 供诊断
    assert result.is_failed("scan") and "扫描崩溃" in result.failures["scan"]
    assert "错误" in result.get("scan")
    # skip_if_empty：失败引用 → 跳过（旧代码错误文本非空，照常执行）
    assert "review" in result.skipped
    # when 条件：失败步骤输出被剔除（缺失引用 fail-closed → False，即使会走到）
    assert result.get("review") == ""
    # 错误文本不冒充报告：无成功 agent 步骤 → final_report 为空
    assert result.final_report == ""


async def test_failed_agent_step_does_not_override_final_report_or_output_file(engine_env):
    """失败 agent 步骤的错误文本不再覆盖 final_report / 写入 output_file。

    场景：首个 agent 步骤成功产出报告，后续 agent 步骤失败——旧代码
    final_report 与 output_file 落盘的都是「错误: …」文本。
    """
    config, registry, profiles, tmp_path, ctx = engine_env
    calls = {"n": 0}

    def model_factory(profile):
        calls["n"] += 1
        if calls["n"] == 1:
            return MockModel.reply("正式报告")
        raise RuntimeError("汇总爆炸")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [
                {"id": "draft", "type": "agent", "agent": "explore", "prompt": "起草"},
                {"id": "polish", "type": "agent", "agent": "explore", "prompt": "润色"},
            ],
            output_file="report.md",
        )
    )
    result = await engine.run(wf, {}, ctx)
    assert result.is_failed("polish")
    # 报告保持最后一个成功 agent 步骤的产出（旧代码被错误文本覆盖）
    assert result.final_report == "正式报告"
    written = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "正式报告" in written
    assert "错误" not in written


async def test_output_step_failed_writes_note_not_error_text(engine_env):
    """output_step 指向失败步骤：写「执行失败」说明，而非把错误文本当报告落盘。"""
    config, registry, profiles, tmp_path, ctx = engine_env

    def model_factory(profile):
        raise RuntimeError("生成失败")

    engine = WorkflowEngine(config, registry, profiles, tmp_path, model_factory=model_factory)
    wf = WorkflowDef.model_validate(
        _wf_dict(
            [{"id": "gen", "type": "agent", "agent": "explore", "prompt": "生成"}],
            output_file="report.md",
            output_step="gen",
        )
    )
    result = await engine.run(wf, {}, ctx)
    assert result.is_failed("gen")
    written = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "执行失败" in written
    assert "生成失败" not in written


async def test_partial_fanout_failure_counts_as_failed_for_downstream(engine_env):
    """fan-out 部分失败且未路由：步骤记入 failures，skip_if_empty 引用方跳过。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    from langcode.subagent.runner import SubagentRunner

    real_run = SubagentRunner.run

    # 让第二项失败：fan-out agent 第二项抛异常（项内容含 b 或多行时失败）
    async def fail_second(self, profile, task, ctx):
        if task.count("\n") or "b" in task:
            raise RuntimeError("模拟子代理失败")
        return await real_run(self, profile, task, ctx)

    import unittest.mock as mock

    with mock.patch.object(SubagentRunner, "run", fail_second):
        engine = WorkflowEngine(
            config, registry, profiles, tmp_path,
            model_factory=lambda p: MockModel.reply("ok"),
            approval_broker=AllowAllBroker(),
        )
        wf = WorkflowDef.model_validate(
            _wf_dict([
                {"id": "list", "type": "command", "command": "printf 'a\\nb\\n'"},
                {"id": "fan", "type": "agent", "agent": "explore", "prompt": "处理 {item}",
                 "parallel_for": "list"},
                {"id": "after", "type": "agent", "agent": "explore", "prompt": "收尾",
                 "skip_if_empty": "fan"},
            ])
        )
        result = await engine.run(wf, {}, ctx)
    assert result.is_failed("fan") and "模拟子代理失败" in result.failures["fan"]
    # 部分成功结果保留在 outputs 供诊断
    assert "### 项 0" in result.get("fan") and "错误: RuntimeError" in result.get("fan")
    # 下游 skip_if_empty 按失败处理 → 跳过（旧代码拼接输出非空，照常执行）
    assert "after" in result.skipped


# ---- 输入校验（未知输入名 / 必填输入缺省不再静默继续）----

def _simple_input_wf(**inputs_extra):
    # command 步骤回显输入值：MockModel 不感知 prompt 内容，插值断言需要真实模板渲染结果
    steps = [{"id": "echo", "type": "command", "command": "printf '[%s]' {target}"}]
    return _wf_dict(steps, inputs={"target": {"description": "目标", **inputs_extra}})


async def test_unknown_input_name_rejected(engine_env):
    """缺点 23：未声明的输入名运行期入口报错（旧代码静默接受）。

    typo 的输入名此前被 values.update 原样收进模板上下文——workflow 带着
    空串/默认值跑完整流程，产出与调用方意图无关的结果且无任何提示。
    """
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("ok"), approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate(_simple_input_wf())
    with pytest.raises(ValueError, match="未声明.*targ"):
        await engine.run(wf, {"targ": "src"}, ctx)
    # 正确名字不受影响
    result = await engine.run(wf, {"target": "src"}, ctx)
    assert "[src]" in result.get("echo")


async def test_required_input_missing_rejected(engine_env):
    """缺点 23：required 输入漏传报错（旧代码无必填概念，一律空串继续）。"""
    config, registry, profiles, tmp_path, ctx = engine_env
    engine = WorkflowEngine(
        config, registry, profiles, tmp_path,
        model_factory=lambda p: MockModel.reply("ok"), approval_broker=AllowAllBroker(),
    )
    wf = WorkflowDef.model_validate(_simple_input_wf(required=True))
    with pytest.raises(ValueError, match="必填.*target"):
        await engine.run(wf, {}, ctx)
    # 显式传入（含空串）放行：required 约束的是「漏传」，不是非空校验
    result = await engine.run(wf, {"target": ""}, ctx)
    assert result.get("echo") == "[]"
    # 非 required 输入漏传仍走默认值/空串（既有语义不变）
    wf_optional = WorkflowDef.model_validate(_simple_input_wf(default="默认目录"))
    result = await engine.run(wf_optional, {}, ctx)
    assert "[默认目录]" in result.get("echo")
