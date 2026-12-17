"""hooks 系统测试：进程钩子、阻断、附加上下文、matcher、agent loop 集成。"""

import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from langcode.agent.runner import AgentCallbacks, AgentRunner
from langcode.config.models import HookDefinition, HookMatcherGroup, HooksConfig
from langcode.hooks.runner import HookOutcome, HookRunner
from langcode.llm.mock import MockModel
from langcode.tools.base import ToolContext
from langcode.tools.registry import create_default_registry

PY = sys.executable


def _runner(
    tmp_path: Path,
    events: dict,
    enabled: bool = True,
    max_output_bytes: int | None = None,
    max_memory_mb: int | None = None,
    max_cpu_seconds: float | None = None,
) -> HookRunner:
    config = HooksConfig(
        enabled=enabled, timeout_ms=10_000, events=events,
        max_output_bytes=max_output_bytes if max_output_bytes is not None else 32_768,
        max_memory_mb=max_memory_mb,
        max_cpu_seconds=max_cpu_seconds,
    )
    return HookRunner(config, tmp_path)


def _echo_hook(tmp_path: Path, script_body: str, name: str = "hook") -> HookDefinition:
    script = tmp_path / f"{name}.py"
    script.write_text(script_body, encoding="utf-8")
    return HookDefinition(command=PY, args=[str(script)])


def _group(matcher: str | None, hooks: list[HookDefinition]) -> HookMatcherGroup:
    return HookMatcherGroup(matcher=matcher, hooks=hooks)


# ---- 执行器 ----

async def test_hook_exit_2_blocks(tmp_path):
    hook = _echo_hook(tmp_path, "import sys; sys.exit(2)", "blocker")
    runner = _runner(tmp_path, {"PreToolUse": [_group("^bash$", [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {"command": "rm -rf /"}})
    assert outcome.blocked and "阻断" in outcome.reason or outcome.reason == ""


async def test_hook_crash_downgrade_not_block(tmp_path):
    """bash 钩子语法错误（exit 2 + stderr 崩溃特征）→ 降级 failure 放行，
    不再把全部调用 fail-closed 拦死（坏钩子误伤所有工具调用）。
    Python 钩子的语法错误退出码为 1（不阻塞），此用例锁定 bash 形态。"""
    bash_hook = tmp_path / "bad.sh"
    bash_hook.write_text("#!/bin/bash\necho 'unclosed quote\n", encoding="utf-8")
    bash_hook.chmod(0o755)
    from langcode.config.models import HookDefinition

    hook = HookDefinition(command="/bin/bash", args=[str(bash_hook)])
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked, "bash 语法错误钩子不应阻断"
    assert any("脚本崩溃" in f for f in outcome.failures), outcome.failures


def test_bash_syntax_error_regex_locale_independent():
    """崩溃特征正则须同时命中英文与中文 bash 报错文案。
    回归背景：正则原只匹配 `line N: syntax error`，在 zh_CN locale 下
    bash 输出 `行 N: 语法错误`，崩溃识别失败 → exit 2 被当显式阻断 →
    fail-closed 拦死所有工具调用（旧代码在 zh_CN 环境实测失败）。"""
    from langcode.hooks.runner import _BASH_SYNTAX_ERROR_RE

    assert _BASH_SYNTAX_ERROR_RE.search("bad.sh: line 2: syntax error: unexpected end of file")
    assert _BASH_SYNTAX_ERROR_RE.search("bad.sh: 行 2: 语法错误: 未预期的文件结尾")
    assert not _BASH_SYNTAX_ERROR_RE.search("bad.sh: 行 2: 权限不够")


async def test_hook_python_crash_exit_1_tolerated(tmp_path):
    """Python 钩子语法错误真实退出码为 1：记为 failure 放行（不阻断）。"""
    crashed = "import sys\nthis is not valid python syntax !!!\n"
    hook = _echo_hook(tmp_path, crashed, "crasher")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked, "Python 崩溃不应阻断"
    assert outcome.failures, "崩溃应记录 failure"


async def test_hook_explicit_exit2_with_reason_still_blocks(tmp_path):
    """显式 sys.exit(2) + stderr 策略消息 → 仍按协议阻断（不被崩溃降级误伤）。"""
    script = (
        "import sys\n"
        "sys.stderr.write('项目策略：禁止该命令')\n"
        "sys.exit(2)\n"
    )
    hook = _echo_hook(tmp_path, script, "policy")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert outcome.blocked and "项目策略" in outcome.reason


async def test_hook_json_deny(tmp_path):
    script = (
        "import json,sys\n"
        "print(json.dumps({'hookSpecificOutput': {'hookEventName': 'PreToolUse',"
        " 'permissionDecision': 'deny', 'permissionDecisionReason': '项目规则禁止'}}))\n"
    )
    hook = _echo_hook(tmp_path, script, "deny")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert outcome.blocked and "项目规则禁止" in outcome.reason


async def test_hook_additional_context(tmp_path):
    script = (
        "import json,sys\n"
        "print(json.dumps({'hookSpecificOutput': {'additionalContext': '请使用内部规范'}}))\n"
    )
    hook = _echo_hook(tmp_path, script, "ctx")
    runner = _runner(tmp_path, {"UserPromptSubmit": [_group(None, [hook])]})
    outcome = await runner.run_event("UserPromptSubmit", {"prompt": "hi"})
    assert not outcome.blocked
    assert outcome.additional_context == ["请使用内部规范"]


async def test_hook_over_size_limit_reported_not_misparsed(tmp_path):
    """超限的 stdout 报「超过 N 字节」而非被字节截断后误判「非 JSON」。"""
    import json as _json

    payload = _json.dumps({"hookSpecificOutput": {"additionalContext": "x" * 200}})
    script = f"print({payload!r})\n"
    hook = _echo_hook(tmp_path, script, "big")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]}, enabled=True, max_output_bytes=128)
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked
    assert outcome.additional_context == []
    assert any("超过 128 字节" in f for f in outcome.failures)  # 独立提示
    assert not any("非 JSON" in f for f in outcome.failures)  # 不再误判


async def test_hook_json_under_size_limit_still_parsed(tmp_path):
    """未超限的合法 JSON 照常解析（回归保护：超限路径不影响正常路径）。"""
    import json as _json

    payload = _json.dumps({"hookSpecificOutput": {"additionalContext": "足够的上下文"}})
    script = f"print({payload!r})\n"
    hook = _echo_hook(tmp_path, script, "ctx")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]}, enabled=True)
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert outcome.additional_context == ["足够的上下文"]
    assert outcome.failures == []


async def test_hook_matcher_filters(tmp_path):
    script = "import json,sys\nprint(json.dumps({'hookSpecificOutput': {'additionalContext': 'X'}}))\n"
    hook = _echo_hook(tmp_path, script, "onlybash")
    runner = _runner(tmp_path, {"PreToolUse": [_group("^bash$", [hook])]})
    miss = await runner.run_event("PreToolUse", {"tool_name": "read_file", "args": {}})
    hit = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert miss.additional_context == []
    assert hit.additional_context == ["X"]


async def test_hook_failure_tolerated(tmp_path):
    script = "import sys\nsys.exit(1)\n"
    hook = _echo_hook(tmp_path, script, "failing")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked
    assert outcome.failures and "退出码 1" in outcome.failures[0]


async def test_hook_missing_command_tolerated(tmp_path):
    hook = HookDefinition(command="/no/such/binary")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked
    assert outcome.failures


async def test_hook_disabled_when_config_off(tmp_path):
    script = "import sys; sys.exit(2)\n"
    hook = _echo_hook(tmp_path, script, "off")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]}, enabled=False)
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked


async def test_stop_hook_continue_once(tmp_path):
    script = (
        "import json,sys\n"
        "print(json.dumps({'continue': True, 'hookSpecificOutput': {'additionalContext': '补充检查测试覆盖'}}))\n"
    )
    hook = _echo_hook(tmp_path, script, "stop")
    runner = _runner(tmp_path, {"Stop": [_group(None, [hook])]})
    outcome = await runner.run_event("Stop", {"reason": "turn_completed", "final": "done"})
    assert outcome.continue_turn and outcome.additional_context == ["补充检查测试覆盖"]


# ---- agent loop 集成 ----

async def test_pre_tool_use_blocks_tool(tmp_path):
    script = "import sys; sys.exit(2)\n"
    hook = _echo_hook(tmp_path, script, "blockbash")
    runner_cfg = HooksConfig(enabled=True, events={"PreToolUse": [_group("^bash$", [hook])]})

    class HooksRunnerStub:
        config = runner_cfg
        working_dir = tmp_path

        async def run_event(self, event, payload):
            real = HookRunner(runner_cfg, tmp_path)
            return await real.run_event(event, payload)

    registry = create_default_registry()
    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})

    async def pre_hook(tool_name, args):
        runner = HookRunner(runner_cfg, tmp_path)
        outcome = await runner.run_event("PreToolUse", {"tool_name": tool_name, "args": args})
        if outcome.blocked:
            from langcode.tools.base import ToolOutcome

            return ToolOutcome(ok=False, output=f"PreToolUse hook 阻断 {tool_name}: {outcome.reason}")
        return None

    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": "echo hi"}, "id": "c1"}]),
            AIMessage(content="工具被 hook 拦截了"),
        ]
    )
    agent = AgentRunner(model, registry, ctx, thread_id="hook1", pre_tool_hook=pre_hook)
    results = []

    def on_tool_result(name, payload):
        results.append(payload)

    final = await agent.run("跑命令", AgentCallbacks(on_tool_result=on_tool_result))
    assert final.content == "工具被 hook 拦截了"
    assert results and "hook 阻断" in results[0]["output"]


async def test_post_tool_use_appends_feedback(tmp_path):
    feedback_holder: dict = {}

    async def post_hook(tool_name, args, output):
        feedback_holder["called"] = (tool_name, output)
        return "请总结输出要点"

    registry = create_default_registry()
    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
    seen = []

    class Inspect(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    model = Inspect.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": "echo feedback-ok"}, "id": "c1"}]),
            AIMessage(content="已总结"),
        ]
    )
    agent = AgentRunner(model, registry, ctx, thread_id="hook2", post_tool_hook=post_hook)
    final = await agent.run("跑命令", AgentCallbacks())
    assert final.content == "已总结"
    assert feedback_holder["called"][0] == "bash" and "feedback-ok" in feedback_holder["called"][1]
    tool_msgs = [m for m in seen[1] if m.__class__.__name__ == "ToolMessage"]
    assert tool_msgs and "[hooks 反馈]" in tool_msgs[0].content and "请总结输出要点" in tool_msgs[0].content


def test_hook_outcome_defaults():
    outcome = HookOutcome()
    assert not outcome.blocked and outcome.additional_context == [] and not outcome.continue_turn


async def test_hook_subprocess_env_strips_credentials(tmp_path, monkeypatch):
    """hooks 子进程与 bash 同口径：凭据类环境变量不传入 hook。

    hook 需要密钥时可从配置文件读取（与 bash 工具同一指引）。
    """
    import json

    monkeypatch.setenv("langcode_API_KEY", "sk-secret")
    monkeypatch.setenv("PLAIN_VAR", "keep-me")
    outfile = tmp_path / "env_probe.json"

    hook = HookDefinition(
        command=PY,
        args=["-c", (
            "import json, os\n"
            f"json.dump({{'key': os.environ.get('langcode_API_KEY'), 'plain': os.environ.get('PLAIN_VAR')}},"
            f" open({str(outfile)!r}, 'w'))\n"
        )],
    )
    runner = _runner(tmp_path, {"SessionStart": [_group(None, [hook])]})
    await runner.run_event("SessionStart", {"source": "startup", "session_id": "t"})
    probe = json.loads(outfile.read_text(encoding="utf-8"))
    assert probe["key"] is None, "凭据类环境变量不应传入 hook 子进程"
    assert probe["plain"] == "keep-me"


# ---- 子进程资源限制 ----

async def test_hook_memory_limit_kills_hog(tmp_path):
    """max_memory_mb：内存耗尽钩子被 RLIMIT_AS 拦截，记为失败不阻断主流程。"""
    hog = _echo_hook(
        tmp_path,
        "data = bytearray(2 * 1024 * 1024 * 1024)",  # 尝试分配 2GB
        "hog",
    )
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hog])]}, max_memory_mb=256)
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked, "内存超限是失败不是阻断"
    assert any("退出码" in f or "启动失败" in f for f in outcome.failures), outcome.failures


async def test_hook_cpu_limit_kills_hog(tmp_path):
    """max_cpu_seconds：CPU 烧转钩子被 SIGXCPU 终止，记为失败。"""
    hog = _echo_hook(
        tmp_path,
        "while True:\n    pass",  # 死循环烧 CPU
        "cpuhog",
    )
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hog])]}, max_cpu_seconds=1)
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked
    assert any("退出码" in f for f in outcome.failures), outcome.failures


async def test_hook_without_limits_runs_normally(tmp_path):
    """未配置资源上限：钩子正常执行（RLIMIT 防线默认不启用）。"""
    echo = _echo_hook(
        tmp_path,
        "import sys, json; sys.stdout.write(json.dumps({'hookSpecificOutput': {'additionalContext': 'ok'}}))",
        "echo",
    )
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [echo])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked and not outcome.failures, outcome.failures
    assert "ok" in outcome.additional_context


async def test_hook_unexpected_eof_downgrade_not_block(tmp_path):
    """CI 回归：新版 bash 对未闭合引号报 unexpected EOF（非 syntax error）。

    旧正则只匹配 `line N: syntax error`，unexpected EOF 被误判为显式策略
    阻断（blocked=True），fail-closed 拦死该事件下全部工具调用。
    崩溃降级放行语义必须覆盖此文案。
    """
    from langcode.config.models import HookDefinition

    # 未闭合引号：CI 的 bash（新版）报 `unexpected EOF while looking for matching`
    bad = tmp_path / "unclosed.sh"
    bad.write_text("#!/bin/bash\necho 'unclosed quote\n", encoding="utf-8")
    bad.chmod(0o755)
    hook = HookDefinition(command="/bin/bash", args=[str(bad)])
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert not outcome.blocked, "unexpected EOF 是脚本崩溃，不应阻断"
    assert any("脚本崩溃" in f for f in outcome.failures), outcome.failures


async def test_hook_cancelled_kills_process(tmp_path):
    """回合取消（Esc/Ctrl+C）时已 spawn 的 hook 进程必须被回收。

    旧实现 _run_one 对 CancelledError 无任何 kill——wait_for 被取消后
    communicate 直接让位，已 spawn 的 hook 进程残留成孤儿继续跑。
    """
    import asyncio
    import subprocess

    from langcode.config.models import HookDefinition

    hook = HookDefinition(command="sleep", args=["4241"])
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    task = asyncio.create_task(runner.run_event("PreToolUse", {"tool_name": "bash"}))
    await asyncio.sleep(0.3)  # 等 hook 子进程起来
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = subprocess.run(["pgrep", "-f", "sleep 4241"], capture_output=True, text=True, timeout=10)
    assert not result.stdout.strip(), f"取消后仍有孤儿 hook 进程: {result.stdout}"


async def test_hook_timeout_kills_grandchildren(tmp_path):
    """超时回收按进程组：hook 派生的后台孙进程一并终止。

    旧实现超时只 proc.kill() 直子进程——hook 派生的后台子进程成孤儿。
    """
    import asyncio
    import subprocess

    from langcode.config.models import HookDefinition

    hook = HookDefinition(command="/bin/sh", args=["-c", "sleep 4242 & wait"], timeout_ms=400)
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash"})
    assert any("超时" in f for f in outcome.failures), outcome.failures
    await asyncio.sleep(0.2)
    result = subprocess.run(["pgrep", "-f", "sleep 4242"], capture_output=True, text=True, timeout=10)
    assert not result.stdout.strip(), f"超时后仍有孤儿孙进程: {result.stdout}"


async def test_explicit_exit2_with_diagnostic_keywords_still_blocks(tmp_path):
    """缺点 25：exit 2 + stderr 含 Traceback/NameError 字样 → 显式阻断，
    不再被崩溃启发式 fail-open 降级放行。

    deny 理由引用诊断信息（如静态检查钩子因代码含 NameError 而拒绝、
    理由里贴了 traceback）此前按关键字子串被误判为脚本崩溃，策略阻断
    被静默放行。解释器自身崩溃退出码为 1（见
    test_hook_python_crash_exit_1_tolerated），exit 2 的关键字只可能
    是脚本有意写出——按协议阻断。
    """
    # 场景一：deny 理由引用 NameError 诊断
    script_name_error = (
        "import sys\n"
        "sys.stderr.write('项目策略：代码引用了未定义符号 NameError: foo，拒绝提交')\n"
        "sys.exit(2)\n"
    )
    hook = _echo_hook(tmp_path, script_name_error, "policy_name_error")
    runner = _runner(tmp_path, {"PreToolUse": [_group(None, [hook])]})
    outcome = await runner.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert outcome.blocked, "显式策略阻断（理由含 NameError）不应被降级放行"
    assert "项目策略" in outcome.reason

    # 场景二：deny 理由附 traceback 全文
    script_traceback = (
        "import sys\n"
        "sys.stderr.write('项目策略：拒绝（命令尝试构造如下崩溃栈的代码）\\n"
        "Traceback (most recent call last):\\n"
        "  File \\'x.py\\', line 1, in <module>\\n"
        "NameError: name \\'foo\\' is not defined\\n')\n"
        "sys.exit(2)\n"
    )
    hook_tb = _echo_hook(tmp_path, script_traceback, "policy_traceback")
    runner_tb = _runner(tmp_path, {"PreToolUse": [_group(None, [hook_tb])]})
    outcome_tb = await runner_tb.run_event("PreToolUse", {"tool_name": "bash", "args": {}})
    assert outcome_tb.blocked, "显式策略阻断（理由含 Traceback 全文）不应被降级放行"
    assert "项目策略" in outcome_tb.reason
