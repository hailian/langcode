"""文档/CHANGELOG 与代码一致性校验（CI 层面防漂移）。

历史漂移三例（均已修复）固化为自动校验，避免同类问题复发：
1. README 权限判定序曾与代码不一致（文档写 deny > critical > yolo > plan，
   实际 deny > plan > critical > yolo——plan 只读必须压过 critical）
2. workflow strip_exit_code 用英文假串匹配中文截断文案（自证假修复）
3. CHANGELOG 曾宣称存在实际未接线的配置项
"""

import pytest

from langcode.config.models import HOOK_EVENTS, langcodeConfig
from langcode.permission.service import PermissionService
from langcode.tools.base import RiskLevel, _truncate
from langcode.tools.registry import create_default_registry


def _spec_of(registry, name):
    spec = registry.get(name)
    assert spec is not None, f"registry 缺工具 {name}"
    return spec


# ---- 1. 权限判定序与文档/README 口径一致 ----

@pytest.mark.parametrize(
    "mode,cmd,expected",
    [
        # deny 规则最高优先（压过 yolo 与 critical）
        ("yolo", "rm -rf /tmp/x && git push", "deny"),
        # plan 只读必须压过 critical：危险命令在 plan 下直接 deny
        # 而非退化为「需要确认」（critical #3 之后才算）
        ("plan", "rm -rf /", "deny"),
        # critical 压过 yolo（#3 在 #4 yolo 之前）
        ("yolo", "mkfs.ext4 /dev/sda", "ask"),
        # ask 规则压过 allow（#5 在 #6 之前）
        ("build", "git push", "ask"),
    ],
)
def test_permission_decision_order_matches_documented(mode, cmd, expected):
    """判定序 deny > plan > critical > yolo > ask > allow > 会话规则 > 模式默认。

    参数化锁定位次：每条用例的失败都意味着 README 口径与实现漂移。
    """
    from langcode.config.models import PermissionConfig

    service = PermissionService(
        PermissionConfig(
            deny=["bash:rm -rf *"],
            allow=["bash:*"],
            ask=["bash:git *"],
        ),
        mode=mode,
    )
    registry = create_default_registry()
    result = service.check(_spec_of(registry, "bash"), {"command": cmd})
    assert result.decision.value == expected, (
        f"判定序漂移：mode={mode} cmd={cmd!r} 期望 {expected}，实际 {result.decision.value}（{result.reason}）"
    )


def test_critical_bash_patterns_default_list_nonempty():
    """README 承诺 yolo 下 critical 除外成立：默认危险模式列表非空且生效。"""
    service = PermissionService(mode="yolo")
    hit = service._critical_bash_hit("bash", {"command": "rm -rf /"})
    assert hit == "rm -rf /", "默认危险模式必须命中（README『critical 除外』承诺）"


# ---- 2. workflow 截断文案与 _truncate 真实输出一致 ----

def test_truncation_notice_matches_real_truncate_output():
    """_TRUNCATION_NOTICE_RE 必须匹配 _truncate 的真实中文文案。

    历史缺陷：正则找英文 `…[output was truncated`，实际产出中文
    `…[输出已截断：原始 N 字符 > M 上限`——假串自证修复。此测试
    直接用 _truncate 的真实输出构造，漂移即失败。
    """
    from langcode.workflow.engine import _EXIT_CODE_RE, _TRUNCATION_NOTICE_RE

    truncated = _truncate("x" * 100, 10, "续读引导")
    assert "…[输出已截断" in truncated, "截断文案口径漂移（中文文案）"
    # strip_exit_code 的真实用法：按行 strip 后 ^ 锚点匹配——测试同口径
    notice_lines = [ln.strip() for ln in truncated.splitlines() if _TRUNCATION_NOTICE_RE.match(ln.strip())]
    assert notice_lines, f"workflow 内正则与真实截断文案不一致: {truncated!r}"

    # exit code 行垫在截断说明之后：strip_exit_code 两者都要剥
    with_exit = truncated + "\n[exit code: 1]"
    lines = with_exit.splitlines()
    assert _TRUNCATION_NOTICE_RE.match(lines[-1].strip()) or _EXIT_CODE_RE.match(lines[-1].strip())


# ---- 3. CHANGELOG/README 声称的配置项必须真实存在 ----

def test_documented_config_fields_exist():
    """文档声称的配置字段在 pydantic 模型中必须存在（字段名逐字核对）。

    历史缺陷：CHANGELOG 宣称「独立压缩摘要模型参数」实际未接线——
    现新增 compaction.model 并在此锁定；后续文档新增配置项必须同步
    本测试。
    """
    fields = set(langcodeConfig.model_fields.keys())
    assert {"provider", "permission", "compaction", "session", "workflow", "hooks", "mcp"} <= fields
    compaction_fields = set(langcodeConfig.model_fields["compaction"].annotation.model_fields.keys())
    assert {"enabled", "context_window_tokens", "buffer_tokens", "reserve_output_tokens",
            "keep_recent_messages", "model", "estimate_scale"} <= compaction_fields, (
        "compaction 字段漂移：README 配置参考与模型不一致"
    )
    permission_fields = set(langcodeConfig.model_fields["permission"].annotation.model_fields.keys())
    assert {"mode", "allow", "ask", "deny", "critical_bash_patterns"} <= permission_fields


def test_documented_hook_events_match_implementation():
    """README 声称的 5 个 hook 事件与 HOOK_EVENTS 单一事实来源一致。"""
    assert HOOK_EVENTS == ("SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")
    # 事件名拼错加载期报错（README 口径）：未知事件触发 ValidationError
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        langcodeConfig.model_validate({"hooks": {"events": {"WrongEvent": []}}})


def test_tool_spec_metadata_complete():
    """内置工具 ToolSpec 元数据完整（文档「每个工具声明只读/风险/副作用」口径）。"""
    registry = create_default_registry()
    for name in ("bash", "read_file", "write_file", "edit_file", "glob", "grep", "webfetch"):
        spec = _spec_of(registry, name)
        assert spec.read_only is not None
        assert spec.risk_level in set(RiskLevel)
        assert spec.side_effect_scope is not None
        assert spec.args_model is not None, f"{name} 缺入参模型"
        assert spec.handler is not None


# ---- 4. README 能力表与实现一致性（关键能力行）----

def test_readme_claimed_capabilities_exist():
    """README 能力表声明的能力在代码中可验证（防能力宣称漂移）。"""
    registry = create_default_registry()
    # 能力表：「内置工具 bash / read_file / write_file / edit_file / glob / grep /
    # webfetch / todo」——逐项存在
    for name in ("bash", "read_file", "write_file", "edit_file", "glob", "grep", "webfetch",
                 "todo_write", "todo_read", "task", "skill"):
        assert registry.get(name) is not None, f"README 能力表声称的工具 {name} 不存在"

    # 能力表：「workflow YAML 声明式：depends_on 拓扑 DAG、parallel_for fan-out」
    from langcode.workflow import engine as wf_engine
    from langcode.workflow.schema import WorkflowDef

    assert hasattr(wf_engine.WorkflowEngine, "run"), "workflow 引擎 run 能力漂移"
    # topological_order 是 WorkflowDef 的方法（schema.py），能力表声称拓扑排序成立
    assert callable(WorkflowDef.topological_order), "depends_on 拓扑排序能力漂移"


def test_readme_workflow_orchestration_fields_exist():
    """README「编排能力」示例声明的字段在 WorkflowStep/WorkflowDef 中存在（防漂移）。"""
    from langcode.workflow.schema import WorkflowDef, WorkflowStep

    step_fields = set(WorkflowStep.model_fields.keys())
    # README 编排示例：条件分支（when/else_step）、循环（loop/max_iterations）、
    # 错误路由（on_error）
    assert {"when", "else_step", "loop", "max_iterations", "on_error"} <= step_fields, (
        f"README 编排示例字段漂移: {sorted(step_fields)}"
    )
    # 派生变量段：WorkflowDef.variables
    def_fields = set(WorkflowDef.model_fields.keys())
    assert "variables" in def_fields, "README 派生变量段漂移（WorkflowDef.variables 不存在）"
    # 条件表达式求值器存在且 README 声称的运算符可用
    from langcode.workflow.conditions import evaluate_when

    assert evaluate_when("scan contains 'CRITICAL' or not (scan eq 'CLEAN')", {"scan": "CRITICAL: x"}) is True
