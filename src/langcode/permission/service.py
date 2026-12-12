"""权限判定服务与审批 broker。

判定顺序：
1. 配置 deny 规则 → deny（最高优先，任何模式都无法放行）
2. critical 风险工具 → ask（always-ask 门，压过 yolo）
3. yolo 模式 → allow
4. plan 模式：非只读 → deny；只读 → allow（不进入后续规则）
5. 配置 ask 规则 → ask
6. 配置 allow 规则 → allow
7. 会话级"总是允许"规则（用户批准"总是放行"后写入）→ allow
8. 模式默认策略：build（只读放行，其余 ask）；edit（只读与工作区文件编辑放行，其余 ask）
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from langcode.config.models import PermissionConfig, PermissionMode
from langcode.permission.rules import PermissionRules, prefix_tail_has_shell_meta, subject_of
from langcode.tools.base import RiskLevel, SideEffectScope, ToolSpec

if TYPE_CHECKING:
    pass


class PermissionDecision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass
class DecisionResult:
    decision: PermissionDecision
    reason: str = ""
    rule_id: str | None = None


class SessionPermissionRules:
    """会话级规则：用户选择"总是允许"后累积，会话生命周期内生效。"""

    def __init__(self) -> None:
        self._entries: list[tuple[str, str]] = []  # (tool_name, subject_pattern)

    def grant(self, tool_name: str, args: dict[str, Any]) -> None:
        subject = subject_of(tool_name, args)
        pattern = f"{subject}*"
        if (tool_name, pattern) not in self._entries:
            self._entries.append((tool_name, pattern))

    def match(self, tool_name: str, args: dict[str, Any]) -> bool:
        subject = subject_of(tool_name, args)
        for name, pattern in self._entries:
            if name != tool_name:
                continue
            if pattern.endswith("*") and subject.startswith(pattern[:-1]):
                # 与配置规则同一防线：前缀之外拼 shell 操作符的命令不再放行
                if not prefix_tail_has_shell_meta(subject[len(pattern) - 1:]):
                    return True
                continue
            if pattern == subject:
                return True
        return False

    def list_entries(self) -> list[tuple[str, str]]:
        return list(self._entries)


class PermissionService:
    def __init__(
        self,
        config: PermissionConfig | None = None,
        mode: PermissionMode = "build",
        session_rules: SessionPermissionRules | None = None,
    ) -> None:
        config = config or PermissionConfig()
        self.mode = mode
        self.rules = PermissionRules(config.allow, config.ask, config.deny)
        self.session_rules = session_rules or SessionPermissionRules()

    def check(self, spec: ToolSpec, args: dict[str, Any], mode: PermissionMode | None = None) -> DecisionResult:
        mode = mode or self.mode
        # 1. deny 规则最高优先
        deny_rule = self.rules.match_deny(spec.name, args)
        if deny_rule:
            return DecisionResult(PermissionDecision.DENY, f"命中 deny 规则: {deny_rule}", deny_rule)
        # 2. critical 风险 → always-ask（压过 yolo）
        if spec.risk_level == RiskLevel.CRITICAL:
            return DecisionResult(PermissionDecision.ASK, f"{spec.name} 属 critical 风险，需要确认")
        # 3. yolo 直通
        if mode == "yolo":
            return DecisionResult(PermissionDecision.ALLOW, "yolo 模式放行")
        # 4. plan 模式只放只读
        if mode == "plan":
            if spec.plan_allowed:
                return DecisionResult(PermissionDecision.ALLOW, "plan 模式放行只读工具")
            return DecisionResult(PermissionDecision.DENY, f"plan 模式禁止 {spec.name}（非只读）")
        # 5. ask 规则
        ask_rule = self.rules.match_ask(spec.name, args)
        if ask_rule:
            return DecisionResult(PermissionDecision.ASK, f"命中 ask 规则: {ask_rule}", ask_rule)
        # 6. allow 规则
        allow_rule = self.rules.match_allow(spec.name, args)
        if allow_rule:
            return DecisionResult(PermissionDecision.ALLOW, f"命中 allow 规则: {allow_rule}", allow_rule)
        # 7. 会话级放行
        if self.session_rules.match(spec.name, args):
            return DecisionResult(PermissionDecision.ALLOW, "会话内已批准（总是允许）")
        # 8. 模式默认策略
        if mode == "build":
            if spec.read_only:
                return DecisionResult(PermissionDecision.ALLOW, "build 模式放行只读工具")
            return DecisionResult(PermissionDecision.ASK, f"build 模式下 {spec.name} 需要确认")
        if mode == "edit":
            if spec.read_only:
                return DecisionResult(PermissionDecision.ALLOW, "edit 模式放行只读工具")
            # 文件编辑类（workspace 副作用且非 bash）自动放行
            if spec.side_effect_scope == SideEffectScope.WORKSPACE:
                return DecisionResult(PermissionDecision.ALLOW, "edit 模式放行工作区文件编辑")
            return DecisionResult(PermissionDecision.ASK, f"edit 模式下 {spec.name} 需要确认")
        return DecisionResult(PermissionDecision.ASK, f"未知模式 {mode}，默认需要确认")
