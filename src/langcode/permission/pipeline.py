"""权限执行管线：服务判定 + broker 审批 → 工具执行前的统一闸门。"""

from __future__ import annotations

from typing import Any

from langcode.logging import get_logger
from langcode.permission.broker import ApprovalBroker
from langcode.permission.service import PermissionDecision, PermissionService
from langcode.tools.base import ToolOutcome, ToolSpec


class PermissionGate:
    """返回 None 表示放行；否则返回拦截性的错误 ToolOutcome。"""

    def __init__(self, service: PermissionService, broker: ApprovalBroker) -> None:
        self.service = service
        self.broker = broker

    async def check(self, spec: ToolSpec, args: dict[str, Any]) -> ToolOutcome | None:
        result = self.service.check(spec, args)
        # 权限判定审计（DEBUG 级别）
        get_logger("permission.audit").debug(
            "permission_check tool=%s decision=%s reason=%s", spec.name, result.decision.value, result.reason
        )
        if result.decision == PermissionDecision.ALLOW:
            return None
        if result.decision == PermissionDecision.DENY:
            return ToolOutcome(ok=False, output=f"权限拒绝: {result.reason}")
        # critical 决策必须在真实交互下确认：yolo 的 AllowAllBroker 只会自动
        # 放行、headless 的 DenyAllBroker 只会自动拒绝，都征求不到用户决策，
        # 一律 fail-closed 拦截（文档承诺「critical always-ask 压过 yolo」在
        # 执行层成立，而不只是 service 决策层）
        # 兼容旧版自定义 broker：is_interactive 是协议新增方法，缺失时按
        # False 处理（不会征求用户决策，critical fail-closed 拦截）
        is_interactive_fn = getattr(self.broker, "is_interactive", None)
        if result.critical and (is_interactive_fn is None or not is_interactive_fn()):
            return ToolOutcome(ok=False, output=f"权限拦截: {result.reason}（当前模式无法交互确认）")
        answer = await self.broker.request_approval(spec.name, args, result.reason)
        if answer == "always":
            self.service.session_rules.grant(spec.name, args)
            return None
        if answer == "allow":
            return None
        return ToolOutcome(ok=False, output=f"用户拒绝了 {spec.name} 的执行（{result.reason}）")
