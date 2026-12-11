"""权限执行管线：服务判定 + broker 审批 → 工具执行前的统一闸门。"""

from __future__ import annotations

from typing import Any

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
        if result.decision == PermissionDecision.ALLOW:
            return None
        if result.decision == PermissionDecision.DENY:
            return ToolOutcome(ok=False, output=f"权限拒绝: {result.reason}")
        answer = await self.broker.request_approval(spec.name, args, result.reason)
        if answer == "always":
            self.service.session_rules.grant(spec.name, args)
            return None
        if answer == "allow":
            return None
        return ToolOutcome(ok=False, output=f"用户拒绝了 {spec.name} 的执行（{result.reason}）")
