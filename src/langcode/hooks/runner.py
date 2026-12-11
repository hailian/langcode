"""进程 hooks 执行器。

事件：SessionStart / UserPromptSubmit / PreToolUse / PostToolUse / Stop。
- stdin 收 JSON {"event", "payload"}；stdout 可输出一个 JSON 对象
- exit code 2 = 显式阻断（deny）
- stdout JSON: {"continue": bool, "reason": str,
    "hookSpecificOutput": {"additionalContext": str, "permissionDecision": "deny|allow"}}
- 非 JSON stdout / 超时 / 非 2 非 0 退出码记录为失败，不中断主流程
- matcher 为正则，匹配事件的主体（工具名 / prompt / 来源）
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langcode.config.models import HookDefinition, HooksConfig

SUPPORTED_EVENTS = ("SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")

# 各事件的匹配主体键
_EVENT_SUBJECT_KEYS = {
    "SessionStart": "source",
    "UserPromptSubmit": "prompt",
    "PreToolUse": "tool_name",
    "PostToolUse": "tool_name",
    "Stop": "reason",
}


@dataclass
class HookOutcome:
    blocked: bool = False
    reason: str = ""
    additional_context: list[str] = field(default_factory=list)
    continue_turn: bool = False  # Stop 事件：请求再跑一轮
    failures: list[str] = field(default_factory=list)


class HookRunner:
    def __init__(self, config: HooksConfig, working_dir: Path) -> None:
        self.config = config
        self.working_dir = working_dir

    def is_enabled(self) -> bool:
        return self.config.enabled

    def _groups(self, event: str) -> list:
        return self.config.events.get(event, []) if self.is_enabled() else []

    async def run_event(self, event: str, payload: dict[str, Any]) -> HookOutcome:
        """按配置顺序执行某事件的全部 hook 组；任一阻断即返回。"""
        outcome = HookOutcome()
        if event not in SUPPORTED_EVENTS:
            return outcome
        subject = str(payload.get(_EVENT_SUBJECT_KEYS.get(event, ""), ""))
        stdin_data = json.dumps({"event": event, "payload": payload}, ensure_ascii=False)
        for group in self._groups(event):
            if group.matcher:
                try:
                    if not re.search(group.matcher, subject):
                        continue
                except re.error:
                    outcome.failures.append(f"非法 matcher 正则: {group.matcher}")
                    continue
            for hook in group.hooks:
                await self._run_one(event, hook, stdin_data, outcome, subject)
                if outcome.blocked:
                    return outcome
        return outcome

    async def _run_one(
        self,
        event: str,
        hook: HookDefinition,
        stdin_data: str,
        outcome: HookOutcome,
        subject: str,
    ) -> None:
        timeout_ms = hook.timeout_ms or self.config.timeout_ms
        try:
            proc = await asyncio.create_subprocess_exec(
                hook.command,
                *hook.args,
                cwd=str(self.working_dir),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(stdin_data.encode("utf-8")), timeout_ms / 1000)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                outcome.failures.append(f"hook 超时（>{timeout_ms}ms）: {hook.command} ({event})")
                return
        except (OSError, FileNotFoundError) as exc:
            outcome.failures.append(f"hook 启动失败: {hook.command} ({event}): {exc}")
            return

        stdout_bytes = stdout[: self.config.max_output_bytes]
        if proc.returncode == 2:
            # 显式阻断：stderr 作为原因
            outcome.blocked = True
            outcome.reason = stderr.decode("utf-8", errors="replace").strip()[:500] or "hook 阻断"
            return
        if proc.returncode != 0:
            outcome.failures.append(f"hook 退出码 {proc.returncode}: {hook.command} ({event})")
            return

        text = stdout_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            outcome.failures.append(f"hook stdout 非 JSON: {hook.command} ({event})")
            return
        if not isinstance(data, dict):
            outcome.failures.append(f"hook stdout 必须是 JSON 对象: {hook.command} ({event})")
            return
        specific = data.get("hookSpecificOutput") or {}
        if not isinstance(specific, dict):
            specific = {}
        context = specific.get("additionalContext")
        if isinstance(context, str) and context:
            outcome.additional_context.append(context)
        if data.get("continue") is True:
            outcome.continue_turn = True
        decision = specific.get("permissionDecision")
        if decision == "deny":
            outcome.blocked = True
            outcome.reason = str(specific.get("permissionDecisionReason") or f"hook deny ({event}: {subject})")
        elif event in ("PreToolUse", "PermissionRequest") and data.get("continue") is False:
            outcome.blocked = True
            outcome.reason = str(data.get("reason") or "hook 阻断")
