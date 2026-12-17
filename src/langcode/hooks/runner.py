"""进程 hooks 执行器。

事件：SessionStart / UserPromptSubmit / PreToolUse / PostToolUse / Stop。
- stdin 收 JSON {"event", "payload"}；stdout 可输出一个 JSON 对象
- exit code 2 = 显式阻断（deny）
- stdout JSON: {"continue": bool, "reason": str,
    "hookSpecificOutput": {"additionalContext": str, "permissionDecision": "deny|allow"}}
- 非 JSON stdout / 超时 / 非 2 非 0 退出码记录为失败，不中断主流程
- matcher 为正则，匹配事件的主体（工具名 / prompt / 来源）
- Stop 事件：`"continue": true` 即请求补充一轮；附带
  hookSpecificOutput.additionalContext 时作为补充轮的注入上下文，
  未附带则用通用续跑指令（continue 与 context 相互独立，不隐式绑定）
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langcode.config.models import HOOK_EVENTS, HookDefinition, HooksConfig
from langcode.proc_env import sanitized_env
from langcode.proc_util import kill_process_tree

SUPPORTED_EVENTS = HOOK_EVENTS  # 单一事实来源在 config.models（配置加载期即校验事件名）

# 各事件的匹配主体键
_EVENT_SUBJECT_KEYS = {
    "SessionStart": "source",
    "UserPromptSubmit": "prompt",
    "PreToolUse": "tool_name",
    "PostToolUse": "tool_name",
    "Stop": "reason",
}

# exit 2 的「脚本崩溃」判定只认 bash 语法错误的结构化形态：`脚本: 行 N: …`。
# 与显式策略阻断共用退出码——崩溃的钩子不应把全部工具调用拦死（fail-closed
# 误伤），降级为 failure 记录真实错误。
# 注意不再按「Traceback/NameError」等解释器关键字子串降级：解释器自身崩溃的
# 退出码是 1（SyntaxError/NameError/Traceback 均如此，见
# test_hook_python_crash_exit_1_tolerated），走非 0 非 2 失败路径放行——
# exit 2 的 stderr 里出现这些字样只可能是脚本有意写出（deny 理由引用诊断
# 信息、或打印 traceback 后防御性 sys.exit(2)），按子串降级会把显式策略
# 阻断 fail-open 放行。bash 是唯一以退出码 2 报语法错误的解释器，且
# `脚本: 行 N:` 前缀由 bash 自身产出，策略文本极难偶然撞上。
# bash 语法错误形态：`脚本: 行 N: syntax error: ...`（行号任意）。
# bash 报错文案随 LANG 本地化（如 zh_CN 下为「行 N: 语法错误」），
# 故同时匹配英文 `line N: syntax error` 与中文 `行 N: 语法错误`；
# 更稳的方案是给钩子子进程固定 LC_ALL=C，但那会改变钩子自身的输出语言，
# 因此这里按已知 locale 文案做宽匹配。
# 额外匹配 bash 解析类错误（unexpected EOF / unexpected token / syntax error
# 近亲），这些是脚本崩溃而非显式策略阻断——旧正则只匹配 syntax error，
# CI 上 `unexpected EOF while looking for matching` 漏过被误判为阻断。
_BASH_SYNTAX_ERROR_RE = re.compile(
    r": (?:"
    r"line \d+: syntax error"
    r"|\u884c \d+: \u8bed\u6cd5\u9519\u8bef"
    r"|unexpected EOF while looking for matching"
    r"|unexpected token"
    r"|syntax error near"
    r")"
)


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

    def _preexec_resource_limits(self):
        """构造 preexec_fn：在 fork 后的子进程里只做内置资源设置。

        必须避免在子进程内访问 self/config（pydantic 属性读取在 fork
        后的多线程进程里不安全，asyncio 子进程观察器依赖线程）——
        父进程预解析配置值并导入 resource（子进程内 import 在多线程
        fork 后会竞态导入锁），闭包只捕获模块引用与纯数值。
        resource 不可用（非 POSIX 平台）时返回 None（不限制）。
        """
        mem_mb = self.config.max_memory_mb
        cpu_s = self.config.max_cpu_seconds
        try:
            import resource
        except ImportError:
            return None
        if mem_mb is None and cpu_s is None:
            return None

        def _limits() -> None:
            try:
                if mem_mb is not None:
                    resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024,) * 2)
                if cpu_s is not None:
                    # RLIMIT 值必须是整数（float 抛 TypeError 穿透 preexec_fn）
                    resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_s), int(cpu_s)))
            except (ValueError, OSError, OverflowError):
                # 权限不足或非法值（如 hard limit 低于 soft）：放行不阻断
                return

        return _limits

    def _groups(self, event: str) -> list:
        return self.config.events.get(event, []) if self.is_enabled() else []

    async def run_event(self, event: str, payload: dict[str, Any]) -> HookOutcome:
        """按配置顺序执行某事件的全部 hook 组；任一阻断即返回 blocked。

        事件内各 hook 并发执行（受 max_concurrent_hooks 信号量背压）：
        每个 hook 都是独立子进程、默认超时 60s，串行时钩子多时事件循环
        延迟明显；并发把总延迟压到最慢的单个 hook。
        合并语义（与配置顺序一致、确定性）：
        - 任一 hook 阻断 → 整体 blocked，reason 取按配置序第一个阻断者；
          additional_context 全部丢弃——被阻断的工具调用不会消费上下文，
          且阻断后其余 hook 的结果不再采信
        - 无阻断时 additional_context 按 hook 配置序拼接，顺序确定
        """
        outcome = HookOutcome()
        if event not in SUPPORTED_EVENTS:
            return outcome
        subject = str(payload.get(_EVENT_SUBJECT_KEYS.get(event, ""), ""))
        stdin_data = json.dumps({"event": event, "payload": payload}, ensure_ascii=False)
        matched: list[HookDefinition] = []
        for group in self._groups(event):
            if group.matcher:
                try:
                    if not re.search(group.matcher, subject):
                        continue
                except re.error:
                    outcome.failures.append(f"非法 matcher 正则: {group.matcher}")
                    continue
            matched.extend(group.hooks)
        if not matched:
            return outcome
        sem = asyncio.Semaphore(self.config.max_concurrent_hooks)

        async def _run(hook: HookDefinition) -> HookOutcome:
            async with sem:
                return await self._run_one(event, hook, stdin_data, subject)

        # gather 保持 matched 的配置顺序，合并结果顺序因此确定
        partials = await asyncio.gather(*[_run(hook) for hook in matched])
        blocked_reason = ""
        for partial in partials:
            outcome.failures.extend(partial.failures)
            if partial.blocked and not blocked_reason:
                # 按配置序第一个阻断者作为原因
                blocked_reason = partial.reason
        if blocked_reason:
            outcome.blocked = True
            outcome.reason = blocked_reason
            return outcome
        for partial in partials:
            outcome.additional_context.extend(partial.additional_context)
            if partial.continue_turn:
                outcome.continue_turn = True
        return outcome

    async def _run_one(
        self,
        event: str,
        hook: HookDefinition,
        stdin_data: str,
        subject: str,
    ) -> HookOutcome:
        """执行单个 hook，返回该 hook 自己的结果（由 run_event 按序合并）。"""
        outcome = HookOutcome()
        timeout_ms = hook.timeout_ms or self.config.timeout_ms
        try:
            proc = await asyncio.create_subprocess_exec(
                hook.command,
                *hook.args,
                cwd=str(self.working_dir),
                # 与 bash 工具同口径剥离凭据类环境变量（纵深防御；hook 需要
                # 密钥时可从配置文件读取后显式传入）
                env=sanitized_env(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                # 资源上限（POSIX）：失控/恶意 hook 的沙箱防线——内存超限
                # 触发 MemoryError 记为失败（不阻断主流程），CPU 超限 SIGXCPU
                # 终止（退出码 137 附近记为失败）。未配置或平台不支持时为
                # None（无限制）
                preexec_fn=self._preexec_resource_limits(),
                # 独立进程组启动（与 bash 工具同口径）：超时/取消时按进程组
                # 整体回收，hook 派生的后台孙进程不留孤儿
                start_new_session=(sys.platform != "win32"),
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(stdin_data.encode("utf-8")), timeout_ms / 1000)
            except asyncio.TimeoutError:
                kill_process_tree(proc)
                await proc.wait()
                outcome.failures.append(f"hook 超时（>{timeout_ms}ms）: {hook.command} ({event})")
                return outcome
            except asyncio.CancelledError:
                # 回合取消（Esc/Ctrl+C）时 communicate 被取消：旧实现无任何
                # kill——已 spawn 的 hook 进程残留成孤儿（孤儿还会让非 daemon
                # 的子进程 watcher 线程不退出，整个进程无法正常收场）。
                # 按进程组回收后重抛，取消语义不变
                kill_process_tree(proc)
                try:
                    await proc.wait()
                except Exception:  # noqa: BLE001 —— 取消上下文回收失败不掩盖原始取消
                    pass
                raise
        except (OSError, FileNotFoundError) as exc:
            outcome.failures.append(f"hook 启动失败: {hook.command} ({event}): {exc}")
            return outcome

        # stdout 完整解析后再考虑长度：此前按字节先截断再 json.loads，
        # 超限的合法 JSON 必被切成残串记「非 JSON」。communicate 已把输出
        # 读进内存，字节截断并不省内存；超限的失败原因单独标注。
        stdout_text = stdout.decode("utf-8", errors="replace").strip()
        stderr_text = stderr.decode("utf-8", errors="replace")
        if proc.returncode == 2:
            # 崩溃降级只认 bash 语法错误的结构化形态（`脚本: 行 N: …`，见
            # _BASH_SYNTAX_ERROR_RE 注释）：解释器自身崩溃退出码为 1，走下方
            # 非 0 失败路径放行——exit 2 的 stderr 含 Traceback/NameError 等
            # 字样只可能是脚本有意写出（deny 理由引用诊断），按显式阻断处理，
            # 不再 fail-open 降级放行。
            if _BASH_SYNTAX_ERROR_RE.search(stderr_text):
                outcome.failures.append(
                    f"hook 脚本崩溃（降级放行）: {hook.command} ({event}): "
                    f"{stderr_text.strip()[:300]}"
                )
                return outcome
            # 显式阻断：stderr 作为原因
            outcome.blocked = True
            outcome.reason = stderr_text.strip()[:500] or "hook 阻断"
            return outcome
        if proc.returncode != 0:
            outcome.failures.append(f"hook 退出码 {proc.returncode}: {hook.command} ({event})")
            return outcome
        if not stdout_text:
            return outcome
        if len(stdout_text.encode("utf-8")) > self.config.max_output_bytes:
            outcome.failures.append(
                f"hook 输出超过 {self.config.max_output_bytes} 字节: {hook.command} ({event})"
            )
            return outcome
        try:
            data = json.loads(stdout_text)
        except json.JSONDecodeError:
            outcome.failures.append(f"hook stdout 非 JSON: {hook.command} ({event})")
            return outcome
        if not isinstance(data, dict):
            outcome.failures.append(f"hook stdout 必须是 JSON 对象: {hook.command} ({event})")
            return outcome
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
        elif event == "PreToolUse" and data.get("continue") is False:
            outcome.blocked = True
            outcome.reason = str(data.get("reason") or "hook 阻断")
        return outcome
