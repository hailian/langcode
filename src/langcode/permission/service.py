"""权限判定服务与审批 broker。

判定顺序：
1. 配置 deny 规则 → deny（最高优先，任何模式都无法放行）
2. plan 模式只放只读：非只读一律 deny——包括 critical bash（rm -rf /），
   plan 是只读模式，绝不能因"危险命令需确认"而弹出批准入口
3. critical 风险工具 / bash 危险命令模式 → ask（always-ask 门，压过 yolo）
4. yolo 模式 → allow
5. 配置 ask 规则 → ask
6. 配置 allow 规则 → allow
7. 会话级"总是允许"规则（用户批准"总是放行"后写入）→ allow
8. 模式默认策略：build（只读放行，其余 ask）；edit（只读与工作区文件编辑放行，其余 ask）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from langcode.config.models import PermissionConfig, PermissionMode
from langcode.permission.rules import PermissionRules, prefix_tail_has_shell_meta, subject_of
from langcode.tools.base import RiskLevel, SideEffectScope, ToolSpec


class PermissionDecision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass
class DecisionResult:
    decision: PermissionDecision
    reason: str = ""
    rule_id: str | None = None
    # 决策源于 critical always-ask 门（压过 yolo），供 gate 对不可交互
    # broker 做 fail-closed 拦截——该标记不改变决策本身，只描述决策来源
    critical: bool = False


class SessionPermissionRules:
    """会话级规则：用户选择"总是允许"后累积，会话生命周期内生效。

    TTL：config.permission.session_rules_ttl_seconds 有限值时，规则在授予
    N 秒后自动失效（长期会话下规则累积放大授权的风险化解；None=永不过期）。
    内部按工具名索引（dict[tool_name, list[pattern]]）：match 只扫当前
    工具的规则，不再遍历全部条目——此前线性扫 list，多次"总是允许"
    后条目累积，每条工具调用 O(n) 匹配。
    """

    def __init__(self, ttl_seconds: int | None = None) -> None:
        # 按工具名索引：list[(pattern, 授予时刻)]，match 只扫当前工具的规则
        self._by_tool: dict[str, list[tuple[str, float]]] = {}
        self._ttl_seconds = ttl_seconds

    def grant(self, tool_name: str, args: dict[str, Any]) -> None:
        subject = subject_of(tool_name, args)
        pattern = f"{subject}*"
        entries = self._by_tool.setdefault(tool_name, [])
        if any(entry[0] == pattern for entry in entries):
            return  # 同模式重复批准：保留首次授予时刻（TTL 从首次计起）
        import time

        entries.append((pattern, time.monotonic() if self._ttl_seconds is not None else 0.0))

    def match(self, tool_name: str, args: dict[str, Any]) -> bool:
        subject = subject_of(tool_name, args)
        import time

        now = time.monotonic() if self._ttl_seconds is not None else 0.0
        for pattern, granted_at in self._by_tool.get(tool_name, []):
            if self._ttl_seconds is not None and now - granted_at > self._ttl_seconds:
                continue  # 已过期：TTL 到期后不再命中（保留条目供 /permissions 展示）
            if pattern.endswith("*") and subject.startswith(pattern[:-1]):
                # 与配置规则同一防线：前缀之外拼 shell 操作符的命令不再放行
                if not prefix_tail_has_shell_meta(subject[len(pattern) - 1:]):
                    return True
                continue
            if pattern == subject:
                return True
        return False

    def list_entries(self) -> list[tuple[str, str]]:
        """列出未过期规则（tool, pattern）；过期规则过滤掉（展示口径与判定一致）。"""
        import time

        now = time.monotonic() if self._ttl_seconds is not None else 0.0
        entries: list[tuple[str, str]] = []
        for tool_name, rules in self._by_tool.items():
            for pattern, granted_at in rules:
                if self._ttl_seconds is not None and now - granted_at > self._ttl_seconds:
                    continue
                entries.append((tool_name, pattern))
        return entries


class PermissionService:
    def __init__(
        self,
        config: PermissionConfig | None = None,
        mode: PermissionMode = "build",
        session_rules: SessionPermissionRules | None = None,
        working_dir: Path | str | None = None,
    ) -> None:
        config = config or PermissionConfig()
        self.mode = mode
        # 工作目录（可选）：edit 模式判定「工作区文件编辑」放行时校验目标
        # 路径是否在工作目录内——未注入时行为不变（嵌入方向后兼容）
        self.working_dir = Path(working_dir) if working_dir is not None else None
        self.rules = PermissionRules(config.allow, config.ask, config.deny)
        self.session_rules = session_rules or SessionPermissionRules(
            ttl_seconds=config.session_rules_ttl_seconds
        )
        self.critical_bash_patterns = list(config.critical_bash_patterns)
        self.param_rules = config.param_rules

    def _is_outside_workspace(self, tool_name: str, args: dict[str, Any]) -> bool:
        """写入目标是否在工作目录之外（working_dir 未注入时不校验，返回 False）。"""
        if self.working_dir is None:
            return False
        subject = subject_of(tool_name, args)
        if not subject:
            return False
        path = Path(subject).expanduser()
        if not path.is_absolute():
            path = self.working_dir / path
        try:
            path.resolve().relative_to(self.working_dir.resolve())
        except (OSError, ValueError):
            # resolve 失败（超长/非法路径）按在外处理：fail-closed 落到确认
            return True
        return False

    def _param_rule_hit(self, spec: ToolSpec, args: dict[str, Any], action: str) -> str | None:
        """参数级规则命中：返回命中的规则描述（按声明序，首个该 action 命中者）。

        param 缺失或非字符串时不命中——不能基于不存在的入参值判定；
        value 尾随 * 为前缀匹配，否则精确匹配。
        """
        for rule in self.param_rules.rules:
            if rule.action != action:
                continue
            if rule.tool not in ("*", spec.name):
                continue
            value = args.get(rule.param)
            if not isinstance(value, str):
                continue
            if rule.value.endswith("*"):
                if not value.startswith(rule.value[:-1]):
                    continue
            elif value != rule.value:
                continue
            return f"{rule.tool}:{rule.param}={rule.value}"
        return None

    def _critical_bash_hit(self, tool_name: str, args: dict[str, Any]) -> str | None:
        """bash 命令命中危险模式（不可逆/系统级操作）时返回命中的模式串。

        忽略大小写。含空白的模式（如 ``rm -rf /``）按子串匹配；模式以路径
        字符（``/`` 或 ``~``）结尾时，匹配后要求命令边界（空白/行尾/shell
        操作符），防止 ``rm -rf /`` 误命中 ``rm -rf /tmp``、``rm -rf ~``
        误命中 ``rm -rf ~/backup`` 等安全命令。其他模式（如 ``dd if=``、
        ``chmod -R 777 /``）子串命中即算——其后的参数本身就是危险目标。
        单词模式（如 ``halt``）按词边界匹配——``echo halted`` 不再误报；
        含标点的**前缀模式**（如 ``mkfs.``、``of=/dev/``、``dd if=``）按
        前缀匹配——其后接字母/数字即危险目标（``mkfs.ext4 /dev/sda``），
        词边界负向字符类含 ``.``/``/`` 会让这类模式永远匹配不上。
        配置可覆盖默认列表；命中即升级为 critical always-ask。
        """
        if tool_name != "bash" or not self.critical_bash_patterns:
            return None
        command = str(args.get("command", "")).lower()
        # 空白归一化：多空格/tab 分隔的变体（`rm  -rf /`、`rm\t-rf /`）不再
        # 逃过字面子串匹配；归一化只收紧命中面——边界判断同样基于归一化文本
        command = " ".join(command.split())
        for pattern in self.critical_bash_patterns:
            needle = pattern.lower()
            if " " in needle:
                needs_boundary = needle.endswith("/") or needle.endswith("~")
                idx = command.find(needle)
                while idx != -1:
                    if not needs_boundary:
                        return pattern
                    end = idx + len(needle)
                    # 匹配后必须是命令边界：行尾、空白或 shell 操作符
                    if end >= len(command) or command[end] in " \t\n\r;&|`$()<>":
                        return pattern
                    idx = command.find(needle, idx + 1)
            elif any(c in needle for c in "./=:-"):
                # 前缀模式：模式本身就是前缀（如 mkfs. / of=/dev/ / dd if= /
                # > /dev/sd），其后跟字母/数字/路径符即视为命中——这就是
                # 它要匹配的危险目标。纯标点无意义，要求后随词字符。
                if re.search(rf"{re.escape(needle)}[a-z0-9~/]", command):
                    return pattern
            elif re.search(rf"(?<![a-z0-9_/.-]){re.escape(needle)}(?![a-z0-9_/.-])", command):
                return pattern
        return None

    def check(self, spec: ToolSpec, args: dict[str, Any], mode: PermissionMode | None = None) -> DecisionResult:
        mode = mode or self.mode
        # 1. deny 规则最高优先
        deny_rule = self.rules.match_deny(spec.name, args)
        if deny_rule:
            return DecisionResult(PermissionDecision.DENY, f"命中 deny 规则: {deny_rule}", deny_rule)
        # 1b. 参数级 deny：紧随内容 deny 之后（两者语义等价：任何模式不可绕过）；
        # 同内容规则前缀语义——param value 尾随 * 为前缀匹配，否则精确
        param_deny = self._param_rule_hit(spec, args, "deny")
        if param_deny:
            return DecisionResult(PermissionDecision.DENY, f"命中参数 deny 规则: {param_deny}", param_deny)
        # 2. plan 模式只放只读，必须先于 critical 判断：critical bash 如
        # rm -rf / 在 plan 下不得退化为"需要确认"，必须直接 deny
        if mode == "plan":
            if spec.plan_allowed:
                return DecisionResult(PermissionDecision.ALLOW, "plan 模式放行只读工具")
            return DecisionResult(PermissionDecision.DENY, f"plan 模式禁止 {spec.name}（非只读）")
        # 3. critical：工具声明 critical，或 bash 命中危险命令模式（都压过 yolo）
        if spec.risk_level == RiskLevel.CRITICAL:
            return DecisionResult(
                PermissionDecision.ASK, f"{spec.name} 属 critical 风险，需要确认", critical=True
            )
        critical_hit = self._critical_bash_hit(spec.name, args)
        if critical_hit:
            return DecisionResult(
                PermissionDecision.ASK,
                f"bash 命令命中危险操作模式「{critical_hit}」，即使 yolo 也需要确认",
                critical=True,
            )
        # 4. yolo 直通（参数 deny 在第 1b 步已拦，参数 ask/allow 同内容规则位次）
        if mode == "yolo":
            return DecisionResult(PermissionDecision.ALLOW, "yolo 模式放行")
        # 5. ask 规则
        ask_rule = self.rules.match_ask(spec.name, args)
        if ask_rule:
            return DecisionResult(PermissionDecision.ASK, f"命中 ask 规则: {ask_rule}", ask_rule)
        param_ask = self._param_rule_hit(spec, args, "ask")
        if param_ask:
            return DecisionResult(PermissionDecision.ASK, f"命中参数 ask 规则: {param_ask}", param_ask)
        # 6. allow 规则
        allow_rule = self.rules.match_allow(spec.name, args)
        if allow_rule:
            return DecisionResult(PermissionDecision.ALLOW, f"命中 allow 规则: {allow_rule}", allow_rule)
        param_allow = self._param_rule_hit(spec, args, "allow")
        if param_allow:
            return DecisionResult(PermissionDecision.ALLOW, f"命中参数 allow 规则: {param_allow}", param_allow)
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
            # 文件编辑类（workspace 副作用且非 bash）自动放行；但目标在工作
            # 目录之外时必须确认——「工作区文件编辑」的授权不覆盖 /etc/...、
            # ~/.bashrc 等外部路径（fs 工具自身只有文本警告不拦截，闸门是
            # 唯一拦截点；未注入 working_dir 时不校验，行为不变）
            if spec.side_effect_scope == SideEffectScope.WORKSPACE:
                if self._is_outside_workspace(spec.name, args):
                    return DecisionResult(
                        PermissionDecision.ASK,
                        f"edit 模式下 {spec.name} 的目标在工作目录之外，需要确认",
                    )
                return DecisionResult(PermissionDecision.ALLOW, "edit 模式放行工作区文件编辑")
            return DecisionResult(PermissionDecision.ASK, f"edit 模式下 {spec.name} 需要确认")
        return DecisionResult(PermissionDecision.ASK, f"未知模式 {mode}，默认需要确认")
