"""权限规则匹配：`tool` / `tool:content`（精确或尾部 `*` 前缀匹配）。

前缀匹配带 shell 元字符防护：规则 ``bash:git *`` 不再命中
``git status; rm -rf /`` 这类在前缀之外拼接 shell 操作符的命令，
防止 allow/会话放行被借道放大。

deny 规则不受该防护约束：deny 是最严判定，前缀命中即拒绝——元字符
尾部的拼接命令若逃出 deny，会在 yolo 下直通放行，等于绕过用户显式
禁止（正确方向是宁可多拒）。allow/ask 保持保守不命中（落入更低优先
级判定，如 ask），精确匹配不受影响。
"""

from __future__ import annotations

from typing import Any

# 前缀匹配的剩余部分出现这些操作符即视为不匹配（命令拼接/替换/重定向借道）
# 含 `$(` 命令替换、`${` 参数展开（展开结果可携带任意命令片段）、`` ` `` 反引号
SHELL_META_CHARS = (";", "&&", "||", "|", "&", "`", "$(", "${", "\n", ">", "<", "$IFS")


def prefix_tail_has_shell_meta(tail: str) -> bool:
    return any(meta in tail for meta in SHELL_META_CHARS)


_DEFAULT_SUBJECT_KEYS = ("command", "url", "file_path", "path", "pattern")
# 搜索类工具的主参数是 pattern（path 只是搜索范围限定），规则主体应取 pattern，
# 否则 `glob:*.py` 这类规则实际拿目录 path 对比、永不按预期命中
_SUBJECT_KEYS_BY_TOOL = {
    "glob": ("command", "pattern", "path"),
    "grep": ("command", "pattern", "path"),
}


def subject_of(tool_name: str, args: dict[str, Any]) -> str:
    """从工具入参提取规则匹配主体（按工具选择主参数键序）。"""
    for key in _SUBJECT_KEYS_BY_TOOL.get(tool_name, _DEFAULT_SUBJECT_KEYS):
        value = args.get(key)
        if isinstance(value, str):
            return value
    return ""


def match_rule(rule: str, tool_name: str, args: dict[str, Any], *, meta_tail_matches: bool = False) -> bool:
    """判断一条规则是否命中当前工具调用。

    规则形态：
    - ``bash``           —— 工具级：命中该工具任意调用
    - ``bash:git status`` —— 精确内容匹配
    - ``bash:git *``      —— 前缀匹配（尾随 * 表示任意后缀；剩余部分含 shell
      操作符时默认不命中，见模块 docstring）
    - ``bash:*``          —— 等价工具级

    meta_tail_matches：前缀之外含 shell 元字符的尾部是否仍算命中。
    deny 表传 True（前缀命中即拒绝，防拼接逃逸）；allow/ask/会话放行
    保持默认 False（不命中，落入更低优先级判定）。
    """
    rule = rule.strip()
    if ":" in rule:
        rule_tool, _, content = rule.partition(":")
        rule_tool = rule_tool.strip()
        content = content.strip()
    else:
        rule_tool, content = rule, "*"
    if rule_tool != "*" and rule_tool != tool_name:
        return False
    if content in ("*", ""):
        return True
    subject = subject_of(tool_name, args)
    if content.endswith("*"):
        prefix = content[:-1]
        if not subject.startswith(prefix):
            return False
        if meta_tail_matches:
            return True
        return not prefix_tail_has_shell_meta(subject[len(prefix):])
    return subject == content


class PermissionRules:
    """一组规则（allow / ask / deny 三张表）。"""

    def __init__(self, allow: list[str] | None = None, ask: list[str] | None = None, deny: list[str] | None = None) -> None:
        self.allow = list(allow or [])
        self.ask = list(ask or [])
        self.deny = list(deny or [])

    def first_match(self, rules: list[str], tool_name: str, args: dict[str, Any], *, meta_tail_matches: bool = False) -> str | None:
        for rule in rules:
            if match_rule(rule, tool_name, args, meta_tail_matches=meta_tail_matches):
                return rule
        return None

    def match_allow(self, tool_name: str, args: dict[str, Any]) -> str | None:
        return self.first_match(self.allow, tool_name, args)

    def match_ask(self, tool_name: str, args: dict[str, Any]) -> str | None:
        return self.first_match(self.ask, tool_name, args)

    def match_deny(self, tool_name: str, args: dict[str, Any]) -> str | None:
        # deny 不受元字符防护约束：前缀命中即拒绝，防止拼接命令逃过显式禁止
        return self.first_match(self.deny, tool_name, args, meta_tail_matches=True)
