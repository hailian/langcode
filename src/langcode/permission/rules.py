"""权限规则匹配：`tool` / `tool:content`（精确或尾部 `*` 前缀匹配）。"""

from __future__ import annotations

from typing import Any


def subject_of(tool_name: str, args: dict[str, Any]) -> str:
    """从工具入参提取规则匹配主体（参照 ZCode rule-matching）。"""
    for key in ("command", "url", "file_path", "path", "pattern"):
        value = args.get(key)
        if isinstance(value, str):
            return value
    return ""


def match_rule(rule: str, tool_name: str, args: dict[str, Any]) -> bool:
    """判断一条规则是否命中当前工具调用。

    规则形态：
    - ``bash``           —— 工具级：命中该工具任意调用
    - ``bash:git status`` —— 精确内容匹配
    - ``bash:git *``      —— 前缀匹配（尾随 * 表示任意后缀）
    - ``bash:*``          —— 等价工具级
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
        return subject.startswith(content[:-1])
    return subject == content


class PermissionRules:
    """一组规则（allow / ask / deny 三张表）。"""

    def __init__(self, allow: list[str] | None = None, ask: list[str] | None = None, deny: list[str] | None = None) -> None:
        self.allow = list(allow or [])
        self.ask = list(ask or [])
        self.deny = list(deny or [])

    def first_match(self, rules: list[str], tool_name: str, args: dict[str, Any]) -> str | None:
        for rule in rules:
            if match_rule(rule, tool_name, args):
                return rule
        return None

    def match_allow(self, tool_name: str, args: dict[str, Any]) -> str | None:
        return self.first_match(self.allow, tool_name, args)

    def match_ask(self, tool_name: str, args: dict[str, Any]) -> str | None:
        return self.first_match(self.ask, tool_name, args)

    def match_deny(self, tool_name: str, args: dict[str, Any]) -> str | None:
        return self.first_match(self.deny, tool_name, args)
