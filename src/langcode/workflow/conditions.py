"""workflow 条件表达式求值器。

支持运算符（按优先级从低到高）：
  or / and（前缀） > not（前缀） > 比较运算符 > 括号

比较运算符：
  contains / eq / ne / gt / lt / startswith / endswith / len_gt / len_lt

引用语法：{step_id} 引用前序步骤输出（字符串）

示例：
  "scan contains 'critical'"
  "scan eq 'PASS' or scan ne 'SKIP'"
  "not (scan contains 'error')"
  "review len_gt 0 and scan contains 'issue'"

设计原则：
- 表达式求值是纯函数（无副作用、无时钟、无随机数），确定性
- 支持 and/or/not 组合与括号分组
- 每个比较运算符返回 bool，组合逻辑短路求值
- 引用不存在或无法比较 时返回 False（不抛异常，fail-closed）
"""

from __future__ import annotations

import re

# {step_id} 引用正则
_REF_RE = re.compile(r"\{([a-zA-Z0-9_-]+)\}")

# 多词运算符（优先匹配，避免被拆成 identifier + identifier）
_MULTI_WORD_OPS = {"len_gt", "len_lt"}


def evaluate_when(expr: str, outputs: dict[str, str]) -> bool:
    """求值 when 表达式，返回 True/False。

    outputs: {step_id: output_text} 前序步骤输出映射
    """
    if not expr or not expr.strip():
        return True  # 空表达式默认执行

    tokens = _tokenize(expr)
    pos = [0]

    result = _parse_or(tokens, pos, outputs)
    if pos[0] != len(tokens):
        raise ValueError(f"表达式解析失败（多余 token at {pos[0]}）: {expr}")
    return result


def _tokenize(expr: str) -> list[str]:
    """词法分析：提取 {ref}、运算符、括号、字符串字面量。"""
    tokens: list[str] = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append("(")
            i += 1
        elif ch == ")":
            tokens.append(")")
            i += 1
        elif ch == "{":
            end = expr.find("}", i)
            if end == -1:
                raise ValueError(f"表达式缺少闭合 }}: {expr}")
            tokens.append(expr[i : end + 1])
            i = end + 1
        elif ch in ("'", '"'):
            # 字符串字面量
            quote = ch
            end = expr.find(quote, i + 1)
            if end == -1:
                raise ValueError(f"字符串未闭合: {expr}")
            tokens.append(expr[i : end + 1])
            i = end + 1
        else:
            # 运算符 or 标识符（优先匹配多词运算符）或数字字面量
            match = re.match(r"[a-zA-Z_]+(_[a-zA-Z_]+)*|[0-9]+", expr[i:])
            if match:
                word = match.group(0)
                tokens.append(word)
                i += len(word)
            else:
                raise ValueError(f"无法识别的 token '{ch}' at {i}: {expr}")
    return tokens


def _parse_or(tokens: list[str], pos: list[int], outputs: dict[str, str]) -> bool:
    """解析 or 表达式（左结合）。"""
    left = _parse_and(tokens, pos, outputs)
    while pos[0] < len(tokens) and tokens[pos[0]] == "or":
        pos[0] += 1
        right = _parse_and(tokens, pos, outputs)
        left = left or right
    return left


def _parse_and(tokens: list[str], pos: list[int], outputs: dict[str, str]) -> bool:
    """解析 and 表达式（左结合）。"""
    left = _parse_not(tokens, pos, outputs)
    while pos[0] < len(tokens) and tokens[pos[0]] == "and":
        pos[0] += 1
        right = _parse_not(tokens, pos, outputs)
        left = left and right
    return left


def _parse_not(tokens: list[str], pos: list[int], outputs: dict[str, str]) -> bool:
    """解析 not 表达式（前缀一元）。"""
    if pos[0] < len(tokens) and tokens[pos[0]] == "not":
        pos[0] += 1
        return not _parse_not(tokens, pos, outputs)
    return _parse_comparison(tokens, pos, outputs)


def _parse_comparison(tokens: list[str], pos: list[int], outputs: dict[str, str]) -> bool:
    """解析比较表达式：operand op operand 或裸操作数（truthy）。

    任一侧引用了不存在的步骤时整体返回 False（fail-closed）：缺失引用
    解析为空串，`ne` 之类「不相等为真」的运算符会把它当成有效比较——
    `{scan} ne 'PASS'` 对缺失的 scan 求值为 True，靠缺失输出放行步骤。
    """
    if pos[0] >= len(tokens):
        return False

    if tokens[pos[0]] == "(":
        pos[0] += 1
        result = _parse_or(tokens, pos, outputs)
        if pos[0] < len(tokens) and tokens[pos[0]] == ")":
            pos[0] += 1
        return result

    missing: list[str] = []
    left = _resolve_token(tokens[pos[0]], outputs, missing)
    pos[0] += 1

    if pos[0] >= len(tokens):
        # 裸操作数：非空字符串为 True（缺失引用解析为空串，自然为 False）
        return bool(left)

    op = tokens[pos[0]]
    if op in ("and", "or", "not", ")", "("):
        # 裸操作数结束（truthy 检查）
        return bool(left)

    pos[0] += 1  # 消费运算符

    if pos[0] >= len(tokens):
        raise ValueError(f"运算符 {op} 缺少右操作数")

    right = _resolve_token(tokens[pos[0]], outputs, missing)
    pos[0] += 1

    if missing:
        return False  # 引用不存在：不做任何比较（fail-closed）
    return _apply_op(op, left, right)


def _resolve_token(token: str, outputs: dict[str, str], missing: list[str]) -> str:
    """将 token 解析为字符串值：{ref} → outputs[ref]，'literal' → literal，
    bare identifier → outputs 中的值（若存在）或原样字符串。

    引用（{ref} 或 bare identifier）不在 outputs 时解析为空串并登记到
    missing——调用方据此跳过比较（fail-closed），与「引用不存在返回
    False」的声明一致。
    """
    if token.startswith("{") and token.endswith("}"):
        ref_id = token[1:-1]
        if ref_id not in outputs:
            missing.append(ref_id)
            return ""
        return outputs[ref_id]
    if len(token) >= 2 and token[0] in ("'", '"') and token[-1] == token[0]:
        return token[1:-1]
    # bare identifier：优先匹配 outputs 中的步骤引用，不存在则为缺失引用
    if token in outputs:
        return outputs[token]
    # 纯数字字面量（分词器已处理）
    if token.isdigit():
        return token
    missing.append(token)
    return ""


def _apply_op(op: str, left: str, right: str) -> bool:
    """应用比较运算符。"""
    if op == "contains":
        return right in left
    if op == "eq":
        return left == right
    if op == "ne":
        return left != right
    if op == "startswith":
        return left.startswith(right)
    if op == "endswith":
        return left.endswith(right)
    if op == "gt":
        try:
            return float(left) > float(right)
        except ValueError:
            return False
    if op == "lt":
        try:
            return float(left) < float(right)
        except ValueError:
            return False
    if op == "len_gt":
        try:
            return len(left) > int(right)
        except ValueError:
            return False
    if op == "len_lt":
        try:
            return len(left) < int(right)
        except ValueError:
            return False
    raise ValueError(f"未知运算符: {op}")
