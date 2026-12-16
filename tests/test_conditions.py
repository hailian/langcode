"""workflow 条件表达式求值器测试。"""

from langcode.workflow.conditions import evaluate_when


def test_contains():
    assert evaluate_when("scan contains 'critical'", {"scan": "found critical issue"}) is True
    assert evaluate_when("scan contains 'critical'", {"scan": "no issues"}) is False


def test_eq_ne():
    assert evaluate_when("status eq 'PASS'", {"status": "PASS"}) is True
    assert evaluate_when("status eq 'PASS'", {"status": "FAIL"}) is False
    assert evaluate_when("status ne 'SKIP'", {"status": "PASS"}) is True
    assert evaluate_when("status ne 'SKIP'", {"status": "SKIP"}) is False


def test_gt_lt_numeric():
    assert evaluate_when("count gt 5", {"count": "10"}) is True
    assert evaluate_when("count gt 5", {"count": "3"}) is False
    assert evaluate_when("count lt 5", {"count": "3"}) is True
    assert evaluate_when("count lt 5", {"count": "10"}) is False


def test_startswith_endswith():
    assert evaluate_when("msg startswith 'ERROR'", {"msg": "ERROR: disk full"}) is True
    assert evaluate_when("msg startswith 'ERROR'", {"msg": "WARN: low disk"}) is False
    assert evaluate_when("msg endswith '.py'", {"msg": "test.py"}) is True
    assert evaluate_when("msg endswith '.py'", {"msg": "test.js"}) is False


def test_len_gt_len_lt():
    assert evaluate_when("output len_gt 100", {"output": "x" * 101}) is True
    assert evaluate_when("output len_gt 100", {"output": "x" * 50}) is False
    assert evaluate_when("output len_lt 10", {"output": "short"}) is True
    assert evaluate_when("output len_lt 10", {"output": "very long output"}) is False


def test_and_or_not():
    assert evaluate_when("a contains 'x' and b contains 'y'", {"a": "xy", "b": "yz"}) is True
    assert evaluate_when("a contains 'x' and b contains 'y'", {"a": "xy", "b": "no"}) is False
    assert evaluate_when("a contains 'x' or b contains 'y'", {"a": "no", "b": "yes"}) is True
    assert evaluate_when("a contains 'x' or b contains 'y'", {"a": "no", "b": "no"}) is False
    assert evaluate_when("not (a contains 'error')", {"a": "all good"}) is True
    assert evaluate_when("not (a contains 'error')", {"a": "has error"}) is False


def test_precedence():
    """and 优先于 or：a or b and c 等价于 a or (b and c)。"""
    # bare identifier truthiness = non-empty string
    assert evaluate_when("a or b and c", {"a": "", "b": "yes", "c": "yes"}) is True   # F or (T and T) = T
    assert evaluate_when("a or b and c", {"a": "", "b": "yes", "c": ""}) is False    # F or (T and F) = F
    assert evaluate_when("a or b and c", {"a": "yes", "b": "", "c": ""}) is True    # T or ... = T


def test_parenthesized_grouping():
    assert evaluate_when("(a or b) and c", {"a": "", "b": "yes", "c": "yes"}) is True   # (F or T) and T = T
    assert evaluate_when("(a or b) and c", {"a": "", "b": "", "c": "yes"}) is False   # (F or F) and T = F
    assert evaluate_when("(a and b) or c", {"a": "yes", "b": "", "c": "yes"}) is True  # (T and F) or T = T
    assert evaluate_when("(a and b) or c", {"a": "yes", "b": "", "c": ""}) is False   # (T and F) or F = F


def test_missing_ref_returns_false():
    """引用不存在的 step_id 时返回 False（fail-closed，不抛异常）。"""
    assert evaluate_when("missing contains 'x'", {"other": "data"}) is False


def test_ne_with_missing_reference_is_false():
    """回归（fail-closed）：ne 对缺失引用返回 False 而非 True。

    此前缺失引用解析为空串参与比较，`{scan} ne 'PASS'` → '' != 'PASS' → True
    ——靠缺失输出放行步骤，docstring「引用不存在返回 False」对 ne 不成立。
    """
    # 缺失引用（{} 显式与裸标识符两种写法）：所有比较一律 False
    assert evaluate_when("{scan} ne 'PASS'", {}) is False
    assert evaluate_when("scan ne 'PASS'", {"other": "data"}) is False
    assert evaluate_when("{scan} eq ''", {}) is False  # 缺失 ≠ 空输出
    assert evaluate_when("{scan} startswith 'P'", {}) is False
    # 引用存在时 ne 正常工作
    assert evaluate_when("{scan} ne 'PASS'", {"scan": "SKIP"}) is True
    assert evaluate_when("{scan} ne 'PASS'", {"scan": "PASS"}) is False
    # 双侧字面量比较不受影响
    assert evaluate_when("'a' ne 'b'", {}) is True
    # 步骤产出空串（在 outputs 中存在）不算缺失：ne 正常比较
    assert evaluate_when("{scan} ne 'PASS'", {"scan": ""}) is True


def test_empty_expr_defaults_true():
    assert evaluate_when("", {"x": "y"}) is True
    assert evaluate_when("   ", {"x": "y"}) is True


def test_nested_not():
    assert evaluate_when("not not a", {"a": "yes"}) is True
    assert evaluate_when("not not a", {"a": ""}) is False


def test_syntax_error_raises():
    import pytest

    with pytest.raises(ValueError, match="右操作数"):
        evaluate_when("a contains", {"a": "x"})
    with pytest.raises(ValueError, match="闭合"):
        evaluate_when("a contains 'unclosed", {"a": "x"})
    with pytest.raises(ValueError, match="未知运算符"):
        evaluate_when("a frobnicate 'x'", {"a": "x"})


def test_realistic_workflow_condition():
    """真实场景：lint 扫描发现 critical 问题时走修复分支，否则走报告分支。"""
    outputs = {"lint": "CRITICAL: null pointer in auth.py\nWARN: unused import"}
    assert evaluate_when("lint contains 'CRITICAL'", outputs) is True
    assert evaluate_when("lint eq 'CLEAN'", outputs) is False
    # 组合条件：有 critical 或有 warning 时走详细报告
    assert evaluate_when("lint contains 'CRITICAL' or lint contains 'WARN'", outputs) is True
    # 取反：无 error 时走快速通过
    assert evaluate_when("not (lint contains 'CRITICAL')", {"lint": "all good"}) is True


def test_brace_syntax():
    """显式 {step_id} 引用语法与裸标识符等价。"""
    assert evaluate_when("{scan} contains 'critical'", {"scan": "found critical issue"}) is True
    assert evaluate_when("scan contains 'critical'", {"scan": "found critical issue"}) is True
