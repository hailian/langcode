"""workflow 定义 schema（pydantic）与 YAML 校验。

示例：
    name: code-review
    description: 多 agent 代码评审
    inputs:
      target:
        description: 评审目标路径
        default: "."
    steps:
      - id: scan
        type: agent
        agent: explore
        prompt: "扫描 {target} 中的可疑问题，逐行列出"
      - id: review
        type: agent
        agent: reviewer
        parallel_for: scan        # 按 scan 输出逐行 fan-out，{item} 为每行内容
        max_concurrency: 4
        prompt: "复核这一发现并判断真伪：{item}"
      - id: report
        type: agent
        prompt: "把以下复核结论汇总成报告：\n{review}"

语义：
- 引擎按 depends_on 拓扑排序执行（声明顺序只作同级排序的稳定依据）；
  depends_on 可引用任意已声明的步骤，成环在加载期报错
- 输入：未声明的输入名与漏传 required: true 的输入在运行期入口报错；
  其余输入缺省取 default（无 default 为空串）
- type: agent → 派发子代理（默认禁止再派发 task）；type: command → bash 命令
- parallel_for 引用前序步骤输出按非空行拆分，逐项并行执行本步骤
  （parallel_for/skip_if_empty 仍只能引用更早声明的步骤）
- prompt 模板可用 {inputs 名}、{前序 step id}、parallel_for 的 {item}
"""

from __future__ import annotations

import re
from typing import Literal

import pydantic


class WorkflowInput(pydantic.BaseModel):
    description: str = ""
    default: str = ""
    # 必填输入：运行期缺省（调用方未显式传入）即报错，不再一律空串继续——
    # 漏传必填输入的 workflow 此前会带着空串跑完整流程，产出无意义结果
    required: bool = False


class WorkflowStep(pydantic.BaseModel):
    # id 字符集与模板渲染/条件引用统一为 [a-zA-Z0-9_]+：连字符此前被放行，
    # 但 prompt 模板正则不识别——{my-step} 在 prompt 里原样保留、在 when 里
    # 却正常求值，同一引用两种行为。加载期拒绝，不留到运行时静默失效
    id: str = pydantic.Field(pattern=r"^[a-zA-Z0-9_]+$")
    type: Literal["agent", "command"] = "agent"
    prompt: str = ""
    # agent 步骤
    agent: str = "general-purpose"
    # command 步骤
    command: str = ""
    # 步骤超时（毫秒）：command 传给 bash 工具；agent 包 asyncio.wait_for，
    # 超时取消子代理回合（模型卡死/单 turn 无限挂起时的兜底）
    timeout_ms: int = 600_000
    # fan-out
    parallel_for: str | None = None
    max_concurrency: int = pydantic.Field(default=4, ge=1, le=64)
    # 显式依赖：可引用任意已声明步骤（引擎按 depends_on 拓扑排序执行，
    # 不要求声明序）；parallel_for/skip_if_empty 才要求引用更早声明的步骤
    depends_on: list[str] = pydantic.Field(default_factory=list)
    # 条件跳过：引用的前序步骤输出为空则跳过本步骤
    skip_if_empty: str | None = None
    # 条件分支（when）：表达式求值为真时执行本步骤，否则跳过。
    # 支持 {step_id} 引用前序输出，运算符: contains / eq / ne / gt / lt / startswith / endswith / len_gt / len_lt
    # 组合: and / or / not（前缀），括号分组。例如:
    #   "scan contains 'critical'"  → scan 输出含 critical 时执行
    #   "scan eq 'PASS' or scan ne 'SKIP'"  → 逻辑组合
    #   "not (scan contains 'error')"  → 取反分组
    # 当本步骤被跳过时，标记 else 步骤为备选分支（同组 when 取反）
    when: str | None = None
    # 备选分支 id：本步骤 when 为假时执行此步骤（if/else 语义）
    # 备选步骤自身不再求 when（直接执行）
    else_step: str | None = None
    # 顺序循环（loop）：引用前序步骤输出按非空行拆分，逐项**顺序**执行
    # （区别于 parallel_for 的并行 fan-out）。每次迭代可引用 {item}（当前项）
    # 与 {accumulated}（前序迭代累积结果，换行拼接）。适用场景：有状态迭代
    # （逐文件修复并累积进度）、需要顺序依赖的批处理
    loop: str | None = None
    # loop 最大迭代次数（防失控）：超出截断并提示
    max_iterations: int = pydantic.Field(default=50, ge=1, le=500)
    # 错误路由（on_error）：本步骤执行抛异常时路由到此步骤（兜底路径），
    # 而非产出错误文本继续。与 else_step（when 语义路由）互补——
    # else 处理条件分支，on_error 处理执行失败
    on_error: str | None = None


class WorkflowDef(pydantic.BaseModel):
    name: str
    description: str = ""
    inputs: dict[str, WorkflowInput] = pydantic.Field(default_factory=dict)
    steps: list[WorkflowStep] = pydantic.Field(min_length=1)
    # 派生变量（variables）：基于步骤输出计算的中间值，步骤 prompt 可引用 {var_name}
    # 值为模板表达式（{step_id} 引用 + 文本变换），在引用步骤执行前从已完成
    # 步骤输出计算。适用场景：跨步骤传递结构化中间结果（如「critical 计数」）
    # 而不污染 prompt 文本，或复用同一计算避免重复模板
    variables: dict[str, str] = pydantic.Field(default_factory=dict)
    # 步骤产出的汇总报告写入此文件（相对工作目录）；None 只返回文本
    output_file: str | None = None
    # 写入 output_file 的步骤；None = 最后一个 agent 步骤
    output_step: str | None = None

    def validate_graph(self) -> None:
        """结构校验：id 唯一、依赖无环、parallel_for/skip_if_empty 只向前、引用合法。"""
        seen: set[str] = set()
        step_ids = {step.id for step in self.steps}
        # 变量名/输入名与 step id 同字符集（[a-zA-Z0-9_]+，模板渲染既成口径）：
        # 带连字符的名字会被 prompt 模板原样保留（不渲染），加载期拒绝
        ident_re = re.compile(r"^[a-zA-Z0-9_]+$")
        for name in self.variables:
            if not ident_re.match(name):
                raise ValueError(f"变量名 {name!r} 含非法字符（标识符只允许字母/数字/下划线）")
        for name in self.inputs:
            if not ident_re.match(name):
                raise ValueError(f"输入名 {name!r} 含非法字符（标识符只允许字母/数字/下划线）")
        # depends_on 的"必须先跑"边（dep -> step），用于判断引用步骤是否
        # 保证在引用方之前执行：声明序在前 ≠ 执行序在前（拓扑排序可因
        # depends_on 翻转声明序），仅声明序校验会放行"执行时尚未产出"的引用
        must_run_before: dict[str, set[str]] = {}
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"步骤 id 重复: {step.id}")
            if step.parallel_for and step.parallel_for not in seen:
                raise ValueError(f"步骤 {step.id} 的 parallel_for 引用了未在其之前声明的步骤: {step.parallel_for}")
            if step.skip_if_empty and step.skip_if_empty not in seen:
                raise ValueError(f"步骤 {step.id} 的 skip_if_empty 引用了未在其之前声明的步骤: {step.skip_if_empty}")
            if step.type == "agent" and not step.prompt:
                raise ValueError(f"agent 步骤 {step.id} 缺少 prompt")
            if step.type == "command" and not step.command:
                raise ValueError(f"command 步骤 {step.id} 缺少 command")
            # when 表达式语法校验（加载期报错，不留到运行时）
            if step.when:
                try:
                    from langcode.workflow.conditions import evaluate_when

                    evaluate_when(step.when, {})  # 空 outputs 仅验证语法
                except ValueError as exc:
                    raise ValueError(f"步骤 {step.id} 的 when 表达式语法错误: {exc}") from exc
            # else_step/on_error 引用存在性与自引用（加载期报错，不留到运行时）
            # ——旧实现无此校验：typo 的 else_step 在 when 为假时静默什么都不
            # 发生，typo 的 on_error 静默退化为错误文本路径
            for ref_field in ("else_step", "on_error"):
                ref = getattr(step, ref_field)
                if not ref:
                    continue
                if ref == step.id:
                    raise ValueError(f"步骤 {step.id} 的 {ref_field} 不能指向自身")
                if ref not in step_ids:
                    raise ValueError(
                        f"步骤 {step.id} 的 {ref_field} 引用了不存在的步骤: {ref}（可用: {', '.join(sorted(step_ids))}）"
                    )
            seen.add(step.id)
        # depends_on 引用任意已声明步骤（拓扑执行）；成环在加载期报错
        for step in self.steps:
            for dep in step.depends_on:
                if dep == step.id:
                    raise ValueError(f"步骤 {step.id} 的 depends_on 引用了自身")
                if dep not in step_ids:
                    raise ValueError(f"步骤 {step.id} 的 depends_on 引用了不存在的步骤: {dep}")
                must_run_before.setdefault(dep, set()).add(step.id)
        self._check_dependency_cycles()
        # else_step/on_error 必须保证在本步骤之后执行（拓扑序；同级按声明序）：
        # 兜底/备选分支在触发步骤之前执行会被当普通步骤先行跑完——when 为假的
        # 路由落空、on_error 的兜底结果被主循环覆盖，if/else 与错误路由语义
        # 双双失效。声明序在前但 depends_on 使其后于触发步骤的合法（拓扑序判断）
        order_index = {sid: pos for pos, sid in enumerate(self.topological_order())}
        for step in self.steps:
            for ref_field in ("else_step", "on_error"):
                ref = getattr(step, ref_field)
                if ref and order_index[ref] < order_index[step.id]:
                    raise ValueError(
                        f"步骤 {step.id} 的 {ref_field} {ref} 必须在本步骤之后执行"
                        f"（拓扑序；同级按声明序），否则会被先行执行破坏 when/on_error 语义"
                    )
        # parallel_for/skip_if_empty 引用的步骤必须保证在引用方之前执行：
        # 若存在 dep 链使引用方先于被引用方跑步（引用方在拓扑序中被推向后），
        # 运行时被引用方输出为空 → 步骤被静默跳过，加载期直接拒绝
        for step in self.steps:
            for ref in (step.parallel_for, step.skip_if_empty):
                if ref and self._forced_after(step.id, ref, must_run_before):
                    raise ValueError(
                        f"步骤 {step.id} 的引用 {ref} 因 depends_on 拓扑序必然晚于本步骤执行，"
                        f"引用其输出会静默跳过；请调整 depends_on 或引用更早产的步骤"
                    )
        # output_step 引用合法性：加载期报错，而不是运行到落盘才炸
        if self.output_step and self.output_step not in step_ids:
            raise ValueError(f"output_step 引用了不存在的步骤: {self.output_step}（可用: {', '.join(step_ids)}）")

    @staticmethod
    def _forced_after(
        step_id: str, ref: str, must_run_before: dict[str, set[str]]
    ) -> bool:
        """step_id 是否因 depends_on 链必然先于 ref 执行（BFS 沿 dep 边）。"""
        queue = [step_id]
        visited: set[str] = set()
        while queue:
            node = queue.pop(0)
            if node == ref:
                return True
            if node in visited:
                continue
            visited.add(node)
            queue.extend(must_run_before.get(node, ()))
        return False

    def _check_dependency_cycles(self) -> None:
        """Kahn 拓扑遍历检测 depends_on 成环；返回值即拓扑序（供引擎复用）。"""
        order = self.topological_order()
        if len(order) != len(self.steps):
            stuck = [s.id for s in self.steps if s.id not in set(order)]
            raise ValueError(f"步骤依赖成环，无法拓扑排序: {', '.join(stuck)}")

    def topological_order(self) -> list[str]:
        """按 depends_on 拓扑排序；同级保持声明顺序（Kahn + 声明序队列）。"""
        indegree = {step.id: 0 for step in self.steps}
        dependents: dict[str, list[str]] = {step.id: [] for step in self.steps}
        for step in self.steps:
            for dep in step.depends_on:
                if dep != step.id:
                    indegree[step.id] += 1
                    dependents[dep].append(step.id)
        queue = [step.id for step in self.steps if indegree[step.id] == 0]
        order: list[str] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for nxt in dependents[node]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        return order

    def agent_types(self) -> set[str]:
        return {step.agent for step in self.steps if step.type == "agent"}
