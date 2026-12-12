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
- 步骤按声明顺序执行；depends_on 只能引用更早的步骤（线性 DAG）
- type: agent → 派发子代理（默认禁止再派发 task）；type: command → bash 命令
- parallel_for 引用前序步骤输出按非空行拆分，逐项并行执行本步骤
- prompt 模板可用 {inputs 名}、{前序 step id}、parallel_for 的 {item}
"""

from __future__ import annotations

from typing import Literal

import pydantic


class WorkflowInput(pydantic.BaseModel):
    description: str = ""
    default: str = ""


class WorkflowStep(pydantic.BaseModel):
    id: str = pydantic.Field(pattern=r"^[a-zA-Z0-9_-]+$")
    type: Literal["agent", "command"] = "agent"
    prompt: str = ""
    # agent 步骤
    agent: str = "general-purpose"
    # command 步骤
    command: str = ""
    timeout_ms: int = 600_000
    # fan-out
    parallel_for: str | None = None
    max_concurrency: int = pydantic.Field(default=4, ge=1, le=64)
    # 显式依赖（只能是更早声明的步骤）
    depends_on: list[str] = pydantic.Field(default_factory=list)
    # 条件跳过：引用的前序步骤输出为空则跳过本步骤
    skip_if_empty: str | None = None


class WorkflowDef(pydantic.BaseModel):
    name: str
    description: str = ""
    inputs: dict[str, WorkflowInput] = pydantic.Field(default_factory=dict)
    steps: list[WorkflowStep] = pydantic.Field(min_length=1)
    # 步骤产出的汇总报告写入此文件（相对工作目录）；None 只返回文本
    output_file: str | None = None
    # 写入 output_file 的步骤；None = 最后一个 agent 步骤
    output_step: str | None = None

    def validate_graph(self) -> None:
        """结构校验：id 唯一、依赖只向前、parallel_for/agent 引用合法。"""
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"步骤 id 重复: {step.id}")
            for dep in step.depends_on:
                if dep not in seen:
                    raise ValueError(f"步骤 {step.id} 的 depends_on 引用了未在其之前声明的步骤: {dep}")
            if step.parallel_for and step.parallel_for not in seen:
                raise ValueError(f"步骤 {step.id} 的 parallel_for 引用了未在其之前声明的步骤: {step.parallel_for}")
            if step.skip_if_empty and step.skip_if_empty not in seen:
                raise ValueError(f"步骤 {step.id} 的 skip_if_empty 引用了未在其之前声明的步骤: {step.skip_if_empty}")
            if step.type == "agent" and not step.prompt:
                raise ValueError(f"agent 步骤 {step.id} 缺少 prompt")
            if step.type == "command" and not step.command:
                raise ValueError(f"command 步骤 {step.id} 缺少 command")
            seen.add(step.id)
        # output_step 引用合法性：加载期报错，而不是运行到落盘才炸
        step_ids = {step.id for step in self.steps}
        if self.output_step and self.output_step not in step_ids:
            raise ValueError(f"output_step 引用了不存在的步骤: {self.output_step}（可用: {', '.join(step_ids)}）")

    def agent_types(self) -> set[str]:
        return {step.agent for step in self.steps if step.type == "agent"}
