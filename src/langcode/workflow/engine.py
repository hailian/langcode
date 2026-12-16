"""workflow 引擎：模板渲染、依赖顺序、fan-out 并行、子代理/命令步骤执行。"""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from langcode.config.models import langcodeConfig
from langcode.permission.broker import DenyAllBroker, SerializedApprovalBroker
from langcode.permission.pipeline import PermissionGate
from langcode.permission.service import PermissionService
from langcode.subagent.profile import AgentProfile
from langcode.subagent.runner import SubagentRunner
from langcode.tools.base import ToolContext
from langcode.tools.registry import ToolRegistry
from langcode.workflow.schema import WorkflowDef, WorkflowStep

# fan-out 步骤的 {item} 与行拆分
TemplateRenderer = Callable[[str, dict[str, str]], str]
StepEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]  # (kind, payload)


@dataclass
class WorkflowResult:
    workflow: str
    outputs: dict[str, str] = field(default_factory=dict)  # step_id -> 输出
    skipped: list[str] = field(default_factory=list)
    # 结构化失败记录（step_id -> 失败原因）：失败步骤的「错误: …」文本仍保留在
    # outputs 供诊断，但下游判定（skip_if_empty/when 条件/final_report/output_file）
    # 以本表为准——错误文本不再冒充有效输出（缺点 22 字符串协议收敛）
    failures: dict[str, str] = field(default_factory=dict)
    final_report: str = ""

    def get(self, step_id: str) -> str:
        return self.outputs.get(step_id, "")

    def is_failed(self, step_id: str) -> bool:
        return step_id in self.failures


def render_template(template: str, values: dict[str, str]) -> str:
    """渲染 {key} 模板；不识别的占位符保留原样（避免 format 对花括号炸掉）。"""

    def _replace(match: re.Match) -> str:
        key = match.group(1)
        return values.get(key, match.group(0))

    return re.sub(r"\{([a-zA-Z0-9_]+)\}", _replace, template)


# 插值进后续步骤 prompt 的单值长度上限：前序输出全文注入会随步骤级联放大，
# 可能撑爆模型窗口（压缩只作用于会话消息，不管 workflow prompt）
MAX_INTERP_CHARS = 20_000

# fan-out 步骤输出拼接总量上限：每项经 clip_value 已限 20K，但 max_fanout_items
# 默认 50，拼接仍可达 1M 字符——存进 result.outputs 后无界的值会占用内存、
# final_report 全量打印终端（无流式）等场景直接输出；总量封顶防级联放大
MAX_FANOUT_TOTAL_CHARS = 100_000


def clip_value(value: str) -> str:
    if len(value) <= MAX_INTERP_CHARS:
        return value
    return value[:MAX_INTERP_CHARS] + f"\n…[内容超过 {MAX_INTERP_CHARS} 字符，注入模板时已截断]"


def build_interp_values(values: dict[str, str], extra: dict[str, str] | None = None) -> dict[str, str]:
    """汇总模板插值来源（inputs + 前序输出 + fan-out item）并逐值裁剪。"""
    merged = dict(values)
    if extra:
        merged.update(extra)
    return {key: clip_value(v) if isinstance(v, str) else v for key, v in merged.items()}


def split_fanout_items(output: str) -> list[str]:
    """把前序步骤输出按非空行拆分为 fan-out 项。"""
    return [line.strip() for line in output.splitlines() if line.strip()]


_EXIT_CODE_RE = re.compile(r"^\[exit code: -?\d+\]\s*$")
# run_tool 的截断说明（附在输出尾部，可能盖在 exit code 行之后）。
# 文案必须与 tools/base._truncate 的真实输出一致（"…[输出已截断：原始 N 字符 …]"）
# ——旧正则找英文 "output was truncated"，生产中永不命中，截断时 exit code 行剥不掉
_TRUNCATION_NOTICE_RE = re.compile(r"^…\[输出已截断[：:]")


def strip_exit_code(output: str) -> str:
    """去掉 command 输出尾部的 [exit code: N] 行（skip/fanout 判断与产出文件用）。

    截断场景下 _truncate 把说明附在 exit code 行之后：仅当说明底下确实
    压着 exit code 行时一并剥掉，否则保留截断信息。
    """
    lines = output.splitlines()
    if lines and _TRUNCATION_NOTICE_RE.match(lines[-1].strip()) and len(lines) > 1:
        if _EXIT_CODE_RE.match(lines[-2].strip()):
            lines.pop()  # 剥截断说明
    while lines and _EXIT_CODE_RE.match(lines[-1].strip()):
        lines.pop()
    return "\n".join(lines).strip()


class WorkflowEngine:
    """按 depends_on 拓扑序执行步骤（声明顺序作为同级稳定排序）。"""

    def __init__(
        self,
        config: langcodeConfig,
        registry: ToolRegistry,
        profiles: dict[str, AgentProfile],
        working_dir: Any,
        approval_broker: Any = None,
        parent_mode: str = "build",
        model_factory: Any = None,
        on_step_event: StepEventCallback | None = None,
        permission_service: Any | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.profiles = profiles
        self.working_dir = working_dir
        self.approval_broker = approval_broker
        self.parent_mode = parent_mode
        self.model_factory = model_factory
        self.on_step_event = on_step_event
        # command 步骤与子代理一样过权限闸门：无 broker 时退化为全拒（宁拒勿放）；
        # broker 包串行壳——fan-out 并发项同时需要确认时逐个弹层，避免交互提示互踩
        raw_broker = approval_broker or DenyAllBroker()
        self.approval_broker = SerializedApprovalBroker(raw_broker)
        # 权限服务优先复用调用方（REPL）的活动实例：会话级「总是允许」对 workflow
        # 生效，workflow 内新批准的 always 也写回主服务而非随一次性服务丢弃；
        # headless（CLI 子命令等）无注入时退化为一次性服务
        self.permission_service = permission_service or PermissionService(
            config=config.permission, mode=parent_mode, working_dir=working_dir
        )
        self.gate = PermissionGate(self.permission_service, self.approval_broker).check

    async def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.on_step_event:
            await self.on_step_event(kind, payload)

    async def _notify_cleanup_failure(self, message: str) -> None:
        """子代理检查点清理失败的步骤事件通道（不静默吞掉）。"""
        await self._emit("step_error", {"message": message})

    def _compute_variables(self, workflow: WorkflowDef, outputs: dict[str, str]) -> dict[str, str]:
        """计算派生变量：从已完成步骤输出按声明序渲染变量表达式。

        变量值为模板表达式（{step_id} 或先声明变量名引用 + 文本），引用
        步骤未产出时变量值为空串（不阻塞流程）。变量之间按声明序可互相
        引用：后声明的变量可引用先声明的变量（从已算出的 computed 解析）。
        旧实现只传 outputs——变量引用变量时占位符原样保留，与 CHANGELOG
        「前声明的可被后声明引用」的声称不符（docstring 此前还自相矛盾：
        同句先写「变量之间不互相引用」又写「可被引用」）。
        """
        computed: dict[str, str] = {}
        for var_name, expr in workflow.variables.items():
            computed[var_name] = render_template(expr, {**outputs, **computed})
        return computed

    async def _execute_shaped(
        self,
        step: WorkflowStep,
        workflow: WorkflowDef,
        values: dict[str, str],
        outputs: dict[str, str],
        parent_ctx: ToolContext,
    ) -> tuple[str | None, str | None]:
        """步骤本体统一执行入口（fan-out / loop / 单步三形态），返回 (输出, 首个失败)。

        输出为 None 表示无 fan-out/循环项（调用方记 skipped 并发 step_skip）；
        first_error 非 None 表示 fan-out 任一项或 loop 任一迭代失败（已按
        既有语义转错误文本内联在输出里，调用方可据 on_error 决定是否整体
        路由）。单步失败以异常上抛，由调用方承接（无 on_error 时转错误文本，
        行为与旧版一致）。
        """
        template = step.prompt if step.type == "agent" else step.command
        step_vars = self._compute_variables(workflow, outputs)
        if step.parallel_for:
            items = split_fanout_items(outputs.get(step.parallel_for, ""))
            if not items:
                return None, None
            max_items = self.config.workflow.max_fanout_items
            truncation_note = ""
            if len(items) > max_items:
                truncation_note = f"…[fan-out 项数 {len(items)} 超过上限 {max_items}，已截断；请收紧前序步骤输出]"
                items = items[:max_items]
            sem = asyncio.Semaphore(step.max_concurrency)

            async def run_item(idx: int, item: str) -> str:
                async with sem:
                    local_values = build_interp_values(
                        values, {**outputs, **step_vars, "item": item, "item_index": str(idx)}
                    )
                    task = render_template(template, local_values)
                    return await self._execute_with_retry(step, task, parent_ctx)

            # 单项失败不拖垮整步：异常转为该项的错误文本，汇总步骤可见
            outcomes = await asyncio.gather(
                *[run_item(i, item) for i, item in enumerate(items)], return_exceptions=True
            )
            sections: list[str] = []
            first_error: str | None = None
            for i, out in enumerate(outcomes):
                if isinstance(out, BaseException):
                    err_repr = f"{type(out).__name__}: {out}"
                    sections.append(f"### 项 {i}\n错误: {err_repr}")
                    if first_error is None:
                        first_error = err_repr
                else:
                    sections.append(f"### 项 {i}\n{out}")
            joined = "\n\n".join(sections)
            # 拼接总量封顶：逐项有上限但项数放大仍可产出超大输出，
            # 封顶防级联放大（见 MAX_FANOUT_TOTAL_CHARS 注释）
            if len(joined) > MAX_FANOUT_TOTAL_CHARS:
                included = joined[:MAX_FANOUT_TOTAL_CHARS].count("### 项")
                kept = included if included else 1
                joined = (
                    joined[:MAX_FANOUT_TOTAL_CHARS]
                    + f"\n…[fan-out 输出超过 {MAX_FANOUT_TOTAL_CHARS} 字符总量上限，"
                    f"仅保留前 {kept}/{len(items)} 项；请收紧前序步骤输出或调大上限]"
                )
            if truncation_note:
                joined += f"\n{truncation_note}"
            return joined, first_error
        if step.loop:
            # 顺序循环：逐项顺序执行，每次迭代可引用 {item} 与 {accumulated}
            items = split_fanout_items(outputs.get(step.loop, ""))
            if not items:
                return None, None
            max_items = step.max_iterations
            truncation_note = ""
            if len(items) > max_items:
                truncation_note = f"…[循环项数 {len(items)} 超过上限 {max_items}，已截断]"
                items = items[:max_items]
            sections = []
            accumulated_parts: list[str] = []
            first_error = None
            for idx, item in enumerate(items):
                local_values = build_interp_values(
                    values,
                    {**outputs, **step_vars, "item": item, "item_index": str(idx),
                     "accumulated": "\n".join(accumulated_parts)},
                )
                task = render_template(template, local_values)
                try:
                    out = await self._execute_with_retry(step, task, parent_ctx)
                except Exception as exc:
                    out = f"错误: {type(exc).__name__}: {exc}"
                    if first_error is None:
                        first_error = f"{type(exc).__name__}: {exc}"
                sections.append(f"### 迭代 {idx + 1}\n{out}")
                accumulated_parts.append(out)
                await self._emit("step_progress", {"step": step.id, "iteration": idx + 1, "total": len(items)})
            step_output = "\n\n".join(sections)
            if truncation_note:
                step_output += f"\n{truncation_note}"
            return step_output, first_error
        # 单步
        local_values = build_interp_values(values, {**outputs, **step_vars})
        task = render_template(template, local_values)
        return await self._execute_with_retry(step, task, parent_ctx), None

    async def _run_error_fallback(
        self,
        step: WorkflowStep,
        fb_step: WorkflowStep,
        workflow: WorkflowDef,
        err_repr: str,
        result: WorkflowResult,
        values: dict[str, str],
        parent_ctx: ToolContext,
    ) -> None:
        """执行 on_error 兜底步骤（支持其声明的 fan-out/loop 形态）并记录结果。

        兜底可引用 {_error}（失败异常文本）与 {_failed_step}（失败步骤 id）。
        兜底自身失败 → 双层错误文本（既有语义）；兜底为空 fan-out → 记
        skipped 与说明。此前兜底一律当单步执行：自带 parallel_for/loop 时
        fan-out 语义静默丢失（{item} 字面残留进 prompt）。
        """
        err_values = build_interp_values(
            values,
            {**result.outputs, **self._compute_variables(workflow, result.outputs),
             "_error": err_repr, "_failed_step": step.id},
        )
        try:
            fb_output, _fb_first_error = await self._execute_shaped(
                fb_step, workflow, err_values, result.outputs, parent_ctx
            )
            if fb_output is None:
                ref = fb_step.parallel_for or fb_step.loop
                result.skipped.append(fb_step.id)
                await self._emit("step_skip", {"step": fb_step.id, "reason": f"{ref} 无 fan-out 项"})
                fb_output = f"（on_error 步骤 {fb_step.id} 无 fan-out 项，未执行）"
        except Exception as exc2:  # noqa: BLE001 —— 兜底失败转双层错误文本，流程继续
            fb_output = f"错误: on_error 步骤 {fb_step.id} 也失败: {type(exc2).__name__}: {exc2}"
            result.failures[fb_step.id] = f"on_error 步骤 {fb_step.id} 也失败: {type(exc2).__name__}: {exc2}"
        if fb_step.type == "command":
            fb_output = strip_exit_code(fb_output)
        result.outputs[fb_step.id] = fb_output
        if fb_step.type == "agent" and not result.is_failed(fb_step.id):
            result.final_report = fb_output
        await self._emit("step_done", {"step": fb_step.id, "output": fb_output})

    async def _maybe_route_on_error(
        self,
        step: WorkflowStep,
        err_repr: str,
        workflow: WorkflowDef,
        result: WorkflowResult,
        values: dict[str, str],
        parent_ctx: ToolContext,
        on_error_consumed: set[str],
    ) -> bool:
        """声明了 on_error 且兜底可用时路由到兜底步骤；返回是否已路由。

        路由时原步骤产出「错误: …（已路由到 X）」供下游诊断（与既有
        单步路由口径一致），兜底结果记 outputs[fb.id]，on_error_consumed
        防主循环重复执行覆盖兜底结果。
        """
        if not step.on_error:
            return False
        fb = next((s for s in workflow.steps if s.id == step.on_error), None)
        if fb is None or fb.id in result.outputs:
            return False
        await self._emit("step_error", {"step": step.id, "message": f"路由到 on_error: {err_repr}"})
        result.outputs[step.id] = f"错误: {err_repr}（已路由到 {fb.id}）"
        result.failures[step.id] = err_repr
        result.skipped.append(step.id)
        await self._run_error_fallback(step, fb, workflow, err_repr, result, values, parent_ctx)
        on_error_consumed.add(fb.id)
        await self._emit("step_error", {"step": step.id, "message": f"已被 on_error 步骤 {fb.id} 替代"})
        return True

    async def _execute_else_step(
        self,
        step: WorkflowStep,
        workflow: WorkflowDef,
        result: WorkflowResult,
        values: dict[str, str],
        parent_ctx: ToolContext,
        on_error_consumed: set[str],
    ) -> None:
        """执行 else_step 备选分支（when 为假时路由到此）。

        备选步骤自身不再求 when（直接执行）；与主路径同一执行管线
        （_execute_shaped）：fan-out 项数上限、总量封顶、派生变量注入、
        on_error 路由全部同口径——旧实现内联执行绕过两项总量防护、不注入
        派生变量、异常不走 on_error，同一步骤经 else 路径行为不一致。
        """
        await self._emit("step_start", {"step": step.id, "type": step.type, "reason": "else 分支"})
        try:
            step_output, first_error = await self._execute_shaped(
                step, workflow, values, result.outputs, parent_ctx
            )
        except Exception as exc:  # noqa: BLE001 —— 无 on_error 时转错误文本继续（既有语义）
            err_repr = f"{type(exc).__name__}: {exc}"
            result.failures[step.id] = err_repr
            if await self._maybe_route_on_error(step, err_repr, workflow, result, values, parent_ctx, on_error_consumed):
                return
            step_output = f"错误: 步骤 {step.id} 执行失败（已重试 {self.config.workflow.step_retries} 次）: {err_repr}"
        else:
            if step_output is None:
                ref = step.parallel_for or step.loop
                result.skipped.append(step.id)
                await self._emit("step_skip", {"step": step.id, "reason": f"{ref} 无 fan-out 项"})
                return
            if first_error and step.on_error:
                if await self._maybe_route_on_error(step, first_error, workflow, result, values, parent_ctx, on_error_consumed):
                    return
            # fan-out/loop 部分失败且未路由：记录失败（部分成功结果保留在
            # outputs 供诊断），下游判定按失败步骤处理
            if first_error:
                result.failures[step.id] = first_error
        if step.type == "command":
            step_output = strip_exit_code(step_output)
        result.outputs[step.id] = step_output
        if step.type == "agent" and not result.is_failed(step.id):
            result.final_report = step_output
        await self._emit("step_done", {"step": step.id, "output": step_output})

    async def _run_agent_step(self, step: WorkflowStep, task: str, parent_ctx: ToolContext) -> str:
        profile = self.profiles.get(step.agent)
        if profile is None:
            return f"错误: workflow 步骤 {step.id} 引用未知 agent 类型 {step.agent}"
        runner = SubagentRunner(
            config=self.config,
            registry=self.registry,
            approval_broker=self.approval_broker,
            parent_mode=self.parent_mode,
            model_factory=self.model_factory,
            # 与 REPL task 派发一致：workflow 子代理同样接入压缩配置，长任务不撑爆子上下文
            compaction_config=self.config.compaction,
            # 检查点清理失败上报（step_error 事件），不静默吞掉
            cleanup_error_notifier=self._notify_cleanup_failure,
            # 与 command 步骤同口径：注入引擎权限服务（REPL 注入时为活动实例），
            # 会话级「总是允许」对 agent 步骤内的子代理同样生效
            permission_service=self.permission_service,
        )
        ctx = ToolContext(
            working_dir=parent_ctx.working_dir,
            session_id=uuid.uuid4().hex,
            extra={"todo_store": [], "parent_session": parent_ctx.session_id},
        )
        try:
            # 步骤级 timeout_ms 对 agent 步骤同样生效：模型卡死/单 turn 挂起时
            # 取消子代理（SubagentRunner 的 finally 清理子线程，bash 工具按进程组回收）
            return await asyncio.wait_for(runner.run(profile, task, ctx), timeout=step.timeout_ms / 1000)
        except asyncio.TimeoutError:
            return f"错误: agent 步骤 {step.id} 超时（>{step.timeout_ms}ms），已取消子代理回合"

    async def _run_command_step(self, step: WorkflowStep, command: str, parent_ctx: ToolContext) -> str:
        spec = self.registry.get("bash")
        if spec is None:
            return "错误: registry 中无 bash 工具"
        # 权限闸门：workflow 的 bash 与交互式 bash 同一判定（deny > critical > yolo > … > 模式默认）
        blocked = await self.gate(spec, {"command": command})
        if blocked is not None:
            return f"错误: {blocked.output}"
        from langcode.tools.base import run_tool

        outcome = await run_tool(spec, {"command": command, "timeout_ms": step.timeout_ms}, parent_ctx)
        return outcome.output

    async def _execute_once(self, step: WorkflowStep, task: str, parent_ctx: ToolContext) -> str:
        if step.type == "agent":
            return await self._run_agent_step(step, task, parent_ctx)
        command = task if step.type == "command" else ""
        # command 步骤：prompt 字段作为模板渲染进 command
        return await self._run_command_step(step, command, parent_ctx)

    async def _execute_with_retry(self, step: WorkflowStep, task: str, parent_ctx: ToolContext) -> str:
        """执行步骤，瞬时异常（LLM 抖动/子代理崩溃等）按配置重试。

        只对异常重试：逻辑性失败（权限拒绝、超时提示等返回的错误文本）
        是确定性结果，重试无意义。重试间隔线性递增（0.5s * attempt），
        每次重试发 step_retry 事件供 UI 呈现。
        """
        max_retries = self.config.workflow.step_retries
        last_exc: BaseException | None = None
        for attempt in range(max_retries + 1):
            try:
                return await self._execute_once(step, task, parent_ctx)
            except Exception as exc:  # noqa: BLE001 —— 记录最后异常，全部重试耗尽后抛出
                last_exc = exc
                if attempt < max_retries:
                    await self._emit(
                        "step_retry",
                        {"step": step.id, "attempt": attempt + 1, "max": max_retries, "error": f"{type(exc).__name__}: {exc}"},
                    )
                    await asyncio.sleep(0.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    async def run(self, workflow: WorkflowDef, inputs: dict[str, str], parent_ctx: ToolContext) -> WorkflowResult:
        workflow.validate_graph()
        # 输入校验（fail-fast 在任何步骤执行前）：未知输入名与漏传必填输入
        # 此前静默接受/空串继续，typo 的输入名产出的 workflow 结果无意义
        unknown = sorted(set(inputs) - set(workflow.inputs))
        if unknown:
            declared = ", ".join(workflow.inputs) or "（无已声明输入）"
            raise ValueError(f"未声明的 workflow 输入: {', '.join(unknown)}（已声明: {declared}）")
        missing_required = [
            name for name, spec in workflow.inputs.items()
            if spec.required and name not in inputs
        ]
        if missing_required:
            raise ValueError(f"缺少必填 workflow 输入: {', '.join(sorted(missing_required))}")
        result = WorkflowResult(workflow=workflow.name)
        values: dict[str, str] = {name: (spec.default or "") for name, spec in workflow.inputs.items()}
        values.update(inputs)  # 调用方显式传入的值（含空串）优先于默认值

        # 拓扑序执行：depends_on 真正决定先后（声明顺序只作同级稳定排序）
        order_index = {step_id: pos for pos, step_id in enumerate(workflow.topological_order())}
        steps_in_order = sorted(workflow.steps, key=lambda s: order_index[s.id])
        # else 路由已消费的步骤 id（when 为真时 else_step 不执行，避免重复）
        else_consumed: set[str] = set()
        # on_error 路由已执行的兜底步骤 id（避免主循环重复执行覆盖兜底结果）
        on_error_consumed: set[str] = set()
        for step in steps_in_order:
            # 条件分支（when）：表达式求值为假时跳过本步骤，路由到 else_step。
            # 失败步骤的「错误: …」文本不参与条件求值——contains 不再误匹配
            # 错误文本，引用失败步骤按缺失处理（条件器 fail-closed 返回 False）
            if step.when:
                from langcode.workflow.conditions import evaluate_when

                when_outputs = {
                    step_id: out for step_id, out in result.outputs.items()
                    if step_id not in result.failures
                }
                when_result = evaluate_when(step.when, when_outputs)
                if not when_result:
                    result.skipped.append(step.id)
                    await self._emit("step_skip", {"step": step.id, "reason": f"when 条件不满足: {step.when}"})
                    # 路由到 else_step 备选分支
                    if step.else_step:
                        else_step = next((s for s in steps_in_order if s.id == step.else_step), None)
                        if else_step and else_step.id not in result.outputs and else_step.id not in result.skipped:
                            await self._execute_else_step(
                                else_step, workflow, result, values, parent_ctx, on_error_consumed
                            )
                            else_consumed.add(else_step.id)
                    continue
                else:
                    # when 为真：标记 else_step 不执行（主循环到它时跳过）
                    if step.else_step:
                        else_consumed.add(step.else_step)
            # else 路由已消费的步骤不再独立执行
            if step.id in else_consumed:
                result.skipped.append(step.id)
                await self._emit("step_skip", {"step": step.id, "reason": "when 为真，else 分支不执行"})
                continue
            # on_error 路由已执行的兜底步骤不再独立执行（兜底结果不被覆盖）
            if step.id in on_error_consumed:
                result.skipped.append(step.id)
                await self._emit("step_skip", {"step": step.id, "reason": "已被 on_error 路由执行"})
                continue
            # 条件跳过：引用步骤失败与引用步骤为空同判——失败步骤的错误文本
            # 不算有效输出，下游不再对「错误: …」文本继续加工
            if step.skip_if_empty:
                ref_failed = step.skip_if_empty in result.failures
                if ref_failed or not result.get(step.skip_if_empty):
                    reason = (
                        f"{step.skip_if_empty} 执行失败（错误文本不作为有效输出）"
                        if ref_failed
                        else f"{step.skip_if_empty} 为空"
                    )
                    result.skipped.append(step.id)
                    await self._emit("step_skip", {"step": step.id, "reason": reason})
                    continue
            await self._emit("step_start", {"step": step.id, "type": step.type})
            # 统一执行：fan-out / loop / 单步三形态同管线；
            # on_error 路由对三种形态一致生效（单步走异常分支，
            # fan-out/loop 走 first_error 分支）
            try:
                step_output, first_error = await self._execute_shaped(
                    step, workflow, values, result.outputs, parent_ctx
                )
            except Exception as exc:  # noqa: BLE001 —— 单步重试耗尽；无 on_error 时转错误文本（既有语义）
                err_repr = f"{type(exc).__name__}: {exc}"
                result.failures[step.id] = err_repr
                if await self._maybe_route_on_error(step, err_repr, workflow, result, values, parent_ctx, on_error_consumed):
                    continue
                step_output = f"错误: 步骤 {step.id} 执行失败（已重试 {self.config.workflow.step_retries} 次）: {err_repr}"
            else:
                if step_output is None:
                    ref = step.parallel_for or step.loop
                    result.skipped.append(step.id)
                    await self._emit("step_skip", {"step": step.id, "reason": f"{ref} 无 fan-out 项"})
                    continue
                if first_error and step.on_error:
                    # fan-out/loop 部分失败：声明 on_error 即整体路由到兜底
                    # （项级失败通常是系统性故障，部分成功结果由兜底步骤处置）
                    if await self._maybe_route_on_error(step, first_error, workflow, result, values, parent_ctx, on_error_consumed):
                        continue
                # fan-out/loop 部分失败且未路由：记录失败（部分成功结果保留在
                # outputs 供诊断），下游判定按失败步骤处理
                if first_error:
                    result.failures[step.id] = first_error
            if step.type == "command":
                step_output = strip_exit_code(step_output)

            result.outputs[step.id] = step_output
            if step.type == "agent" and not result.is_failed(step.id):
                # final_report 只由成功的 agent 步骤产出（command 的输出是副作用
                # 回执，不是报告；失败步骤的错误文本不再冒充报告——报告保持
                # 「最后一个成功 agent 步骤」的语义）
                result.final_report = step_output
            await self._emit("step_done", {"step": step.id, "output": step_output})

        # 汇总报告写文件：优先 output_step 指定，否则最后一个成功的 agent 步骤
        if workflow.output_file:
            if workflow.output_step:
                if workflow.output_step in result.skipped:
                    # 步骤被 skip_if_empty / 空 fan-out 合法跳过：写说明而非把「跳过」
                    # 当「不存在」崩掉整个 run（存在性已在加载期校验）
                    report = f"（output_step 指向的步骤 {workflow.output_step} 被条件跳过，无输出）"
                elif workflow.output_step in result.failures:
                    # 失败步骤的「错误: …」文本不作为报告落盘（错误明细在
                    # result.failures 与 step_error 事件，报告保持有效输出语义）
                    report = f"（output_step 指向的步骤 {workflow.output_step} 执行失败，无有效输出）"
                else:
                    report = result.get(workflow.output_step)
            else:
                agent_steps = [
                    s.id for s in workflow.steps
                    if s.type == "agent" and s.id in result.outputs and s.id not in result.failures
                ]
                report = result.get(agent_steps[-1]) if agent_steps else result.final_report
            if report:
                out_path = (parent_ctx.working_dir / workflow.output_file).resolve()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(report, encoding="utf-8")
                await self._emit("artifact", {"path": str(out_path)})
        return result
