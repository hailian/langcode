"""系统提示词 section 化组装。

每个 section 由独立函数产出（身份/环境/工具规则/agent 目录/技能目录/
项目指令/输出风格），build_system_prompt 按固定顺序拼接。公共段导出为
函数而非散落常量：子代理 profile、未来的自定义 prompt 路径都复用同一份
文本，避免多份拷贝漂移。

项目指令（AGENTS.md）注入 system 而非独立 user 消息：LangGraph 消息流
要求 messages[0] 为 SystemMessage（compact 逻辑依赖），但以明确的覆盖
声明包裹，保留「这是项目提供的上下文」的语义。
"""

from __future__ import annotations

import datetime
import platform
from pathlib import Path

# 项目指令硬上限：AGENTS.md 异常膨胀时保护上下文预算（与工具输出截断同口径）
MAX_PROJECT_INSTRUCTIONS_CHARS = 20_000


def default_identity() -> str:
    """默认身份段（无 system_prefix 时）。"""
    return (
        "你是 langcode，一个交互式编码 agent：可以读写文件、执行命令、搜索代码、"
        "抓取网页，并维护任务清单。用工具解决实际任务，不虚构结果。"
    )


def identity_section(system_prefix: str = "") -> str:
    """身份段：子代理 profile 前缀覆盖默认身份。"""
    return system_prefix if system_prefix else default_identity()


def environment_section(working_dir: Path, model_name: str) -> str:
    """环境信息段：工作目录/日期/模型/分支/平台。"""
    today = datetime.date.today().isoformat()
    branch = _git_branch(working_dir)
    env_lines = [f"- 工作目录: {working_dir}", f"- 日期: {today}", f"- 模型: {model_name}"]
    if branch:
        env_lines.append(f"- git 分支: {branch}")
    env_lines.append(f"- 平台: {platform.system()}（{platform.machine()}）")
    return "# 环境信息\n" + "\n".join(env_lines)


def tool_guidance_section() -> str:
    """工具使用规则段。"""
    return """\
# 工具使用规则
- 需要精确信息时优先用 glob/grep 搜索、read_file 读取，而不是猜测。
- 编辑或覆盖文件前必须先 read_file（工具会强制校验）；edit_file 的 old_string 必须逐字复制该文件输出（去掉行号，保留缩进与空白）。
- 工具报错（参数校验失败、old_string 未找到等）时，按错误给出的真实片段修正后重试，或重新 read_file；不要因单次工具失败就结束任务。
- 多步任务先用 todo_write 建计划，进行中保持唯一 in_progress 条目。
- 并行安全的工具（读文件/搜索）可同时发起多个调用。
- bash 命令避免交互式输入；长命令使用 timeout_ms 参数。"""


def agent_catalog_section(catalog: list[tuple[str, str]] | None) -> str | None:
    """可用子代理类型段：无目录时返回 None（不输出空标题）。"""
    if not catalog:
        return None
    catalog_lines = [f"- {name}: {description}" for name, description in catalog]
    return (
        "# 可用子代理类型\n"
        "用 task 工具派发独立任务（prompt 必须自包含）:\n" + "\n".join(catalog_lines)
    )


def skill_catalog_section(catalog: list[tuple[str, str]] | None) -> str | None:
    """可用技能段：无技能时返回 None。"""
    if not catalog:
        return None
    skill_lines = [f"- {name}: {description}" for name, description in catalog]
    return (
        "# 可用技能\n"
        "任务匹配某技能的适用场景时，先用 skill 工具加载完整指令再执行:\n" + "\n".join(skill_lines)
    )


def project_instructions_section(instructions: str | None) -> str | None:
    """项目指令段（AGENTS.md）：带覆盖声明，无内容返回 None。"""
    if not instructions:
        return None
    return (
        "# 项目指令\n"
        "以下来自项目根目录 AGENTS.md，属于项目提供的上下文：覆盖默认行为，"
        "必须严格遵循；仅当与当前任务无关时忽略。\n\n"
        f"{instructions}"
    )


def output_style_section() -> str:
    """输出风格段。"""
    return """\
# 回复风格
- 直接回答，不复述工具调用过程；结果要点化。
- 中文回复（用户切换语言时跟随用户）。
- 承认不确定性：没有验证过的结论要说明。"""


def _git_branch(cwd: Path) -> str | None:
    """读当前 git 分支：直接读 .git/HEAD，不 fork 子进程。

    系统提示词在图构建时组装一次（graph.build_agent_graph），_git_branch
    若走 subprocess.run 则每次构建固定 fork 一次 git rev-parse；直接读
    文件开销降为一次小文件读取。覆盖常规仓库（.git 目录）与 worktree
    （.git 是指向 gitdir 的文件）；detached HEAD 返回短 commit id。
    """
    git_dir = cwd / ".git"
    try:
        if git_dir.is_file():
            line = git_dir.read_text(encoding="utf-8").strip()
            if not line.startswith("gitdir:"):
                return None
            target = Path(line.split("gitdir:", 1)[1].strip())
            # 相对 gitdir 按 .git 文件所在目录解析（worktree 的 .git 文件里
            # 写的是相对 worktree 根的路径，如 `gitdir: ../main/.git/worktrees/wt`）
            # ——旧实现 Path(line) 相对进程 cwd 解析，cwd ≠ worktree 根时
            # HEAD 读取失败，分支静默缺失
            if not target.is_absolute():
                target = git_dir.parent / target
            git_dir = target
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        return head[5:].rsplit("/", 1)[-1] or None
    return head[:12] or None


def load_project_instructions(working_dir: Path, *, max_chars: int = MAX_PROJECT_INSTRUCTIONS_CHARS) -> str | None:
    """加载项目根目录 AGENTS.md；缺失/为空返回 None，超长截断。"""
    try:
        text = (working_dir / "AGENTS.md").read_text(encoding="utf-8")
    except OSError:
        return None
    text = text.strip()
    if not text:
        return None
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n\n[项目指令已截断：原始 {len(text)} 字符 > {max_chars} 上限]"
    return text


def build_system_prompt(
    working_dir: Path,
    model_name: str,
    system_prefix: str = "",
    agent_catalog: list[tuple[str, str]] | None = None,
    skill_catalog: list[tuple[str, str]] | None = None,
    project_instructions: str | None = None,
) -> str:
    """按固定顺序拼装系统提示词：身份 → 环境 → 工具规则 → agent 目录 → 技能目录 → 项目指令 → 输出风格。"""
    sections = [
        identity_section(system_prefix),
        environment_section(working_dir, model_name),
        tool_guidance_section(),
    ]
    section = agent_catalog_section(agent_catalog)
    if section:
        sections.append(section)
    section = skill_catalog_section(skill_catalog)
    if section:
        sections.append(section)
    section = project_instructions_section(project_instructions)
    if section:
        sections.append(section)
    sections.append(output_style_section())
    return "\n\n".join(sections)
