"""系统提示词组装（section 化结构）。"""

from __future__ import annotations

import datetime
import platform
from pathlib import Path

TOOL_GUIDANCE = """\
# 工具使用规则
- 需要精确信息时优先用 glob/grep 搜索、read_file 读取，而不是猜测。
- 编辑或覆盖文件前必须先 read_file（工具会强制校验）；edit_file 的 old_string 必须逐字复制该文件输出（去掉行号，保留缩进与空白）。
- 工具报错（参数校验失败、old_string 未找到等）时，按错误给出的真实片段修正后重试，或重新 read_file；不要因单次工具失败就结束任务。
- 多步任务先用 todo_write 建计划，进行中保持唯一 in_progress 条目。
- 并行安全的工具（读文件/搜索）可同时发起多个调用。
- bash 命令避免交互式输入；长命令使用 timeout_ms 参数。"""

OUTPUT_STYLE = """\
# 回复风格
- 直接回答，不复述工具调用过程；结果要点化。
- 中文回复（用户切换语言时跟随用户）。
- 承认不确定性：没有验证过的结论要说明。"""


def _git_branch(cwd: Path) -> str | None:
    """读当前 git 分支：直接读 .git/HEAD，不 fork 子进程。

    系统提示词每轮重新组装（call_model 节点），_git_branch 若走
    subprocess.run 则每回合固定 fork 一次 git rev-parse；直接读文件后
    开销降为一次小文件读取。覆盖常规仓库（.git 目录）与 worktree
    （.git 是指向 gitdir 的文件）；detached HEAD 返回短 commit id。
    """
    git_dir = cwd / ".git"
    try:
        if git_dir.is_file():
            line = git_dir.read_text(encoding="utf-8").strip()
            if not line.startswith("gitdir:"):
                return None
            git_dir = Path(line.split("gitdir:", 1)[1].strip())
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        return head[5:].rsplit("/", 1)[-1] or None
    return head[:12] or None


def build_system_prompt(
    working_dir: Path,
    model_name: str,
    system_prefix: str = "",
    agent_catalog: list[tuple[str, str]] | None = None,
    skill_catalog: list[tuple[str, str]] | None = None,
) -> str:
    """组装系统提示词：身份（可被子代理 profile 前缀覆盖）/ 环境 / 工具规则 / agent 目录 / 技能目录 / 输出风格。"""
    cwd = str(working_dir)
    today = datetime.date.today().isoformat()
    branch = _git_branch(working_dir)
    env_lines = [f"- 工作目录: {cwd}", f"- 日期: {today}", f"- 模型: {model_name}"]
    if branch:
        env_lines.append(f"- git 分支: {branch}")
    env_lines.append(f"- 平台: {platform.system()}（{platform.machine()}）")
    identity = (
        system_prefix
        if system_prefix
        else "你是 langcode，一个交互式编码 agent：可以读写文件、执行命令、搜索代码、"
        "抓取网页，并维护任务清单。用工具解决实际任务，不虚构结果。"
    )
    sections = [
        identity,
        "# 环境信息\n" + "\n".join(env_lines),
        TOOL_GUIDANCE,
    ]
    if agent_catalog:
        catalog_lines = [f"- {name}: {description}" for name, description in agent_catalog]
        sections.append(
            "# 可用子代理类型\n"
            "用 task 工具派发独立任务（prompt 必须自包含）:\n" + "\n".join(catalog_lines)
        )
    if skill_catalog:
        skill_lines = [f"- {name}: {description}" for name, description in skill_catalog]
        sections.append(
            "# 可用技能\n"
            "任务匹配某技能的适用场景时，先用 skill 工具加载完整指令再执行:\n" + "\n".join(skill_lines)
        )
    sections.append(OUTPUT_STYLE)
    return "\n\n".join(sections)
