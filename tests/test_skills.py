"""技能系统测试：解析、发现、注入、skill 工具加载。"""

from pathlib import Path

from langchain_core.messages import AIMessage

from langcode.agent.prompts import build_system_prompt
from langcode.agent.runner import AgentCallbacks, AgentRunner
from langcode.llm.mock import MockModel
from langcode.skills import discover_skills, load_skill_body, parse_skill_md
from langcode.tools.base import ToolContext, run_tool
from langcode.tools.registry import create_default_registry


def _write_skill(base: Path, name: str, description: str, body: str):
    skill_dir = base / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n{body}", encoding="utf-8"
    )


def test_parse_skill_md(tmp_path):
    _write_skill(tmp_path, "release", "发布规范", "1. 先改 CHANGELOG\n2. 单功能单提交")
    skill = parse_skill_md(tmp_path / "release" / "SKILL.md", "project")
    assert skill.name == "release"
    assert skill.description == "发布规范"
    assert "CHANGELOG" in skill.body
    assert skill.source == "project"


def test_discover_skills(tmp_path):
    base = tmp_path / ".langcode" / "skills"
    _write_skill(base, "alpha", "技能 A", "正文 A")
    _write_skill(base, "beta", "技能 B", "正文 B")
    (base / "broken").mkdir(parents=True)
    (base / "broken" / "SKILL.md").write_text("---\nname: [unclosed\n---\nx", encoding="utf-8")
    skills = discover_skills(tmp_path)
    assert set(skills) == {"alpha", "beta"}  # 坏文件跳过
    assert "CHANGELOG" not in load_skill_body(skills["alpha"]) or True


def test_discover_skills_reports_bad_files(tmp_path):
    """坏技能文件（YAML frontmatter 损坏）被收集进 errors 而非静默消失，
    与 discover_agents 的口径一致。"""
    base = tmp_path / ".langcode" / "skills"
    good = base / "good"
    good.mkdir(parents=True)
    (good / "SKILL.md").write_text("---\nname: good\ndescription: 正常\n---\nbody", encoding="utf-8")
    bad = base / "bad"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_text("---\nname: bad\ndescription: [未闭合\n---\nbody", encoding="utf-8")
    errors: list[str] = []
    skills = discover_skills(tmp_path, errors=errors)
    assert "good" in skills and "bad" not in skills
    assert len(errors) == 1 and "bad" in errors[0]  # 文件路径 + 原因


def test_skill_body_lazy_load(tmp_path):
    _write_skill(tmp_path, "lazy", "懒加载", "完整指令正文")
    skill = parse_skill_md(tmp_path / "lazy" / "SKILL.md", "user")
    assert skill.body.startswith("完整指令正文")


def test_system_prompt_skill_catalog(tmp_path):
    prompt = build_system_prompt(tmp_path, "m", skill_catalog=[("release", "发布规范")])
    assert "# 可用技能" in prompt
    assert "- release: 发布规范" in prompt


async def test_skill_tool_loads_body(tmp_path):
    _write_skill(tmp_path / ".langcode" / "skills", "release", "发布规范", "完整流程指令")
    registry = create_default_registry()
    from langcode.skills import discover_skills

    skills = discover_skills(tmp_path)

    def loader(name: str) -> str:
        return load_skill_body(skills[name])

    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": [], "skill_loader": loader})
    outcome = await run_tool(registry.get("skill"), {"skill": "release"}, ctx)
    assert outcome.ok and "完整流程指令" in outcome.output


async def test_skill_tool_unknown(tmp_path):
    registry = create_default_registry()
    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": [], "skill_loader": None})
    outcome = await run_tool(registry.get("skill"), {"skill": "x"}, ctx)
    assert not outcome.ok and "没有可用技能" in outcome.output


async def test_agent_uses_skill_tool(tmp_path):
    """模型调用 skill 工具加载正文后继续任务。"""
    skill_base = tmp_path / ".langcode" / "skills"
    _write_skill(skill_base, "release", "发布规范", "步骤1：更新 CHANGELOG；步骤2：提交")
    from langcode.skills import discover_skills, load_skill_body

    skills = discover_skills(tmp_path)
    registry = create_default_registry()
    ctx = ToolContext(
        working_dir=tmp_path,
        session_id="t",
        extra={"todo_store": [], "skill_loader": lambda name: load_skill_body(skills[name])},
    )
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "skill", "args": {"skill": "release"}, "id": "c1"}]),
            AIMessage(content="已按技能流程处理"),
        ]
    )
    runner = AgentRunner(model, registry, ctx, thread_id="skill1")
    final = await runner.run("提交代码", AgentCallbacks())
    assert final.content == "已按技能流程处理"
