"""workflow YAML 加载与发现。"""

from __future__ import annotations

from pathlib import Path

import pydantic
import yaml

from langcode.workflow.schema import WorkflowDef


def load_workflow(path: Path) -> WorkflowDef:
    """加载并校验 workflow YAML；错误带文件路径与行内语义检查。"""
    if not path.is_file():
        raise FileNotFoundError(f"workflow 文件不存在: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"workflow YAML 解析失败 {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"workflow 文件必须是 YAML 对象: {path}")
    try:
        wf = WorkflowDef.model_validate(data)
    except pydantic.ValidationError as exc:
        raise ValueError(f"workflow 校验失败 {path}:\n{exc}") from exc
    wf.validate_graph()
    return wf


def workflow_search_paths(working_dir: Path) -> list[Path]:
    """发现目录：项目 .langcode/workflows 与 ~/.langcode/workflows。"""
    return [
        working_dir / ".langcode" / "workflows",
        Path.home() / ".langcode" / "workflows",
    ]


def discover_workflows(working_dir: Path) -> dict[str, Path]:
    """按名称索引可用的 workflow 文件（同名后者覆盖前者）。"""
    found: dict[str, Path] = {}
    for base in workflow_search_paths(working_dir):
        if not base.is_dir():
            continue
        for yaml_file in sorted({*base.glob("*.yaml"), *base.glob("*.yml")}):
            found[yaml_file.stem] = yaml_file
    return found
