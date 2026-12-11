---
name: release-commit
description: 按功能提交代码的规范流程：CHANGELOG 先行、单功能单提交、中文提交信息
---

# 发布提交规范

当任务涉及"提交代码 / commit / 发一个功能"时遵循以下流程：

1. 先更新 `CHANGELOG.md`（Keep a Changelog 格式），新条目放入 [Unreleased] 的 Added/Fixed 小节，一句话讲清用户价值。
2. `git add` 只暂存本功能相关文件，不做无关混入。
3. 提交信息：标题 `feat(模块): 功能一句话`，正文列要点（中文），一个功能一次提交。
4. 提交前跑一遍测试与 lint；失败不提交。
5. `git log --oneline` 核对提交序列与 CHANGELOG 一一对应。
