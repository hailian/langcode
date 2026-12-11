# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，
每个功能一次提交，提交前先更新本文件。

## [Unreleased]

### Added

- 分层配置系统：内置默认 < `~/.langcode/config.json` < 项目 `.langcode/config.json` < `langcode_*` 环境变量，pydantic 统一校验，损坏/非法配置报错带来源路径（`config/`）。
- 模型接入：OpenAI 兼容工厂（默认智谱 GLM，可配 DeepSeek/Kimi 等任意兼容端点）与离线 `MockModel`（脚本化多步工具调用、流式分片），`langcode_MOCK=1` 零配置体验（`llm/`）。
- 项目脚手架：`pyproject.toml`（entry point `langcode`）、`.gitignore`、`.env.example`、README 与 CHANGELOG 骨架，依赖统一使用国内清华源 pip 安装。
