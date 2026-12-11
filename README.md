# langcode

LangGraph 版生产级 Agent CLI。参照 [ZCode](../ZCode) 的架构，用 Python + LangGraph 实现：

- **核心 agent loop**：LangGraph StateGraph 驱动的 模型 ↔ 工具 循环，流式输出
- **多 agent**：子代理派发（Task 工具）、markdown frontmatter 定义 agent 类型、并行执行
- **Workflow**：YAML 声明式工作流（并行 fan-out / 条件 / 循环 / DAG 依赖），编译为 LangGraph 图执行
- **权限系统**：plan / build / edit / yolo 四种模式，规则匹配与人工审批
- **会话持久化**：SQLite checkpointer，会话列表与恢复
- **上下文压缩**：工具结果 microcompact + 上下文阈值 auto compact
- **Skills / Hooks / MCP**：SKILL.md 技能注入、进程 hooks、MCP 工具桥接

> 开发中，功能随提交逐步落地，见 [CHANGELOG.md](CHANGELOG.md)。

## 安装

依赖统一使用国内清华源 pip。

```bash
# 一次性配置（推荐）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

python3 -m venv .venv
.venv/bin/pip install -e ".[dev,mcp]"
```

## 快速开始

```bash
cp .env.example .env    # 填入 API key（智谱 GLM / DeepSeek / 任意 OpenAI 兼容端点）
.venv/bin/langcode              # 进入 REPL
.venv/bin/langcode -p "总结这个仓库的结构"   # 无交互模式
```

离线体验（无需 API key）：

```bash
langcode_MOCK=1 .venv/bin/langcode -p "列出当前目录文件"
```

## 配置

分层合并：内置默认 < `~/.langcode/config.json` < 项目 `.langcode/config.json` < 环境变量。

```json
{
  "provider": {
    "base_url": "https://open.bigmodel.cn/api/paas/v4/",
    "model": "glm-4.7",
    "api_key_env": "langcode_API_KEY"
  },
  "permission": { "mode": "build" }
}
```

## 目录约定

```
.langcode/
├── agents/*.md      # 子代理类型定义（frontmatter：name/description/tools/model/maxTurns）
├── skills/*/SKILL.md
└── workflows/*.yaml # workflow 定义
```

## 开发

```bash
.venv/bin/pytest        # 全量测试（MockModel 离线）
.venv/bin/ruff check .  # lint
```
