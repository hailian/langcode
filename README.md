# langcode

LangGraph 版生产级 Agent CLI，用 Python + LangGraph 实现：

| 能力 | 说明 |
| --- | --- |
| 核心 agent loop | LangGraph StateGraph `call_model ↔ run_tools` 循环，token 流式输出，turn 上限兜底 |
| 内置工具 | bash / read_file / write_file / edit_file / glob / grep / webfetch / todo（风险分级 + 超时 + 输出截断） |
| 多 agent | task 工具派发子代理，markdown frontmatter 定义类型，独立上下文/工具集/权限，默认防递归 |
| workflow | YAML 声明式：depends_on 拓扑 DAG、parallel_for fan-out、条件跳过、agent/command 步骤、报告落盘 |
| 权限系统 | plan / build / edit / yolo 四模式（REPL 内 Shift+Tab 循环切换），规则匹配（精确/前缀），交互审批 + "总是允许"会话规则 |
| 会话持久化 | LangGraph AsyncSqliteSaver 检查点 + 会话元数据，`/resume` 恢复 |
| 上下文压缩 | microcompact（工具结果裁剪）+ auto compact（结构化摘要替换旧消息）+ `/compact` |
| skills | SKILL.md 技能目录注入 + skill 工具按需加载 |
| 项目指令 | 构建图时加载项目根目录 `AGENTS.md` 注入系统提示词（缺失不注入；超 20000 字符截断） |
| hooks | SessionStart / UserPromptSubmit / PreToolUse / PostToolUse / Stop 进程钩子 |
| MCP | stdio / http / sse server，tools + resources/prompts 桥接为 `mcp__<server>__<tool>`（多 server 并行连接） |

每个功能一次提交，见 [CHANGELOG.md](CHANGELOG.md)。

## 平台支持

在 Linux / macOS（POSIX）上完整支持，CI 仅覆盖 Linux。Windows 可运行（所有降级路径都有兜底，不会崩溃），但安全防线系统性缩水，使用前须知：

| 能力 | POSIX | Windows |
| --- | --- | --- |
| 子进程回收 | `start_new_session` + `killpg` 按进程组整体回收（含孙进程） | `taskkill /T /F` 进程树回收 |
| hooks 资源限制 | `RLIMIT_AS`/`RLIMIT_CPU` 内存与 CPU 上限生效 | 无 `resource` 模块，防线缺失（超时仍生效） |
| 审批交互 | cbreak 非阻塞轮询，Esc 可中断挂起的审批 | 无 `termios`，退回阻塞式 rich Confirm（Esc 无法中断） |
| Esc 中断回合 | 转义序列监听生效 | 不启用（headless 行为） |
| 行编辑 | readline 历史与编辑键 | 无 readline 时中文行编辑退化 |

## 安装

依赖统一使用国内清华源 pip：

```bash
# 一次性配置（推荐）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

python3 -m venv .venv
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,mcp]"
```

## 快速开始

```bash
cp .env.example .env    # 填入 API key
.venv/bin/langcode              # 进入 REPL
.venv/bin/langcode -p "总结这个仓库的结构"   # 无交互单轮模式
```

离线体验（无需 API key）：

```bash
langcode_MOCK=1 .venv/bin/langcode -p "列出当前目录文件"
bash scripts/smoke.sh   # 离线端到端冒烟
```

## 配置

分层合并：内置默认 < `~/.langcode/config.json` < 项目 `.langcode/config.json` < `.venv` 同级目录的 `.env` < `langcode_*` 环境变量。`.env` 从虚拟环境同级目录自动加载（非 venv 时回退当前目录），真实环境变量优先。

```json
{
  "provider": {
    "base_url": "https://open.bigmodel.cn/api/paas/v4/",
    "model": "glm-4.7",
    "api_key_env": "langcode_API_KEY",
    "circuit_breaker": { "enabled": true, "failure_threshold": 3, "recovery_seconds": 30 }
  },
  "permission": {
    "mode": "build",
    "allow": ["bash:pytest *"],
    "deny": ["bash:rm -rf *"],
    "param_rules": { "rules": [{ "tool": "write_file", "param": "file_path", "value": "/etc/*", "action": "deny" }] },
    "session_rules_ttl_seconds": 3600
  },
  "compaction": { "context_window_tokens": 1000000, "model": "glm-4.7-air", "estimate_scale": 1.0 },
  "hooks": { "enabled": false, "max_memory_mb": 512, "max_cpu_seconds": 30 },
  "search": { "skip_dirs": ["tests/fixtures"] },
  "workflow": { "step_retries": 1 },
  "mcp": { "enabled": true, "servers": {} }
}
```

环境变量覆盖：`langcode_BASE_URL` / `langcode_MODEL` / `langcode_API_KEY` / `langcode_PERMISSION_MODE` / `langcode_MOCK` / `langcode_COMPACTION_*`（压缩阈值五项 + `langcode_COMPACTION_MODEL_WINDOW_TOKENS` / `langcode_COMPACTION_ESTIMATE_SCALE`）。例外：`langcode_LOG_LEVEL` / `langcode_LOG_FILE` / `langcode_LOG_FORMAT` 由日志模块直读 `os.environ`，不经 .env 生效（.env 只喂配置分层与 api_key 解析）。

切换到 DeepSeek：`langcode_BASE_URL=https://api.deepseek.com langcode_MODEL=deepseek-chat langcode`。

## 权限模式

| 模式 | 行为 |
| --- | --- |
| `plan` | 只读探索：放行只读工具与 todo_write（会话内清单，无文件/命令副作用），写文件/执行命令拒绝 |
| `build`（默认） | 只读放行；bash/写文件等需确认 |
| `edit` | 工作目录内的文件编辑（write/edit）免确认；工作目录外的写入、bash/网络需确认 |
| `yolo` | 全放行（critical 风险、危险 bash 命令与 deny 规则除外；危险命令默认列表见 `permission.critical_bash_patterns`，可配置） |

REPL 输入提示符右侧实时显示当前模式；REPL 等待输入时按 `Shift+Tab` 即按 `plan → build → edit → yolo → plan` 循环切换（无需回车、已输入文本保留；agent 回合运行期间按键不生效，回合结束后可用）（`/mode <mode>` 可直达指定模式），切换即时生效于下一次工具权限判定。agent 回合运行期间按 `Esc` 中断当前操作（流式响应/工具调用即时取消，bash 子进程按进程组回收；`Ctrl+C` 语义不变，提示区分两种来源）；非交互模式（`-p`）与无 tty 环境无此能力。

判定顺序：deny 规则 > plan 只读 > critical always-ask > yolo > ask 规则 > allow 规则 > 会话内放行 > 模式默认（plan 先于 critical：plan 是只读模式，危险命令直接 deny 而非弹确认）。REPL 审批时选"总是允许"会在本会话内对同前缀操作免确认；前缀匹配带 shell 元字符防护——前缀之外拼接 `;` `&&` `|` `>` 等操作符的命令不再命中 allow/ask/会话放行的前缀规则（防借道放大授权）；deny 规则不受此防护约束，前缀命中即拒绝（防拼接命令逃过显式禁止）。注意：bash 命令本质上是任意执行，规则匹配提供的是授权粒度而非安全沙箱——元字符防护只挡 shell 操作符拼接，挡不住工具自身的命令执行向量（如 `git clone ext::sh -c …`、`find -exec`、`python -c`、`awk system()`），`bash:git *` 这类宽前缀 allow 规则仍可被这些向量借道执行任意命令，授权范围请按需收紧。

## 目录约定

```
.langcode/
├── config.json       # 项目配置（可选）
├── agents/*.md       # 子代理类型（frontmatter：name/description/tools/model/max_turns/permission_mode）
├── skills/<name>/SKILL.md
└── workflows/*.yaml
```

示例见 [examples/](examples/)：`agents/reviewer.md`、`workflows/code-review.yaml`、`skills/release-commit/SKILL.md`。

## Workflow

```yaml
name: code-review
steps:
  - id: scan
    type: agent          # agent 派发子代理；command 执行 bash
    agent: explore
    prompt: "扫描 {target} 中的问题，每行一条"
  - id: review
    type: agent
    parallel_for: scan   # 按 scan 输出逐行并行复核（{item} 为行内容）
    max_concurrency: 4
    prompt: "复核这一发现：{item}"
  - id: report
    type: agent
    prompt: "汇总 {review} 输出报告"
output_file: report.md
```

编排能力（条件分支 / 顺序循环 / 错误路由 / 派生变量）：

```yaml
name: gated-fix
steps:
  - id: scan
    type: agent
    agent: explore
    prompt: "扫描 {target}"
  # 条件分支：scan 输出含 CRITICAL 时执行 repair，否则路由到 notify
  - id: repair
    type: agent
    prompt: "修复 {scan}"
    when: "scan contains 'CRITICAL'"
    else_step: notify
  - id: notify
    type: agent
    prompt: "无需修复：{scan}"
  # 顺序循环：逐项修复（{item} 当前项、{accumulated} 前序累积），
  # 区别于 parallel_for 的并行 fan-out
  - id: fix-all
    type: agent
    prompt: "修复 {item}，已处理: {accumulated}"
    loop: scan
    max_iterations: 20
  # 错误路由：build 失败时走 fallback（{_error} 为失败异常文本）
  - id: build
    type: command
    command: "make build"
    on_error: fallback
  - id: fallback
    type: agent
    prompt: "构建失败（{_error}），记录并人工介入"
variables:
  # 派生变量：从步骤输出计算，步骤 prompt 可引用 {var_name}
  build_status: "{build} 的结果摘要"
```

- **条件分支** `when`：表达式（前序输出引用 + `contains`/`eq`/`ne`/`gt`/`lt`/`startswith`/`endswith`/`len_gt`/`len_lt` 九个比较运算符 + `and`/`or`/`not` 组合）为真时执行本步骤，否则路由到 `else_step`（if/else 语义）
- **顺序循环** `loop`：逐项顺序执行（有状态迭代），引用 `{item}` 与 `{accumulated}`；`max_iterations` 防失控
- **错误路由** `on_error`：步骤失败（重试耗尽）时路由到兜底步骤（`{_error}`/`{_failed_step}` 可引用），流程继续不终止
- **派生变量** `variables`：模板表达式派生中间值，每步执行前从已完成步骤输出计算注入模板上下文
- **输入校验**：未声明的输入名与漏传 `required: true` 的输入在运行期入口报错（fail-fast），不再静默空串继续；其余输入缺省取 `default`

```bash
.venv/bin/langcode workflow code-review target=src/
```

REPL 内 `/workflow list`、`/workflow run code-review target=src/`。

## REPL 命令

`/help` `/model` `/mode <plan|build|edit|yolo>`（`Shift+Tab` 循环切换）`/tools` `/permissions` `/agents` `/skills` `/hooks` `/mcp` `/sessions`（`/sessions delete <id 前缀>` 删除）`/resume <id>` `/new` `/workflow list|run` `/queue`（查看/清空回合期间预输入的队列）`/queue clear` `/compact` `/clear` `/version` `/quit`（`/exit` 同义）

CLI：

```bash
langcode [-p PROMPT] [-C DIR] [-v] [--permission-mode MODE] [--resume ID]
langcode sessions            # 列出历史会话
langcode sessions export <id 前缀> <文件>   # 导出会话为可移植 JSON
langcode sessions import <文件> [--id 新id] # 恢复到任意库（跨机器迁移）
langcode sessions delete <id 前缀>          # 删除会话
langcode estimate-tokens --text <样本>      # 离线估算 token 数（校准 estimate_scale 用，- 读 stdin）
langcode workflow <name|path> [k=v ...]
```

## 架构

```
src/langcode/
├── agent/      # 核心：StateGraph 图（call_model↔run_tools）、运行器、调度器、提示词、压缩、状态
├── tools/      # ToolSpec 元数据 + 统一执行管线（校验→超时→截断）+ 内置工具 + task/skill/todo
├── subagent/   # AgentProfile 发现 + SubagentRunner（独立子图）+ 内置类型
├── workflow/   # YAML schema → 校验 → 引擎编排
├── permission/ # 服务判定 + 规则匹配 + 审批 broker + 管线闸门
├── session/    # SQLite 会话元数据（消息在 LangGraph checkpointer，同库）
├── repl/       # 应用装配 + rich 渲染 + slash 命令
├── hooks/      # 进程钩子执行器
├── mcp_client.py
├── config/ llm/ skills.py cli.py __main__.py
```

工具元数据声明只读/破坏性/风险级别/副作用范围/超时；权限服务按固定优先级判定；
子代理运行在独立会话与裁剪后的工具集上；workflow 由 YAML 声明式编译为图执行。

### 架构图（GraphViz DOT）

![langcode 架构图](docs/architecture.svg)

下面是架构关系的 GraphViz 源码，可用 `dot -Tsvg docs/architecture.dot -o docs/architecture.svg` 重新渲染：

```dot
digraph langcode {
    rankdir=LR;
    graph [fontname="Noto Sans CJK SC", fontsize=10];
    node [shape=box, style="rounded,filled", fillcolor="#f7f7f7", fontname="Noto Sans CJK SC", fontsize=10];
    edge [fontname="Noto Sans CJK SC", fontsize=9];

    user [label="用户", shape=ellipse, fillcolor="#e3f2fd"];
    cli  [label="CLI / REPL\n-p 单轮 · 交互 · sessions · workflow\nShift+Tab 切模式 · Esc 中断回合"];

    subgraph cluster_core {
        label="核心循环";
        style=dashed;
        agent   [label="AgentRunner\nLangGraph StateGraph\ncall_model ↔ run_tools"];
        llm     [label="LLM 工厂\nOpenAI 兼容 / MockModel\n流式 token · 瞬时错误重试"];
        perm    [label="权限闸门\nservice 八级判定\n+ broker 交互审批"];
        compact [label="上下文压缩\nmicrocompact / auto compact\n分块摘要 · HumanMessage 注入"];
    }

    subgraph cluster_caps {
        label="能力层";
        style=dashed;
        tools    [label="内置工具\n统一管线 run_tool\n校验 → 超时 → 字符截断\n并发安全分组调度"];
        subagent [label="子代理\nSubagentRunner\n独立子图 · 工具裁剪 · 防递归"];
        workflow [label="Workflow\nYAML → 校验 → 拓扑排序\nfan-out 并行 · 报告落盘"];
        extras   [label="Skills / Hooks / MCP\n生命周期钩子 · 技能加载\nMCP 工具桥接"];
    }

    subgraph cluster_state {
        label="状态层";
        style=dashed;
        config  [label="分层配置\n默认 → 用户 → 项目 → .env → 环境变量"];
        session [label="会话持久化\nAsyncSqliteSaver 检查点\n+ SQLite 元数据（同库）"];
    }

    user -> cli;
    config -> cli;
    cli -> agent;
    agent -> llm [label="流式 token", dir=both];
    agent -> perm -> tools;
    agent -> compact;
    agent -> session [label="checkpoint", dir=both];
    agent -> subagent;
    cli -> workflow -> subagent;
    perm -> workflow [label="command 步骤同样过闸门"];
    tools -> extras;
    extras -> agent [label="Pre/PostToolUse · Stop 续跑"];
}
```

## 开发

```bash
.venv/bin/pytest        # 全量测试（MockModel 离线，含 FastMCP 端到端）
.venv/bin/ruff check .  # lint
bash scripts/smoke.sh   # 离线端到端冒烟
```
