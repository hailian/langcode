# AGENTS.md — langcode

## 项目

LangGraph 版生产级 Agent CLI（Python，~8800 行 src + 19 个测试文件）。多 agent 子代理、YAML workflow、权限系统、会话持久化、hooks、MCP。

## 常用命令

```bash
.venv/bin/pytest          # 全量测试（MockModel 离线，无需 API key；asyncio_mode=auto，async 测试无需装饰器）
.venv/bin/pytest tests/test_x.py -q   # 聚焦单文件
.venv/bin/ruff check .    # lint（line-length 100，仅 E/F/W/I/UP/B，忽略 E501）
bash scripts/smoke.sh     # 离线端到端冒烟（.venv 缺失时回退 PATH）
langcode_MOCK=1 .venv/bin/langcode -p "列出当前目录文件"  # 离线单轮体验
```

CI（`.github/workflows/ci.yml`）：Python 3.10–3.12 矩阵跑 ruff + pytest + smoke.sh。

## 架构边界（改动前必守）

- **核心循环**：`agent/graph.py` 的 `call_model ↔ run_tools` StateGraph。系统提示词在图构建时组装一次（`build_agent_graph`），不要每轮重拼。
- **工具统一管线**：所有工具经 `tools/base.run_tool`（校验→超时→字符截断，错误也截断）。新工具必须声明 `ToolSpec`（read_only/risk_level/side_effect_scope/concurrent_safe），handler 为 async。
- **同步 I/O 必须 `asyncio.to_thread`**（glob/grep 回退/fs/hooks 子进程探测等）；事件循环内不做阻塞 I/O。
- **SessionStore 同步方法**在事件循环内调用会抛 RuntimeError——一律走 `aget/afind/alist_sessions/acreate_session/atouch/adelete` 异步门面。
- **权限**：`permission/service.py` 八级判定（deny > plan > critical > yolo > ask > allow > 会话规则 > 模式默认）。deny 不受元字符防护约束（meta_tail_matches=True），其余表受。fail-closed 兜底（DenyAllStub/DenyAllBroker）。交互审批 `InteractiveApprovalBroker` 支持 threading.Event 中断（Esc 中断时审批自动拒绝）+ pending_observer 挂起标记（审批期间 Esc watcher 让出 stdin fd），REPLApp 双镜像（threading.Event broker 轮询 + asyncio.Event watcher 置位，回合结束统一复位）。
- **子代理**：`SubagentRunner` 独立子图 + 工具裁剪；permission_service/dispatcher 为可选注入（REPL 传活动服务实现互通）。深度上限 `MAX_SUBAGENT_DEPTH = 3`（repl/app.py），超限拒绝派发。
- **workflow**：YAML → schema 校验 → depends_on 拓扑排序；parallel_for/skip_if_empty 要求声明序，depends_on 不要求。
- **REPL**：`repl/app.py` 是装配与主循环（审批协议/权限模式/输入处理），职责 mixin 拆分——Esc 监听与输入队列 `repl/esc_input.py`、图片输入 `repl/images.py`、会话生命周期与配置重载 `repl/session_ops.py`、hooks/MCP/子代理/workflow 桥接 `repl/integrations.py`；slash 命令挂起协程走 `app._pending_async`（同步 handler 里 `app._pending_async = awaitable`）。回合中按键由 Esc watcher 入 `_input_queue`（仅事件循环线程访问，按 `\n`/`\r` 切行），回合结束后自动依次执行；`/queue`/`/queue clear` 命令查看清空。
- **审批线程**：`InteractiveApprovalBroker._ask` 在 `to_thread` 线程内跑 cbreak `select(50ms)+os.read` 轮询（非阻塞 input()）；broker 线程内 rich `console.print` 沿用既有口径，渲染不引入新通道。

## 约定

- **中文**写 CHANGELOG、错误文案、界面提示；提交信息中文 + 前缀（fix/feat/docs/refactor/perf）。
- **修复闭环**：每个行为修复 = 一条代码改动 + 一条回归测试（验证旧代码会失败）+ CHANGELOG Unreleased 条目。测试要用真实生产输入构造（警惕自证假串，如 `strip_exit_code` 曾用英文假文案）。
- 离线优先：测试全部 MockModel；真实 API 差异（流式分片格式）靠 MockModel._stream 对齐。
- 凭据防护：所有子进程环境统一经 `proc_env.sanitized_env()`（bash/MCP stdio/hooks 三处同口径，server.env 等显式配置优先不剥离）——勿各自手写过滤。
- 配置模型继承 `StrictBaseModel`（extra="forbid"）——未知键加载期报错，不是静默忽略。
- webfetch 用 `send(stream=True)` 真流式；响应读完必须 `aclose()`。

## 关键机制速查

- **权限判定序**（permission/service.py）：deny > plan 只读 > critical always-ask > yolo > ask > allow > 会话内放行 > 模式默认。前缀匹配带 shell 元字符防护；授权粒度 ≠ 沙箱。
- **配置分层**（config/loader.py，低→高）：内置默认 < `~/.langcode/config.json` < 项目 `.langcode/config.json` < `.env` < `langcode_*` 环境变量。新配置项：模型类继承 StrictBaseModel（extra="forbid"），同步补 `langcode_` env 映射与 .env.example。
- **工具管线**（tools/base.py）：执行统一走 校验 → 超时 → 截断；`ToolSpec` 声明 risk_level/side_effect_scope/timeout_ms/max_chars；plan 模式放行 = `read_only`。新工具必须完整声明元数据，只读工具标 `read_only=True`。

## 已知陷阱

- `langcode -p ""` 显式报错（不是落交互）；`/` 开头输入先查命令表，未命中交给模型。
- auto compact 摘要以 HumanMessage 注入（GLM 要求请求含 user 消息）。
- Esc 监听带转义序列状态机（`escape_sequence_complete`，`repl/esc_input.py`），孤立 ESC 经宽限窗确认才中断；headless 关闭监听。
- tools/_truncate 输出是中文「输出已截断：原始 N 字符 > M 上限」——下游正则/断言按此文案对齐。
- /reload 会作废已构建的 runner（构建期捕获了模型/权限服务，替换属性无效）。

## 文档

- README.md：能力表、配置参考、权限模式表、架构树
- CHANGELOG.md：每个功能/修复的历史（Keep a Changelog 格式，写新条目并入 Unreleased/Fixed）
- docs/architecture.dot / .svg：架构图（改动架构时同步）

本文件与 `.zcode/` 目录（规划文档）无关联；只在本工作区生效。