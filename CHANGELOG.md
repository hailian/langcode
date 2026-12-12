# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，
每个功能一次提交，提交前先更新本文件。

## [Unreleased]

### Added

- Shift+Tab 实时切换权限模式：REPL 输入栈从 rich `Console.input()`（builtins.input + readline，无按键绑定机制）迁移到 prompt_toolkit `PromptSession`，`Shift+Tab`（Keys.BackTab）在输入任何内容时即时按 `plan → build → edit → yolo → plan` 循环切换（无需回车，缓冲区文本保留），提示符右侧实时显示当前模式（plan 青/build 绿/edit 黄/yolo 红），启动横幅与 `/mode` 无参输出附带切换提示。`set_permission_mode` 入口补非法模式校验（ValueError），模式常量上移为 `config.models.PERMISSION_MODES` 供命令表/循环共用；输入调用抽象为可注入 `_input_fn` 供测试替换（Ctrl+C/Ctrl+D 异常契约与 input() 一致，REPL 主循环与中断语义不变）（`repl/app.py`、`repl/commands.py`、`config/models.py`、`pyproject.toml`）。
- Esc 键中断当前操作：agent 回合（流式响应/工具调用）运行期间 prompt_toolkit 不在读输入、SIGINT 只能整轮取消，现在 `process_input` 把 `runner.run` 包成 task 并挂载 ESC 监听协程——cbreak + `select` 轮询 stdin，读到孤立 `0x1b`（终端裸 Esc；以 Esc 开头的方向键等转义序列同一读里带后续字节，不误触）即取消回合任务并提示「已用 Esc 中断当前操作」，Ctrl+C 语义保持不变（提示区分两种来源）。仅真实交互会话启用（`_input_fn` 注入的测试路径与非 tty stdin 自动关闭）；stdin 无 fileno（pytest 捕获）或 fd 非终端（`termios.error`）时安全降级为不监听；回合结束即 `TCSADRAIN` 恢复终端规范模式。补正反两例回归测试（裸 ESC 中断生效、`\x1b[A` 方向键不误触）（`repl/app.py`）。

### Fixed

- agent frontmatter `max_turns` falsy 陷阱且无范围校验：`int(meta.get("max_turns") or 30)` 使显式 `max_turns: 0` 被静默换成 30，负数直接透传给图（第 0 轮即停），非整数抛裸异常。现在 `_validate_max_turns` 显式校验：非 None 必须可转 int 且 >= 1，否则该文件被跳过并上报原因（与 permission_mode 同一处理口径）。补回归测试（0/负数/非整数/合法值四例）（`subagent/profile.py`、`tests/test_subagent.py`）。
- `/clear` 依赖 `hasattr(adelete_thread)` 静默不清：旧版 langgraph-checkpoint-sqlite 无该方法时持久状态原样保留，`/clear` 只清内存。现在按同一 db 路径开独立连接走 `delete_thread_data` 兜底删除检查点数据（`repl/app.py`）。
- 工具错误路径输出不截断：校验错误含完整入参 dump、异常消息可能极长，错误结果此前原样进上下文。现在 `run_tool` 三条错误路径（校验失败/超时/执行异常）同样过 `_truncate`（按字符，附截断说明）。补回归测试（`tools/base.py`、`tests/test_tools.py`）。
- `socket.getaddrinfo` shim 的全局锁竞争：DNS pin shim 常驻后，进程内所有 DNS（LLM API、MCP、会话存储）每次解析都要抢 `_PINS_LOCK` 查表——读路径改为无锁（CPython/GIL 下 `dict.get` 与 `list(dict.values())` 原子；写入方仍持锁），并发 pop 竞态由「取值后再判空」兜底（极端时短暂返回已注销但已校验的 pin，安全性不变）。shim 常驻不卸载的原因补注释说明（请求可能在途无法安全卸载，未 pin 路径是无锁透明转发）（`tools/webfetch.py`）。
- glob 不过滤噪音目录，与 grep 口径不一：`node_modules`/`.git` 内海量匹配可顶掉真实结果占满 200 条上限。现在 glob 同样按 SKIP_DIRS 过滤相对路径段（grep 两条路径本就跳过）。补回归测试（`tools/search.py`、`tests/test_tools.py`）。
- Python 3.10 下 bash 超时错误走错分支：bash 工具 raise 内建 `TimeoutError`，`run_tool` 只捕 `asyncio.TimeoutError`——3.11+ 两者同类，3.10 不是（requires-python >=3.10），内建超时落入通用 except，错误文案不一致。现在 `except (asyncio.TimeoutError, TimeoutError)` 双捕并统一归入超时文案。补回归测试（handler raise 内建 TimeoutError → 超时文案）（`tools/base.py`、`tests/test_tools.py`）。
- README「Shift+Tab 随时切换」措辞过强：实际仅在 REPL 等待输入时生效（prompt_toolkit 读输入阶段）；agent 回合运行期间终端被 Esc 监听器接管，按键序列被读走丢弃、不切换模式。已改为如实描述（回合结束后可用）（`README.md`，纯文档修正）。
- README 权限判定顺序与代码不一致：文档写 `deny > critical > yolo > plan > ask > …`，代码实际是 `deny > plan > critical > yolo > ask > …`（service.py 中 plan 在 #2）——代码行为是对的（plan 只读模式必须压过 critical：危险命令在 plan 下直接 deny 而非弹「需要确认」），文档漂移。README 已按代码顺序修正并注明理由（`README.md`，纯文档修正）。
- Stop hook 补充轮的隐式耦合：触发条件此前要求 `continue_turn and additional_context` 同时成立——只声明 `"continue": true` 的 hook 永远不触发补充轮；该语义未体现在字段命名也未写入 docstring。现在 `continue_turn` 单独即触发；有 additionalContext 用之，没有则给通用续跑指令（「请继续完成剩余工作」）。hooks 模块 docstring 补充 Stop 语义说明。补 REPL 级集成回归测试（continue 无 context 触发补充轮、注入通用指令）（`repl/app.py`、`hooks/runner.py`、`tests/test_repl.py`）。
- todo 清单实际跨会话残留，与 docstring 相反：`/new`、`/resume` 只 pop `read_state`，`todo_store` 从不清空——旧会话清单串台误导新会话的模型，`tools/todo.py` 声称「重启/换会话即清空」不成立。现在两处会话切换一并重置 `todo_store`。补回归测试锁定 `/new` 与 `/resume` 后清单为空（`repl/app.py`、`tests/test_session.py`）。
- CLI `sessions` 子命令硬编码默认库路径：`SessionStore()` 与 `delete_thread_data(None, …)` 均无视 `session.store_path` 配置——自定义存储时 CLI 列表/删除与 REPL 操作两套库，`sessions rm` 可能删错目标。现在与 REPL 同源：配置的 store_path 透传给元数据存储与检查点清理（缺省仍回落 `~/.langcode/state/`）。补回归测试：配置路径同时透传两处（`cli.py`、`tests/test_session.py`）。
- MCP JSON schema → pydantic 转换过浅：只映射顶层原始类型——嵌套 object 塌缩成 dict、array 丢元素类型；「required 但带 default」被降级为 `类型 | None`，下发模型的参数 schema 失真（模型可合法传 null）。现在 `_annotation_of` 递归展开：嵌套 object 生成嵌套 pydantic 模型（内部必填/类型语义保留）、array 递归取元素类型；required+default 保留真实类型与默认值；无 properties 的 object 与无法表达的组合类型（anyOf 等）仍回退 dict/str 保守处理。补嵌套/数组/必填默认值回归测试（`mcp_client.py`、`tests/test_mcp.py`）。
- Esc 监听实现两处瑕疵：① `_esc_watch` 函数内 `import termios/tty` 在 Windows（无 termios）抛 ImportError，且 watcher task 从未被 await——异常悬空，每回合刷「Task exception was never retrieved」、Esc 静默失效无降级提示；现在捕获 ImportError 静默降级为不监听。② 回合结束时 watcher 只被置 None、不 cancel/await——其 finally 的终端规范模式恢复（TCSADRAIN）可与下一轮 prompt_toolkit 的 raw 模式设置竞争，回合开始时的旧 attrs 覆盖 prompt_toolkit 终端状态，行编辑可能错乱；现在 `_run_turn` 收场时 cancel+await 监听器，确保终端恢复先于下一次 prompt（轮询间隔 50ms，等待上限约一个周期）。主循环 finally 的重复清理随之简化。补无 termios 降级回归测试（`repl/app.py`、`tests/test_repl.py`）。
- task 工具元数据低估风险 + 并行子代理竞态：`risk_level=LOW`/`side_effect_scope=SESSION` 按「只是转发 prompt」标注，但子代理继承父权限模式、可跑 bash 与写文件（能力上限是 SYSTEM 级）；`concurrent_safe=True` 使同批多个 task 并行 gather——并行子代理写同一工作区无互斥。现在按保守上限声明：`HIGH` + `SYSTEM` + `concurrent_safe=False`（同批 task 串行，消除同工作区竞态；并行探索走 workflow fan-out，其各带信号量与串行审批通道）。权限判定行为不变（task 本就因 read_only=False 在 build/edit 下确认）。改注释说明口径（`tools/task.py`）。
- renderer 的 error/info 仍把外部文本内插 rich markup：异常消息含 `[Errno 2]`、路径含 `[xx]` 等即被当样式标签吞字（0.2.0 修过工具卡片与 token 流两条路径，error/info 漏网）。现在前缀与正文分离打印，正文 `markup=False`、样式经 `style` 参数施加。补回归测试锁定 `[Errno 2]`/`[missing.db]` 不吞字（`repl/renderer.py`、`tests/test_repl.py`）。
- 工具管线超时对同步阻塞 handler 形同虚设 + rg 子进程无超时无回收：① grep 的 rg 子进程此前无任何时限，rg 卡死（巨型仓库/NFS）时工具无限等待，且早停读取后只在有结果时 kill；rg 可用性探测同步 `subprocess.run(timeout=5)` 直接阻塞事件循环最长 5 秒、失败后永久缓存。② glob 遍历、纯 Python grep、fs 读写在事件循环内做同步阻塞 I/O——`run_tool` 的 `asyncio.wait_for` 计时依赖循环空转，大文件/大目录期间连超时回调都被卡住。现在：rg 探测改异步子进程（超时 kill+wait，仍进程级缓存）；rg 读循环受 `RG_TIMEOUT_S`（默认 30s）约束，超时/取消路径一律 kill+wait 回收；glob 与纯 Python grep 移入 `asyncio.to_thread`；fs 三个工具的读写也经 to_thread。补 rg 卡死回归测试（杀进程 + 回退纯 Python 出结果）（`tools/search.py`、`tools/fs.py`、`tests/test_tools.py`）。
- workflow agent 步骤无任何超时：`timeout_ms` 字段此前只接线到 command 步骤（传给 bash 工具），agent 步骤完全不读取——模型卡死/单 turn 无限挂起时只有 max_turns 兜底，单 turn 内无时限，workflow 可无限挂起。现在 `_run_agent_step` 用 `asyncio.wait_for` 包住子代理回合，超时取消（SubagentRunner 的 finally 清理子线程、bash 工具按进程组回收），步骤产出「agent 步骤 X 超时（>Nms）」错误文本、流程继续；schema 字段注释同步说明两种类型的语义。补回归测试：挂起子代理 50ms 超时、后续步骤不受影响（`workflow/engine.py`、`workflow/schema.py`、`tests/test_workflow.py`）。
- .env 解析：闭引号后跟行内注释被误判为多行未闭合引号，吞掉后续所有行（实测 `A="hello" # c\nB=world\n` 解析为空——A、B 全丢）；与「兼容 python-dotenv 风格」的声明不符（python-dotenv 对该组合处理正确）。现在引号值按位置找闭引号：同行闭合且其后只有空白/注释 → 去引号取值；多行值的闭合行带注释同样支持；闭引号后跟非注释内容视为非法行整行忽略（不吞后续）。补三组回归测试（同行闭引号+注释、多行闭合行+注释、非法闭合行隔离）（`config/loader.py`、`tests/test_config.py`）。
- MCP 连接失败的 client 泄漏：`connect()` 在 `get_tools()` 成功后才把 client 存入 `_clients`，get_tools 抛异常时 client 对象被直接丢弃——`aclose` 永远关不到它，stdio 会话/子进程可能残留，与 0.2.0「防进程残留」的修复目标相悖。现在 get_tools 失败路径先 `_close_client`（从 aclose 抽出的单 client 关闭助手）再进入错误状态。补回归测试：FakeClient get_tools 抛错后必须收到 aclose（`mcp_client.py`、`tests/test_mcp.py`）。
- README 安全边界说明夸大元字符防护能力：只说「非安全沙箱」但未点破元字符防护的具体盲区——它只挡 shell 操作符拼接，挡不住工具自身的命令执行向量（`git clone ext::sh -c …`、`find -exec`、`python -c`、`awk system()` 等，实测 `bash:git *` allow 规则 + build 模式免确认放行 ext:: 向量）。现补充具体向量示例与「宽前缀 allow 规则可被借道执行任意命令，授权范围按需收紧」的指引（`README.md`，纯文档修正）。
- HEAD 提交 lint 不干净致 CI 必红：`ruff check .` 报 3 处（tests/test_mcp.py import 排序 I001、tests/test_permission.py 未用导入 F401、tests/test_tools.py 未用变量 F841），CI 在 push/PR 时跑同一命令。已全部清零（ruff --fix + 手工删除死变量），master 恢复 lint 全绿。
- workflow 使用一次性 PermissionService，会话级「总是允许」不互通：引擎此前自建 `PermissionService`，REPL 交互会话里用户批准的「总是允许」对 workflow command 步骤不生效（重复弹确认），workflow 内新批准的 always 也写进一次性服务、run 结束即丢。现在 `WorkflowEngine` 新增 `permission_service` 注入参数，REPL `run_workflow` 传入主服务——会话规则双向互通；headless（CLI 子命令）无注入时保持一次性服务行为。补两例回归测试：预置会话规则放行 command、workflow 内 always 写回主服务（`workflow/engine.py`、`repl/app.py`、`tests/test_workflow.py`）。
- workflow 中被 skip 的 output_step 崩掉整个 run：落盘阶段此前判断 `output_step not in result.outputs` 即抛 ValueError——步骤被 skip_if_empty / 空 fan-out 合法跳过时不在 outputs 里，所有步骤已跑完却整体失败，报错误导（步骤存在，只是被跳过）。现在查 `result.skipped` 区分两种情况：被跳过 → 写「被条件跳过，无输出」说明并正常收场；真不存在 → 加载期校验（schema.output_step 存在性）早已拦截。补回归测试锁定「skipped output_step 写说明不崩」（`workflow/engine.py`、`tests/test_workflow.py`）。
- REPL 中 Ctrl+C 中断回合后回合变孤儿任务继续运行：asyncio.run（py3.11+）把首次 SIGINT 转成主任务取消，`process_input` 在 `await run_task` 处捕获 CancelledError 后只做提示——回合任务本身未被取消，继续流式输出/写检查点，与用户下一轮输入并发操作同一 runner；「连续两次 Ctrl+C 强退」计数在该路径也永不生效（每次都被 process_input 吞掉，主循环看到的是正常返回）。现在抽 `_run_turn` 助手统一两种取消来源：Esc 路径（`_esc_interrupt` 置位）保持原语义（提示后返回 None）；外层取消路径显式 `run_task.cancel()` 并等待其收场（bash 子进程按进程组回收、检查点写入完成）再向上重抛，主循环照常计数。Stop hook 补充轮同路径复用该助手。补回归测试：外层取消后回合任务必须被就地取消收场（原测试把 CancelledError mock 在 `process_input` 入口，恰好绕开真实取消点）（`repl/app.py`、`tests/test_repl.py`）。
- edit_file 静默损坏非 UTF-8 / CRLF 文件：读写此前走 text mode（`read_text(errors="replace")` + `write_text`），① 非 UTF-8（GBK 等）文件的不可解码字节读入即变 U+FFFD，edit 后写回原字节永久丢失（实测改一行 ASCII 代码即触发）；② 通用换行翻译把 CRLF 文件静默改写为 LF。「先读后改」快照只防时序，防不了内容级损坏。现在 fs 三个工具一律字节保真：`_decode_file_bytes` 从字节解码（不走换行翻译，`\r\n` 原样保留）、写回用 `write_bytes`；非 UTF-8 文件 read_file 仍可查看（替换字符显示 + 头部警示），read_state 记 `utf8=False`，edit_file 拒绝编辑并给出转码建议（防 U+FFFD 写回）；CRLF 文件的多行 old_string（模型从显示复制的 LF 版本）自动按 `\r\n` 重试对齐。补 CRLF 保真、GBK 拒编辑原字节完好、write 字节回读三例回归测试（`tools/fs.py`、`tests/test_tools.py`）。
- deny 规则可被 shell 元字符逃逸（yolo 下实测绕过）：元字符防护此前无条件作用于三张规则表，deny 前缀规则（如 `bash:git push *`）遇到 `git push origin main && echo done` 这类拼接命令按"不命中"处理，逃出 deny 后在 yolo 下直通 ALLOW——违反「deny 最高优先、任何模式都无法放行」的承诺。现在元字符防护只作用于 allow/ask/会话放行（不命中 → 落入更低优先级判定，方向是收紧）；deny 表改为前缀命中即拒绝（`match_rule` 新增 `meta_tail_matches` 参数，`match_deny` 传 True），拼接命令无法逃过显式禁止。README 安全边界段落同步修正（原「allow/ask/deny/会话放行一致」不再成立）；补两例回归测试锁定 deny 方向的判定后果（此前只测 `match_rule` 返回值，未测后果）（`permission/rules.py`、`tests/test_permission.py`、`README.md`）。
- auto compact 触发后请求被 GLM 以 1214「messages 参数非法」拒绝：压缩摘要以 AIMessage 注入，而 `keep_recent_messages` 窗口可能恰好全落在纯工具循环里（最后一条 user 消息已在被摘要的旧段中），发出的请求 `[system, 摘要assistant, assistant(tool_calls), tool, …]` 不含任何 user 消息——GLM coding 端点要求 messages 至少含一条 user，实测以最小用例复现 code 1214。现在摘要改以 HumanMessage 注入（`compaction.summarize_messages` / `summarize_messages_chunked`，`graph.call_model` 取摘要的类型判断同步调整，`/compact` 手动压缩自动继承），补回归测试锁定「压缩后发送视图必含 user 消息」不变量（`agent/compaction.py`、`agent/graph.py`）。

## [0.2.0] - 2026-12-12

### Added

- CI 工作流：`.github/workflows/ci.yml` 在 push/PR 时跑 ruff + pytest（Python 3.10~3.12 矩阵，全部离线 MockModel）+ smoke.sh 端到端冒烟，测试与 lint 不再只靠本地自觉。
- 会话删除入口与检查点清理：会话数据此前只增不减（`SessionStore.delete` 无任何调用入口，且即使调用也只删元数据、checkpointer thread 数据成孤儿）。新增 REPL `/sessions delete <id 前缀>` 与 CLI `langcode sessions rm <id 前缀>`，删除时经 `adelete_thread` 一并清理检查点数据（新辅助 `session/store.py::delete_thread_data` 供无连接场景使用）；删除当前会话自动开启新会话（`repl/app.py`、`repl/commands.py`、`cli.py`）。
- 危险 bash 命令升级 critical：命中不可逆/系统级操作模式（`rm -rf /`、`dd` 写裸设备、`mkfs`、关机重启、fork 炸弹等，忽略大小写子串匹配）时即使 yolo 也强制确认。此前 CRITICAL 风险级别没有任何内置工具使用，yolo 的"critical 除外"防线为空；现经 `permission.critical_bash_patterns` 配置（默认列表可覆盖/清空），README yolo 行同步修正（`config/models.py`、`permission/service.py`）。
- 图片输入支持：用户消息直接指向图片文件（png/jpg/jpeg/gif/webp/bmp，相对或绝对路径）时自动构造 text + image_url（data URL）多模态内容块发送给模型（模型不支持多模态时由上游报错而非静默丢图），支持"看图调试"场景（`repl/app.py`、`agent/runner.py`）。

### Fixed

- bash 运行中取消（Ctrl+C）进程组成孤儿：取消只发生在超时路径（`killpg` 整组回收），运行中收到 `CancelledError` 时子进程继续跑。现在取消时同样按进程组整体 SIGKILL 并等待回收（等待失败不掩盖原始取消）（`tools/bash.py`）。
- `task` 工具的 `description` 死字段：TaskArgs 要求必填"任务简述（3-5 个词），用于展示"，但 handler 从未使用——徒增模型填写负担且与 TaskArgs 自相矛盾。已从 schema 移除该字段（`tools/task.py`）。
- hooks 串行执行使钩子多时事件循环延迟明显：每个事件内 hook 按配置顺序逐个 spawn 子进程（默认超时 60s/个），10 个 hook 就是最坏 10 分钟串行等待，无背压控制。现在事件内 hook 并发执行（受新增 `hooks.max_concurrent_hooks` 信号量背压，默认 4），总延迟压到最慢的单个 hook；阻断语义保持（任一 hook 阻断即整体 blocked）（`hooks/runner.py`、`config/models.py`）。
- .env 手写解析器简陋：只支持裸 KEY=VALUE，不认 `export` 前缀、行内注释与多行引号值，其他工具（python-dotenv 风格）写的 .env 迁移过来易踩坑（`KEY=va#lue` 还会把 `#` 保留进值）。解析器重写为 `_parse_dotenv`：支持 `export KEY=value` 前缀剥除、未加引号值的行内注释（须空格+#，不误伤 URL 中的 #）、单/双引号包裹的多行值与引号内 #、`KEY=` 空值保留、无 = 的行忽略（`config/loader.py`）。
- 工具输出按字节截断且无续读引导：64KB 字节截断会把中文腰斩成乱码，截断后模型不知如何分段获取（read_file 有 offset 可绕，bash/webfetch 无引导）。`_truncate` 改为按**字符**截断（不再产生乱码），`ToolSpec.max_chars`（默认 64K 字符）+ 新增 `resume_hint` 字段——bash/webfetch/read_file 各自附差异化续读引导（bash 建议更精确命令或管道分段、webfetch 建议 curl 过滤、read_file 提示 offset/limit 分页）（`tools/base.py`、`tools/bash.py`、`tools/fs.py`、`tools/webfetch.py`）。
- 测试全部基于 MockModel 离线，真实 API 的流式格式差异零覆盖：MockModel 把 tool_calls 全放在最后一个分片（index 0），与真实 API 的并行多调用、args 跨分片分段下发不符，"多分片批量聚合"这条生产路径无测试锁定。现在 MockModel 流式产出对齐真实 API：多个 tool_call 各带独立 index、同一调用的 args 跨分片分段（name/id 仅首段携带），并补并行调用聚合测试锁定该路径（`llm/mock.py`、`tests/test_llm.py`）。
- 子代理检查点线程只增不减：REPL task 派发把共享 checkpointer 传给子代理，每次派发写入一个独立 thread 的检查点数据，子会话是临时的（最终文本回传后无复用价值）却从不清理，长期使用 SQLite 库持续膨胀。现在 `SubagentRunner.run` 在子图运行结束后（成功或失败均经 finally）调用 `adelete_thread` 清理子线程（清理失败不影响子代理结果），`/sessions` 与检查点数不再随派发次数增长（`subagent/runner.py`）。
- token 估算对非 OpenAI tokenizer 有偏差且不可校准：一律用 cl100k_base（或字符启发式），GLM/DeepSeek 实际分词不同，压缩阈值只是近似，触发过晚比过早更危险且无调节手段。现在 `compaction.estimate_scale`（默认 1.0）把估算值按系数缩放后参与触发判断与分块预算，覆盖 auto compact、`/compact` 与摘要分块；`langcode estimate-tokens --text <样本>` 可离线估算文本 token 数辅助校准（`agent/compaction.py`、`cli.py`）。
- bash 继承完整环境变量导致凭据外泄：API key / token / secret 等以 `os.environ` 完整传入，用户批准的命令在 yolo/长期会话规则下可 `env` / `printenv` 读出密钥。现在按变量名剥离 `API_KEY` / `*_TOKEN` / `*_SECRET` / `*_PASSWORD` 等凭据类变量（只按名匹配，不误伤值中恰好含 token 的正常变量），工具描述同步告知模型（`tools/bash.py`）。
- LLM 调用无重试：网络抖动/429/5xx 直接击穿本轮，REPL 虽存活但本轮工作丢失、模型无法自恢复。`provider.max_retries`（默认 3）透传进 ChatOpenAI，覆盖全部模型与压缩摘要模型（`llm/factory.py`）。
- grep 纯 Python 实现在大仓库性能有限：整文件读入 + 单文件 2MB 跳过 + os.walk 全遍历，monorepo 场景明显偏慢。现在优先走系统 ripgrep（`rg --line-number --no-ignore` 多线程快路径，输出格式与纯 Python 版一致），rg 缺失或执行/解析失败时自动回退纯 Python（2MB 上限、噪音目录跳过等行为不变）（`tools/search.py`）。
- auto compact 摘要请求可能自己撑爆窗口：`summarize_messages` 把全部旧消息拼成一个请求发出，压缩发生在上下文逼近上限时，这次摘要调用自身可能超窗报错且无重试。现在旧段超过单次预算（默认窗口 1/4，下限 8k token）时按 token 预算贪心分块、逐块摘要后让模型合成一份摘要（`_split_into_chunks` + `summarize_messages_chunked`）；小块直接单次摘要不发无谓合并调用；`/compact` 手动压缩同样走分块（`agent/compaction.py`、`repl/app.py`）。
- webfetch DNS 钉死全局互斥锁使并发抓取串行：请求期间替换模块级 `socket.getaddrinfo` 并持模块锁全程，并发 webfetch 被强制排队、形同虚设。改为进程级 pin 注册表——shim 一次性安装常驻，不同主机各自登记/注销已校验的 pin（互斥只覆盖注册表读写瞬间），并发互不阻塞（`tools/webfetch.py`）。
- workflow 模板插值无长度控制：`render_template` 把前序步骤输出全文注入后续 prompt（scan→review→report 级联放大），可能撑爆模型窗口且不受 auto compact 保护（压缩只作用于会话消息）。新增 `build_interp_values`：inputs/前序输出/fan-out item 注入前逐值裁剪到 20,000 字符并附加截断提示（`workflow/engine.py`）。
- webfetch SSRF 防线的 DNS rebinding 残余（TOCTOU）：`assert_public_host` 校验与实际连接是两次独立解析，攻击者控制的 DNS 可在校验时返回公网 IP、连接时 rebinding 到内网。改为"解析即钉死"——校验通过的 addrinfo 直接注入 `socket.getaddrinfo`，本次请求（含每跳重定向重新钉死）的 TCP 连接使用同一批已校验 IP；并发请求经模块级锁串行 patch（`tools/webfetch.py`）。
- 死依赖 `pydantic-settings`：pyproject 声明但 src/tests 全无引用（配置体系直接用 pydantic BaseModel + 自研分层合并），已从依赖列表移除。
- README plan 模式行措辞漂移：仍写「只放行 read_file/glob/grep/webfetch 等」，未反映 todo_write 已在 plan 放行（todo_write 只写会话内清单、无文件/命令副作用）；更新为如实描述。
- 连续两次 Ctrl+C 强退带裸 traceback：REPL 内首次 Ctrl+C 已捕获为"中断本轮"，二次向上传播时 `cli.main` 未处理 KeyboardInterrupt，直接穿透 `asyncio.run` 打印堆栈。现在安静输出"已中断"并以惯例退出码 130 退出（`cli.py`）。
- `depends_on` 自依赖静默忽略：拓扑排序实现显式跳过 `dep == step.id`，步骤声明 `depends_on: [自身]` 能通过校验并照常执行，依赖语义无声丢失。现在加载期报错（`workflow/schema.py`）。
- glob/grep 权限规则主体错位：`subject_of` 按固定键序取 `path` 优先于 `pattern`，而搜索类工具的主参数是 `pattern`——`glob:*.py` 这类规则实际拿目录 path 对比、永不按预期命中。`subject_of` 改为按工具选择主参数键序（glob/grep 先 `pattern` 后 `path`），其余工具不变（`permission/rules.py`）。
- `critical_bash_patterns` 子串误报：单词模式（`halt`、`reboot` 等）按无词边界的子串匹配，yolo 下 `echo halted` 实测触发 always-ask——误报方向安全但削弱 yolo 可用性、诱导用户无脑确认。单词模式改为词边界匹配（`halt` 命中裸命令/独立词、不误报 `halted`），含空白的短语模式（`rm -rf /`）保持子串匹配，配置注释同步说明语义（`permission/service.py`、`config/models.py`）。
- workflow 子代理未接入上下文压缩：REPL 的 task 派发传了 `compaction_config`，workflow 引擎构造 `SubagentRunner` 时没传——同一条子代理路径两套行为，workflow 长任务的子上下文可能撑爆窗口。现在引擎同样传入 `config.compaction`（`workflow/engine.py`）。
- workflow fan-out 并发审批互踩：`parallel_for` 各项经 gather 并发执行，多项同时需要确认时会并发调用 `InteractiveApprovalBroker`（多个 rich Confirm 在线程中同时打印、竞争 stdin），REPL 下确认弹层交错、输入归属不明。新增 `SerializedApprovalBroker` 互斥壳，workflow 引擎统一包壳后下发——command 步骤闸门与子代理派发共用同一条串行审批通道，同一时刻只弹一个确认（`permission/broker.py`、`workflow/engine.py`）。
- REPL 工具输出渲染吞富文本标记：工具参数/输出被内插进带 rich 标记的格式串后 `console.print`，输出中的 `[stderr]`、`[exit code: N]`、`[ -x f ]` 等被当作 markup 标签静默吞掉（verbose 与非 verbose 分支实测均丢字），bash 输出的 stderr 标头与退出码在终端不可见。现在标记只用于 `✓/✗` 前缀行，参数与正文一律 `markup=False` 打印（`repl/renderer.py`）。
- 权限元字符防护漏 `${` 参数展开：`SHELL_META_CHARS` 已覆盖 `$(`、反引号、重定向等，但 `${` 缺失——`bash:git *` 这类前缀规则实测仍放行 `git status ${HOME}`，展开结果可携带任意命令片段借道放大授权。`${` 已补入元字符列表（进程替换 `<(` 由既有 `<` 覆盖），测试补充对应用例（`permission/rules.py`）。
- CI 冒烟步骤必失败：`smoke.sh` 硬编码 `$ROOT/.venv/bin/langcode`，而 CI 直接 `pip install -e ".[dev]"` 装进系统解释器、不建 `.venv`，冒烟关卡必然找不到入口。现在优先用项目 `.venv`，缺失时回退 PATH 中的 `langcode` 命令（`scripts/smoke.sh`）。
- 异步路径上的同步 SQLite：REPL 事件循环内直接调用 `SessionStore`（同步 sqlite3）会阻塞主线程。异步热路径（建会话、改标题、删会话）改为 `asyncio.to_thread` 执行；连接以 `check_same_thread=False` 打开并加锁串行化，同步调用入口（CLI 子命令、slash 列表）不受影响（`repl/app.py`、`session/store.py`）。
- 打包元数据脆弱：`license = "MIT"`（PEP 639 SPDX 字符串）需要 setuptools>=77 才能构建，而 build-system 只声明 `>=68`，旧构建环境会直接失败；build 要求提升为 `setuptools>=77` 并注明原因（`pyproject.toml`）。
- glob 200 条匹配上限静默截断无提示，模型会误以为结果完整；截断时附加说明行引导缩小范围；grep 模块文档补充"纯 Python 实现、超大仓库性能有限"的已知取舍说明（`tools/search.py`）。
- 系统提示词平台信息硬编码"linux"：在 macOS/Windows 上会向模型报告错误的平台、影响命令建议；改为 `platform.system()`/`platform.machine()` 实时取值（`agent/prompts.py`；bash 工具的 `LC_ALL` 平台限定已在 bash 隔离提交中处理）。
- aiosqlite 直接 import 但未声明依赖：`repl/app.py` 依赖 langgraph-checkpoint-sqlite 的传递依赖，上游变动即断；pyproject 显式声明 `aiosqlite>=0.19`。
- explore 内置子代理白名单与 plan 权限冲突：白名单含 `todo_write`，但子代理 `permission_mode="plan"` 时 `todo_write`（read_only=False）必被闸门拒绝——白名单给了也用不了。`todo_write` 只写会话内内存清单、无文件/命令副作用，标记 `allowed_in_plan_mode=True`，plan 只读探索模式放行（与主流编码 agent 的 plan 模式允许 TodoWrite 一致）；真正的文件写操作在 plan 下仍被拒绝（`tools/todo.py`）。
- 死配置与静默降级：`workflow.step_timeout_ms`、`workflow.allow_nested_task` 从未被执行引擎读取（引擎用步骤自身 `timeout_ms`，嵌套由 profile 的 `allow_subagents` 控制），已移除（pydantic 默认忽略未知键，旧配置文件不受影响）；hooks `PermissionRequest` 是死分支（不在支持事件表）已删；`hooks.events` 事件名拼错此前静默不执行，现在加载期报错；agent frontmatter `permission_mode` 写非法值此前静默降级为 auto，现在该文件被跳过并在会话就绪时提示原因；删除从未被调用的 `AgentProfile.merged()`（`config/models.py`、`hooks/runner.py`、`subagent/profile.py`、`repl/app.py`）。
- 文档与实现不符：① README REPL 命令表漏 `/mode`、`/workflow`、`/exit`（已补全并标注 `/sessions delete`）；② `tools/todo.py` 注释宣称"REPL 层负责渲染；跨会话持久化由 session 存储承担"，两者均不存在，注释改为如实描述（内存态、不跨会话）；③ CHANGELOG 宣称的"独立压缩摘要模型参数"实际未接线且无配置字段——现新增 `compaction.model` 配置并在 REPL 装配中传入，生产可配更便宜的摘要模型（README 配置示例同步）。
- MCP 集成收尾与元数据不严谨：`McpManager.aclose` 只清引用、从不调用底层关闭（旧版 adapters 持有持久 stdio 会话时子进程残留）；桥接工具元数据一刀切为"并发安全 + NETWORK 范围"，写文件的 MCP 工具也进并行批次、edit 模式外的副作用标注失真，超时固定 60s。现在 aclose 尽力调用 client 的 `aclose/close`（新版权每次调用建会话，无持久连接），元数据按保守上限声明（非并发安全、SYSTEM 范围、edit 模式仍确认），新增 server 级 `mcp.tool_timeout_ms`（默认 120s）控制单次调用超时（`mcp_client.py`、`repl/app.py`、`config/models.py`）。
- bash 子进程管理粗糙：stdin 未重定向（交互式命令会吃掉 REPL 终端的用户输入而非只是"挂起"），超时 `kill` 只杀 shell、后台派生的子进程成孤儿继续跑。现在 stdin 接 `/dev/null`（`cat` 等立即 EOF 退出）、`start_new_session` 独立进程组启动，超时按进程组整体 SIGKILL；`LC_ALL=C.UTF-8` 只在 Linux 下设置（macOS 无此 locale），工具描述同步更新（`tools/bash.py`）。
- webfetch 无 SSRF 防护：任意 URL 直接抓取且 plan/build 模式免确认放行，prompt 注入即可借道探测内网/云元数据端点。现在目标主机（含每一跳重定向，改为手动跟随、跳数上限 5）解析出的 IP 落在私网/回环/链路本地/保留/多播/CGNAT 段即拒绝，非 http/https scheme 改走统一错误通道；顺手修正复制粘贴遗留的 `_SCRIPT_RE` 变量名（实为空白折叠器）（`tools/webfetch.py`）。
- `depends_on` 只校验不执行（伪 DAG）：引擎此前严格按声明顺序线性执行，depends_on 仅是静态检查。现改为按 depends_on 拓扑排序执行（Kahn 算法，同级保持声明顺序），允许乱序声明（如 report 写在最前、依赖 scan），成环与引用不存在的步骤在加载期报错；`parallel_for`/`skip_if_empty` 仍要求前向引用。README 能力表同步为"depends_on 拓扑 DAG"（`workflow/schema.py`、`workflow/engine.py`）。
- workflow fan-out 健壮性差：`parallel_for` 并发子代理一项失败即整体崩（gather 不带 return_exceptions），且项数无上限——前序输出有多少非空行就派发多少子代理，一行异常输出可放大成上百次 LLM 调用。现在单项失败转为该项的错误文本（汇总步骤可见、流程继续），新增 `workflow.max_fanout_items`（默认 50）超出截断并提示（`workflow/engine.py`、`config/models.py`）。
- agent 运行中 Ctrl+C 无处理：异常直接穿透 REPL 主循环带 traceback 崩退。现在运行期取消/中断被捕获为"中断本轮"，REPL 存活可继续输入；连续两次 Ctrl+C 仍保留强制退出语义，输入提示符处的 Ctrl+C 行为不变（`repl/app.py`）。
- auto compact 触发时机不可靠：token 估算降级实现 `len//2` 对中文低估约 2~3 倍（中文实际约 1 token/字），且预算不含系统提示词——两者叠加可能让压缩触发过晚、直接撞上下文窗口上限。启发式改为 CJK 约 1 token/字 + 其他字符约 0.25 token/字，`call_model` 把系统提示词作为固定开销计入预算判断，注释与实现对齐（`agent/compaction.py`、`agent/graph.py`）。
- 权限规则前缀匹配可被 shell 元字符借道绕过：`bash:git *` 之类的 allow 规则（以及会话级"总是允许"）此前会放行 `git status; rm -rf /` 这类拼接命令；现在前缀匹配的剩余部分出现 `;` `&&` `||` `|` `&` 反引号 `$(` 换行 重定向等操作符即视为不命中（精确匹配不受影响），配置规则与会话放行共用同一防线（`permission/rules.py`、`permission/service.py`、README 安全边界说明）。
- "先读后改"校验形同虚设：`_read_state` 是模块级全局 dict，跨会话残留且永不失效——新会话未读过也能直接 edit、文件被 bash/外部改掉后仍按过期内容编辑。现迁移到 `ToolContext.extra["read_state"]`（会话级），记录读取时的 mtime_ns/size 快照，write/edit 前同时校验"本会话读过"与"读取后未被外部修改"，`/new`、`/resume` 切换会话即作废旧快照（`tools/fs.py`、`repl/app.py`）。
- `/workflow run` 运行期异常击穿 REPL 主循环：slash 命令的挂起协程现在被捕获渲染为错误，REPL 存活可继续输入；`langcode workflow` 子命令同样改为可读错误 + 非零退出码，不再打印裸 traceback；`output_step` 引用不存在的步骤从运行期提前到加载期校验（`repl/app.py`、`cli.py`、`workflow/schema.py`）。
- `/clear` 在 checkpointer（默认交互模式）下不清上下文：只清了内存 `history` 而持久化状态原样保留，下一轮消息仍从检查点恢复；现在直接删除整个 thread 的检查点数据，下一轮从全新状态开始（`repl/app.py`、`repl/commands.py`）。
- workflow `command` 步骤绕过权限系统：bash 命令步骤现与交互式 bash 走同一权限闸门（deny > critical > yolo > … > 模式默认），无审批 broker 时退化为全拒（宁拒勿放）；headless 下运行含 command 步骤的 workflow 需 yolo、allow 规则或交互确认（`workflow/engine.py`、`scripts/smoke.sh`）。

## [0.1.0] - 2026-12-11

### Added

- `/mode` 命令：查看或切换权限模式（`/mode <plan|build|edit|yolo>`），切换时同步配置、权限服务与审批 broker；已构建的 runner 闸门一并更新 broker，避免从 yolo 切回 build 时沿用全放行（`repl/commands.py`、`repl/app.py`、`agent/runner.py`）。
- .env 自动加载：从 `.venv` 同级目录读取 `.env`（非 venv 回退当前目录），自动并入配置（KEY=VALUE、忽略注释、剥离成对引号），层级位于项目配置之后、真实环境变量之前；`resolve_api_key` 同步支持从 `.env` 读取自定义 `api_key_env`（`config/loader.py`）。
- 文档与端到端验证：README 全功能文档（安装/配置参考/权限模式表/workflow 写法/REPL 命令/架构）、scripts/smoke.sh 离线端到端冒烟（版本 → -p agent loop → 会话落库 → workflow agent+command+落盘 → 非法配置报错）。
- MCP 客户端集成：MultiServerMCPClient 逐 server 连接（stdio/http/sse，单 server 失败降级为状态提示不中断会话）；工具桥接为 mcp__<server>__<tool> 命名的 ToolSpec 注册进统一注册表（JSON schema → pydantic 模型转换）；/mcp 状态命令；依赖可选安装 `-e ".[mcp]"`；FastMCP stdio server 端到端测试（`mcp_client.py`）。
- hooks 生命周期钩子：进程 hooks（stdin JSON → stdout JSON，exit 2 = 阻断，超时/非 JSON/非零退出记录失败不中断主流程）；事件 SessionStart（附加上下文注入首轮）、UserPromptSubmit（阻断或前置上下文）、PreToolUse（先于权限闸门，可阻断工具）、PostToolUse（反馈回灌工具消息）、Stop（continue+上下文触发一次补充轮）；matcher 正则过滤；/hooks 命令（`hooks/`）。
- 技能系统：SKILL.md 发现（项目 .langcode/skills/<name>/ 与 ~/.langcode/skills/，坏文件跳过不拖垮发现）、描述目录注入系统提示词（匹配场景时先加载再执行）、skill 工具按需加载正文（未知技能走统一错误通道）、/skills 命令；examples/skills/release-commit 发布提交规范示例（`skills.py`、`tools/skill.py`）。
- workflow 引擎：YAML 声明式（inputs/steps/output_file/output_step），pydantic schema + 图结构校验（id 唯一、依赖只向前、parallel_for/skip_if_empty/agent 引用合法）；步骤类型 agent（派发子代理，复用 SubagentRunner，默认禁止再派发 task）与 command（bash，输出剥离 exit code 行）；parallel_for 按前序输出逐行 fan-out（{item} 模板 + max_concurrency 信号量并行）；skip_if_empty 条件跳过；模板渲染 {inputs}/{前序步骤}/{item} 不识别占位符原样保留；报告写 output_file（默认最后 agent 步骤产出）；/workflow list|run 命令与 `langcode workflow` 子命令；examples/workflows/code-review.yaml 三步评审示例（`workflow/`）。
- 多 agent 子代理：AgentProfile（markdown frontmatter：tools 白名单/model/max_turns/permission_mode）与发现机制（项目 .langcode/agents + ~/.langcode/agents，同名覆盖内置）；内置 general-purpose 与 explore（只读）；task 工具派发 → 独立子图（独立 session/工具裁剪/独立权限服务）跑到完成回灌父会话，子代理默认禁止再派发防递归；子代理工具事件镜像父 UI；系统提示词注入 agent 目录；/agents 命令；examples/agents 示例（`subagent/`、`tools/task.py`）。
- 上下文压缩：token 估算（tiktoken 优先、字符启发式降级）、视图级 microcompact（裁剪旧的大段工具结果、不改持久状态）、auto compact（上下文逼近窗口上限时模型生成结构化摘要，RemoveMessage 持久化删除旧消息、工具链不拆散）、`/compact` 手动压缩命令（checkpointer 下经 aupdate_state 持久化）、独立压缩摘要模型参数（生产可配更便宜模型）（`agent/compaction.py`）。
- 会话持久化与恢复：LangGraph AsyncSqliteSaver 检查点（消息状态按 thread_id 落 SQLite）+ 会话元数据表（标题/工作目录/模型/时间戳）；首个用户输入自动生成标题；`/sessions /resume /new` 命令、`langcode sessions` 子命令与 `--resume` 启动参数；退出时释放 aiosqlite 连接（`session/`）。
- 权限系统：plan/build/edit/yolo 四种模式；判定顺序 deny 规则 > critical 风险 always-ask（压过 yolo）> yolo 直通 > plan 只读 > ask 规则 > allow 规则 > 会话级放行 > 模式默认策略；规则支持 `tool`、`tool:content` 精确与前缀（尾随 `*`）匹配；审批 broker（REPL 交互确认 + "总是允许"会话规则 / headless 自动拒绝）；权限闸门接入工具执行管线，拒绝转 ToolMessage 回灌模型（`permission/`）。
- 终端 REPL 与无交互模式：rich 流式渲染（token 逐字、工具调用/结果卡片、错误高亮）、slash 命令（/help /model /tools /permissions /clear /version /quit），`--permission-mode` 覆盖模式、`-p` 单轮 headless 模式、`-C` 工作目录、`-v` 完整工具输出；REPL 跨轮维护对话历史（`repl/`、`cli.py`）。
- LangGraph 核心 agent loop：`call_model ↔ run_tools` StateGraph 循环、系统提示词 section 化组装（身份/环境/工具规则/输出风格）、并发安全分批调度器、事件流运行器（token / 工具调用 / 工具结果 / 最终消息回调），turn 上限兜底（`agent/`）。
- 内置工具集：bash / read_file / write_file / edit_file / glob / grep / webfetch / todo_write / todo_read。ToolSpec 元数据（只读、破坏性、风险级别、副作用范围、超时、并发安全）+ 统一执行管线（pydantic 入参校验、超时控制、64KB 输出截断），错误转结果回灌模型自纠错；文件编辑强制"先读后改"（`tools/`）。
- 分层配置系统：内置默认 < `~/.langcode/config.json` < 项目 `.langcode/config.json` < `langcode_*` 环境变量，pydantic 统一校验，损坏/非法配置报错带来源路径（`config/`）。
- 模型接入：OpenAI 兼容工厂（默认智谱 GLM，可配 DeepSeek/Kimi 等任意兼容端点）与离线 `MockModel`（脚本化多步工具调用、流式分片），`langcode_MOCK=1` 零配置体验（`llm/`）。
- 项目脚手架：`pyproject.toml`（entry point `langcode`）、`.gitignore`、`.env.example`、README 与 CHANGELOG 骨架，依赖统一使用国内清华源 pip 安装。

### Fixed

- 自修改源码时 agent 空回复退出：`edit_file` 的 `old_string` 未命中时，错误提示附带文件中真实的相关片段（带行号），配合系统提示词"工具失败先重读再重试、不要结束任务"，让模型能纠正幻觉出的原文并继续完成修改，而不是直接放弃结束会话（`tools/fs.py`、`agent/prompts.py`）。
- 会话恢复：`-p` 一次性模式配合 `--resume ID` 时不再忽略恢复参数，先恢复会话再执行单轮 prompt，会话不存在则报错返回 2（`cli.py`）；同时修复 `REPLApp` 初始化时 runner 线程 id 与会话元数据 id 不一致的问题（runner 拿到空 thread_id 后另生成 uuid，导致检查点写在一个线程、恢复时查另一个线程），新会话统一使用同一 id，恢复后模型可正确看到历史（`repl/app.py`）。
- API key 定位一致性：`resolve_api_key` 新增 `cwd` 参数，`build_model` 透传，REPL 以 `working_dir` 传入，避免 `-C` 指定目录时 key 解析与配置加载读不同 `.env`（`config/loader.py`、`llm/factory.py`、`repl/app.py`）。
- `--resume` 帮助文案修正为同时适用 REPL 与 `-p` 一次性模式；`-p` 退出码提取为可读判断（run_once 返回 None 表示未产出最终回答，仍视为失败退出）（`cli.py`）。
