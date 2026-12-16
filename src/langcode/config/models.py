"""配置数据模型（pydantic）。

配置分为 provider / permission / compaction / session /
workflow / hooks / mcp 七大块，全部带生产可用的默认值。
"""

from __future__ import annotations

from typing import Literal

import pydantic
from pydantic import BaseModel, ConfigDict, Field


class StrictBaseModel(BaseModel):
    """配置模型基类：未知键加载期报错。

    pydantic 默认忽略未知键——config.json 把 `permission` 拼成
    `persmission`、或在块里写错字段名都会静默失效，且与 0.2.0
    「hooks 事件名拼错加载期报错」的标准不一致。forbid 后未知键
    走既有 ValidationError → ValueError（带来源路径）通道。
    """

    model_config = ConfigDict(extra="forbid")

PermissionMode = Literal["plan", "build", "edit", "yolo"]
# 模式的唯一事实来源：合法性校验与 Shift+Tab 循环顺序共用（按此顺序逐一切换）
PERMISSION_MODES: tuple[PermissionMode, ...] = ("plan", "build", "edit", "yolo")


class CircuitBreakerConfig(StrictBaseModel):
    """LLM 调用熔断：持续失败时快速失败，避免每轮走完整重试链空耗时间。"""

    enabled: bool = True
    # 连续失败 N 次后熔断（熔断期间直接拒绝调用，不发起真实请求）
    failure_threshold: int = Field(default=3, ge=1)
    # 熔断开启后的恢复窗口（秒）：窗口结束放一个探测请求，成功则关闭熔断
    recovery_seconds: float = Field(default=30.0, gt=0)


class ProviderConfig(StrictBaseModel):
    """OpenAI 兼容模型提供方配置，默认指向智谱 GLM。"""

    base_url: str = "https://open.bigmodel.cn/api/paas/v4/"
    model: str = "glm-4.7"
    # 从哪个环境变量读 API key；显式 api_key 优先但写入配置文件不安全
    api_key_env: str = "langcode_API_KEY"
    api_key: str | None = None
    temperature: float = 0.7
    max_tokens: int = 8192
    timeout_seconds: float = 300.0
    # API 瞬时错误（429/5xx/连接失败）自动重试次数；0 关闭
    max_retries: int = Field(default=3, ge=0, le=10)
    # LLM 熔断器：持续失败时快速失败（避免每轮走完整重试链空耗时间）
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    # 离线 mock 模型（测试用，无需 API key），等价环境变量 langcode_MOCK=1
    mock: bool = False


class ParamRule(StrictBaseModel):
    """参数级规则：按工具入参的值做前缀/精确匹配（补工具内容规则的粒度缺口）。

    适用场景：内容规则（`bash:git *`）只能匹配单一主体参数，而
    「write_file 的 file_path 以 /etc/ 开头时拒绝」这类按其他入参字段
    判定的诉求表达不了。param 为入参名（如 file_path），value 尾随 * 为
    前缀匹配，否则精确匹配；param 缺失或非字符串时不命中（不能基于
    不存在的值判定）。
    """

    tool: str = Field(description="工具名（* 表示所有工具）")
    param: str = Field(description="入参名（如 file_path）")
    value: str = Field(description="值（尾随 * 前缀匹配，否则精确）")
    action: Literal["deny", "ask", "allow"] = "deny"


class ParamRulesConfig(StrictBaseModel):
    """参数级规则表：deny 紧随配置 deny 规则之后判定，其余同内容规则位次。"""

    rules: list[ParamRule] = Field(default_factory=list)


class PermissionConfig(StrictBaseModel):
    """权限模式与规则（规则在权限功能提交中生效）。"""

    mode: PermissionMode = "build"
    allow: list[str] = Field(default_factory=list)
    ask: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)
    # 命中不可逆/系统级操作时升级为 critical：always-ask 压过 yolo。
    # 含空白的模式按子串匹配（命令先做空白归一化，多空格/tab 变体不逃逸），
    # 单词模式按词边界匹配（"halt" 不误报 "echo halted"）。
    # 默认列表只收"不可逆/系统级"操作，日常构建测试命令不受影响；
    # 仍属授权粒度非沙箱——长选项（rm --recursive --force /）等更冷门变体
    # 不在字面匹配覆盖内，高危场景请配合 deny 规则收紧。
    critical_bash_patterns: list[str] = Field(
        default_factory=lambda: [
            "rm -rf /",
            "rm -rf ~",
            "rm -rf /*",
            "rm -fr /",
            "rm -fr ~",
            "rm -fr /*",
            "mkfs.",
            "dd if=",
            "of=/dev/",
            "> /dev/sd",
            "chmod -R 777 /",
            "shutdown",
            "reboot",
            "poweroff",
            "halt",
            "init 0",
            "init 6",
            ":(){ :|:& };:",
        ]
    )
    # 参数级规则（可选）：按入参值放行前缀/精确匹配，粒度到入参字段——
    # 内容规则只能匹配单一主体参数（如 bash 的 command），写「write_file 的
    # file_path 以 /etc/ 开头时拒绝」这类规则需要参数级扩展
    param_rules: ParamRulesConfig = Field(default_factory=ParamRulesConfig)
    # 会话级「总是允许」规则的过期时间（秒）：None = 永不过期（默认，
    # 兼容既有行为）；设为有限值时规则在授予 N 秒后自动失效——长期会话
    # 下规则累积放大授权的风险（安全敏感场景的推荐设置）
    session_rules_ttl_seconds: int | None = Field(default=None, ge=1)


class CompactionConfig(StrictBaseModel):
    """上下文压缩阈值。

    context_window_tokens 以主模型窗口为基准（默认 1M；换小窗口模型时
    应按实际值下调，否则压缩不会及时触发）。
    """

    enabled: bool = True
    context_window_tokens: int = 1_000_000
    buffer_tokens: int = 13_000
    reserve_output_tokens: int = 8_192
    keep_recent_messages: int = 6
    # 压缩摘要独立模型名（生产可配更便宜的模型）；None 复用主模型
    model: str | None = None
    # 摘要模型的上下文窗口（token）：compaction.model 配置为小窗口模型时声明
    # 其窗口，分块摘要预算以其为上限——否则按主模型窗口 1/4 推导的块预算
    # 会让摘要请求自身撑爆摘要模型的窗口。None 时按主模型窗口推导
    model_window_tokens: int | None = Field(default=None, ge=1)
    # token 估算校准系数：估算值 × 该系数 ≈ 实际 token 数。
    # cl100k_base（OpenAI）与 GLM/DeepSeek 分词不同；调大更保守（提前压缩），
    # 调小更激进。`langcode estimate-tokens --text <样本>` 可用真实文本校准。
    estimate_scale: float = Field(default=1.0, gt=0)


class SearchConfig(StrictBaseModel):
    """搜索工具配置：glob/grep 额外跳过的目录名（项目内置 SKIP_DIRS 之外）。"""

    # 附加跳过目录（如 tests/fixtures、.storybook 等项目特定噪音目录）：
    # 内置 SKIP_DIRS 覆盖通用依赖/缓存目录，项目特化目录在此补充
    skip_dirs: list[str] = Field(default_factory=list)


class SessionConfig(StrictBaseModel):
    """会话存储位置；None 时落到 ~/.langcode/state/。"""

    store_path: str | None = None


class WorkflowConfig(StrictBaseModel):
    # parallel_for fan-out 单步最多派发的项数；超出截断并提示，防一行异常输出放大成上百次 LLM 调用
    max_fanout_items: int = Field(default=50, ge=1)
    # 步骤执行失败（瞬时异常：LLM 网络抖动、子代理崩溃等）的重试次数；
    # 0 = 关闭。逻辑性失败（返回的错误文本，如权限拒绝、超时提示）不重试
    step_retries: int = Field(default=1, ge=0, le=5)


class HookDefinition(StrictBaseModel):
    type: Literal["process"] = "process"
    command: str
    args: list[str] = Field(default_factory=list)
    timeout_ms: int | None = None


class HookMatcherGroup(StrictBaseModel):
    matcher: str | None = None
    hooks: list[HookDefinition] = Field(min_length=1)


# hooks 支持的生命周期事件（单一事实来源：配置校验与 HookRunner 共用）
HOOK_EVENTS = ("SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")


class HooksConfig(StrictBaseModel):
    enabled: bool = False
    timeout_ms: int = 60_000
    max_output_bytes: int = 32_768
    # 同一事件内并发执行的 hook 上限（背压）：钩子多时防止大量子进程同时
    # spawn 拖垮事件循环；串行语义下（单 hook）不受影响
    max_concurrent_hooks: int = Field(default=4, ge=1, le=32)
    # hook 子进程资源上限（None = 不限制）：失控/恶意 hook 消耗系统资源的
    # 沙箱防线——内存超限触发 MemoryError 失败（不阻断主流程），CPU 超限
    # 由 SIGXCPU 终止（退出码 128+24 记为失败）
    max_memory_mb: int | None = Field(default=None, ge=1)
    max_cpu_seconds: float | None = Field(default=None, gt=0)
    events: dict[str, list[HookMatcherGroup]] = Field(default_factory=dict)

    @pydantic.model_validator(mode="after")
    def _validate_event_names(self) -> HooksConfig:
        """事件名拼错在加载期报错（此前静默忽略，hook 永不执行很难排查）。"""
        unknown = sorted(set(self.events) - set(HOOK_EVENTS))
        if unknown:
            raise ValueError(
                f"hooks.events 含未知事件名: {', '.join(unknown)}（支持: {', '.join(HOOK_EVENTS)}）"
            )
        return self


class McpServerConfig(StrictBaseModel):
    type: Literal["stdio", "http", "sse"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    # server 声明只读（如文档查询类 server）：桥接工具标 read_only，
    # plan/build 模式免确认、同批可并行——MCP 工具能力本地不可知的
    # 保守默认之外，给可信 server 一个收窄声明的出口
    read_only: bool = False
    # 连接/发现超时
    timeout_ms: int = 30_000
    # 单次工具调用超时（长任务 server 可调大）
    tool_timeout_ms: int = 120_000


class McpConfig(StrictBaseModel):
    enabled: bool = True
    servers: dict[str, McpServerConfig] = Field(default_factory=dict)


class langcodeConfig(StrictBaseModel):
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    permission: PermissionConfig = Field(default_factory=PermissionConfig)
    compaction: CompactionConfig = Field(default_factory=CompactionConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    hooks: HooksConfig = Field(default_factory=HooksConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)
