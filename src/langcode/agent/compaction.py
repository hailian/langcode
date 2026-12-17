"""上下文压缩实现。

预算思路：
- token 估算：优先 tiktoken（可选依赖），缺省用字符数启发式
- microcompact：发给模型的视图里裁剪旧的大段工具结果（不改持久状态）
- auto compact：上下文逼近窗口上限时，用模型生成结构化摘要替换旧消息
  （经 RemoveMessage 真正从状态中移除，checkpointer 一致）
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage

from langcode.config.models import CompactionConfig

# 旧工具结果超过该长度才参与 microcompact
MICROCOMPACT_MIN_CHARS = 500
SUMMARY_PROMPT = """\
你是上下文压缩器。请把以下对话历史压缩为结构化摘要，供后续对话使用，必须包含：
1) 用户的目标与约束
2) 已执行的操作、工具调用与结果要点
3) 涉及的关键文件路径与已做出的决策
4) 未完成事项与下一步建议
直接输出摘要正文，不要客套。"""


def estimate_tokens(text: str, scale: float = 1.0) -> int:
    """单段文本 token 估算；tiktoken 缺省时用字符启发式。

    启发式与常见 tokenizer 的量级对齐：CJK 字符约 1 token/字，
    其他字符（拉丁/空白/标点）约 0.25 token/字（4 字符 ≈ 1 token）。
    旧实现 len//2 对中文低估约 2~3 倍，会导致 auto compact 触发过晚、撞上窗口上限。
    scale 为校准系数（估算值 × scale ≈ 实际 token 数），供非 OpenAI
    tokenizer 场景校准；默认 1.0。
    """
    if scale != 1.0:
        base = _estimate_raw(text)
        return max(1, round(base * scale))
    return _estimate_raw(text)


def _estimate_raw(text: str) -> int:
    try:
        import tiktoken

        return max(1, len(tiktoken.get_encoding("cl100k_base").encode(text)))
    except Exception:  # noqa: BLE001 —— 可选依赖缺失或编码表不可用时降级
        return max(1, _heuristic_tokens(text))


_CJK_RANGES = (
    (0x2E80, 0x9FFF),  # CJK 部首扩展 → 统一表意文字
    (0x3000, 0x303F),  # CJK 标点
    (0xF900, 0xFAFF),  # 兼容表意文字
    (0xFF00, 0xFFEF),  # 全角字符
    (0x20000, 0x2FA1F),  # 扩展 B~F
)


def _heuristic_tokens(text: str) -> int:
    cjk = sum(1 for ch in text if any(lo <= ord(ch) <= hi for lo, hi in _CJK_RANGES))
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def _message_tokens(message: BaseMessage, scale: float = 1.0) -> int:
    content = message.content if isinstance(message.content, str) else str(message.content)
    total = estimate_tokens(content, scale)
    for call in getattr(message, "tool_calls", None) or []:
        total += estimate_tokens(str(call.get("args", "")), scale)
    return total


def count_message_tokens(messages: list[BaseMessage], scale: float = 1.0) -> int:
    """整段消息列表的 token 估算（含 tool_calls 参数与分片缓冲）。"""
    return sum(_message_tokens(m, scale) for m in messages) + 64


def _message_dedup_key(message: BaseMessage) -> str:
    """计数器去重键：有 id 用 id；无 id 用稳定内容签名（类型+内容+tool_calls）。

    无 id 来源：旧格式还原的会话消息经 model_validate 后 id 保持 None
    （构造期自动生成 id 只发生在 fresh 构造），以及嵌入方手工构造的消息。
    此类消息在「每轮全量 add_messages」的调用形态下若无键可去重，会被
    逐轮反复累计——估算虚高、提前误触发压缩。
    """
    message_id = getattr(message, "id", None)
    if message_id is not None:
        return str(message_id)
    calls = getattr(message, "tool_calls", None) or []
    calls_repr = str([(c.get("name"), c.get("args")) for c in calls])
    return f"{type(message).__name__}:{message.content}:{calls_repr}"


class IncrementalTokenCounter:
    """增量 token 计数器：按消息 id 缓存单条估算，只对新消息计算。

    should_auto_compact 每轮 call_model 都对整段消息全量估算 O(n)——
    长上下文下每轮重复遍历全部消息的字符做 CJK 分类是纯浪费。langgraph
    的 add_messages 累积语义下，本轮消息列表是上轮的超集：缓存每条消息
    的估算值，新增消息只算一次。消息内容在缓存后不应再变化（工具结果
    一次性写入、人工消息不改写）；若发生改写在图外（如 /compact 的
    RemoveMessage + 摘要注入），计数器随状态重建自动作废。

    无 id 消息（旧格式还原的会话消息 model_validate 后 id 保持 None、
    嵌入方手工构造）按稳定内容签名（类型+内容+tool_calls）去重——
    每轮全量 add_messages（graph.py:113）下不再反复累计（估算逐轮虚高、
    提前误触发压缩）。图内 reducer 会为无 id 消息分配 id，此路径只影响
    直接使用计数器的场景；代价是字节级相同的重复无 id 消息只计一次
    （有 id 消息不受影响，各自独立计数）。
    """

    def __init__(self, scale: float = 1.0) -> None:
        self._scale = scale
        self._total = 0
        self._counted_ids: set[str] = set()

    def add_messages(self, messages: list[BaseMessage]) -> int:
        """纳入消息列表（幂等：有 id 按 id 去重、无 id 按内容签名去重），返回当前总量估算。"""
        for message in messages:
            key = _message_dedup_key(message)
            if key in self._counted_ids:
                continue
            self._counted_ids.add(key)
            self._total += _message_tokens(message, self._scale)
        return self._total + 64  # 与 count_message_tokens 同口径的分片缓冲

    def reset(self) -> None:
        """作废缓存（压缩改写了状态后调用）。"""
        self._total = 0
        self._counted_ids.clear()


def should_auto_compact(messages: list[BaseMessage], config: CompactionConfig, overhead_tokens: int = 0) -> bool:
    """上下文超出 (窗口 - 缓冲 - 输出预留 - 额外开销) 时触发压缩。

    overhead_tokens 计入系统提示词等不随消息持久化、但每次请求都会
    占用窗口的内容，避免预算虚高、压缩触发过晚。
    scale 校准系数（估算值 × scale ≈ 实际 token 数）来自 compaction.estimate_scale。
    """
    if not config.enabled:
        return False
    scale = config.estimate_scale
    budget = config.context_window_tokens - config.buffer_tokens - config.reserve_output_tokens - overhead_tokens
    return count_message_tokens(messages, scale) > budget


def _microcompact_placeholder(content: str) -> str:
    """被裁剪工具结果的占位文案（microcompact_view 与 adaptive_microcompact 共用）。"""
    return f"[工具结果已被压缩：原 {len(content)} 字符，摘要略。需要时重新调用工具]"


def _microcompact_trimmable(message: BaseMessage) -> bool:
    """microcompact 参与裁剪判定：旧段中的超长字符串型工具结果。"""
    return (
        isinstance(message, ToolMessage)
        and isinstance(message.content, str)
        and len(message.content) > MICROCOMPACT_MIN_CHARS
    )


def microcompact_view(messages: list[BaseMessage], keep_recent: int) -> list[BaseMessage]:
    """视图级 microcompact：把最近 keep_recent 条之外的长大工具结果替换为占位说明。

    不修改原消息对象（浅拷贝替换），只影响本次发给模型的内容；状态保持完整。
    """
    if len(messages) <= keep_recent:
        return messages
    cut = len(messages) - keep_recent
    trimmed: list[BaseMessage] = []
    for message in messages[:cut]:
        if _microcompact_trimmable(message):
            placeholder = _microcompact_placeholder(message.content)
            message = message.model_copy(update={"content": placeholder})
        trimmed.append(message)
    return trimmed + messages[cut:]


def split_for_compaction(messages: list[BaseMessage], keep_recent: int) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """按轮边界切分：保留最近 keep_recent 条完整消息，其余进入摘要。

    工具消息链不拆散：切割点向前回退，保证 ToolMessage 不与其 AIMessage 分离。
    """
    if len(messages) <= keep_recent:
        return [], list(messages)
    cut = len(messages) - keep_recent
    # 回退：若切点处是 ToolMessage，继续前移直到落到 AIMessage/HumanMessage 边界
    while cut > 0 and isinstance(messages[cut], ToolMessage):
        cut -= 1
    if cut <= 0:
        return [], list(messages)
    return list(messages[:cut]), list(messages[cut:])


async def summarize_messages(model: BaseChatModel, old_messages: list[BaseMessage]) -> HumanMessage:
    """让模型生成旧段的结构化摘要（旧段过大时分块摘要后合并，见 summarize_messages_chunked）。

    摘要以 HumanMessage 注入：GLM 等端点要求请求至少包含一条 user 消息；
    若摘要为 assistant 且 recent 窗口恰为纯工具循环（无 user），压缩后的
    请求不含任何 user 消息，会被以 1214 "messages 参数非法" 拒绝。
    """
    transcript = []
    for message in old_messages:
        role = type(message).__name__.replace("Message", "").lower()
        content = message.content if isinstance(message.content, str) else str(message.content)
        calls = getattr(message, "tool_calls", None)
        if calls:
            content += " " + str([(c.get("name"), c.get("args")) for c in calls])
        transcript.append(f"[{role}] {content}")
    response = await model.ainvoke([{"role": "user", "content": SUMMARY_PROMPT + "\n\n" + "\n".join(transcript)}])
    text = response.content if isinstance(response.content, str) else str(response.content)
    return HumanMessage(content=f"[上下文摘要，此前 {len(old_messages)} 条消息已压缩]\n{text}")


def _split_into_chunks(messages: list[BaseMessage], budget_tokens: int, scale: float = 1.0) -> list[list[BaseMessage]]:
    """按 token 预算贪心切块（单条超预算的消息单独成块，避免单次摘要请求超窗）。"""
    chunks: list[list[BaseMessage]] = []
    current: list[BaseMessage] = []
    tokens = 0
    for message in messages:
        size = _message_tokens(message, scale)
        if current and tokens + size > budget_tokens:
            chunks.append(current)
            current, tokens = [], 0
        current.append(message)
        tokens += size
    if current:
        chunks.append(current)
    return chunks or [list(messages)]


async def summarize_messages_chunked(
    model: BaseChatModel,
    old_messages: list[BaseMessage],
    chunk_budget_tokens: int = 24_000,
    scale: float = 1.0,
) -> HumanMessage:
    """分块摘要 + 合并：旧段超过单次预算时逐块摘要，再让模型把块摘要合成一份。

    单次请求始终携带不超过 chunk_budget_tokens（已按 scale 校准）的转写文本，
    避免"为减压而发的摘要请求自己超窗"；小块直接单次摘要，不发无谓的合并调用。
    """
    if count_message_tokens(old_messages, scale) <= chunk_budget_tokens:
        return await summarize_messages(model, old_messages)
    chunks = _split_into_chunks(old_messages, chunk_budget_tokens, scale)
    if len(chunks) == 1:
        return await summarize_messages(model, old_messages)
    partials: list[AIMessage] = []
    for chunk in chunks:
        partials.append(await summarize_messages(model, chunk))
    sections = "\n\n".join(f"### 第 {idx} 块摘要（共 {len(chunks)} 块）\n{m.content}" for idx, m in enumerate(partials, start=1))
    merge_prompt = (
        "你是上下文压缩器。以下是同一份对话历史按块生成的多份摘要，请合并为一份连贯的结构化摘要，"
        "保留全部要点（目标/操作/文件/决策/未完成事项），不要新增信息：\n\n" + sections
    )
    response = await model.ainvoke([{"role": "user", "content": merge_prompt}])
    text = response.content if isinstance(response.content, str) else str(response.content)
    return HumanMessage(content=f"[上下文摘要，此前 {len(old_messages)} 条消息已分块压缩]\n{text}")


def chunk_budget_tokens(config: CompactionConfig) -> int:
    """摘要请求的单块预算：按主模型窗口 1/4 推导，下限 8000（既有口径）。

    配置了小窗口的独立摘要模型时（compaction.model_window_tokens），
    预算以摘要模型窗口为上限——主窗口 1M 时按 1/4 推导出 250K 的块
    预算会让分块摘要请求自身撑爆摘要模型的窗口（README 示例 glm-4.7-air）。
    """
    window = config.context_window_tokens
    if config.model_window_tokens is not None:
        window = min(window, config.model_window_tokens)
    return max(window // 4, 8_000)


async def apply_auto_compact(
    model: BaseChatModel,
    messages: list[BaseMessage],
    config: CompactionConfig,
    overhead_tokens: int = 0,
) -> dict | None:
    """执行 auto compact，返回要合并进状态的消息增量（RemoveMessage + 摘要）。

    overhead_tokens：系统提示词等固定窗口开销，计入触发判断。
    返回 None 表示无需压缩或无旧段可压缩。
    """
    if not should_auto_compact(messages, config, overhead_tokens):
        return None
    old, recent = split_for_compaction(messages, config.keep_recent_messages)
    if not old:
        return None
    # 摘要请求按窗口比例分预算，防止压缩请求自身撑爆上下文
    chunk_budget = chunk_budget_tokens(config)
    summary = await summarize_messages_chunked(
        model, old, chunk_budget_tokens=chunk_budget, scale=config.estimate_scale
    )
    return {"messages": [*[RemoveMessage(id=m.id) for m in old if m.id], summary]}


def compacted_view(messages: list[BaseMessage], config: CompactionConfig) -> list[BaseMessage]:
    """本轮发给模型的视图：microcompact 裁剪旧工具结果。"""
    return microcompact_view(messages, keep_recent=config.keep_recent_messages)


def adaptive_microcompact(
    messages: list[BaseMessage],
    config: CompactionConfig,
    overhead_tokens: int = 0,
) -> list[BaseMessage]:
    """microcompact 后仍超预算时逐步收缩保留窗口。

    keep_recent_messages 是静态值：最近 6 条本身很大（如一条 64K 字符的
    bash 输出）时，压缩后视图仍超窗口，上游以 1214/超限拒绝请求。现在
    按预算逐步收缩 keep（每次 -1，下限 1）：被移出视图的旧消息已在
    auto compact 的摘要覆盖内（auto compact 开启时），纯 microcompact
    场景下它们只在本视图裁剪、不改持久状态。即使收缩到 1 仍超预算，
    也比让请求被上游拒绝好——返回当前最小视图 由上游报错兜底。

    预算判定增量进行：单次全量预计算每条消息的 token 估算，之后每收缩
    一档只更新进入裁剪区的那一条消息（长大工具结果按占位文案计）——
    与旧实现「每档收缩重跑 microcompact_view + 全量 token 扫描」相比，
    最坏 keep_recent 次 × O(n) 次估算收敛为一次 O(n)，与
    IncrementalTokenCounter 的增量计数动机一致。终止条件与收缩序列
    与旧实现逐档等价，最终视图仍由 microcompact_view 统一构造。
    """
    budget = config.context_window_tokens - config.buffer_tokens - config.reserve_output_tokens - overhead_tokens
    scale = config.estimate_scale
    keep = config.keep_recent_messages
    n = len(messages)
    # 单次全量预计算：消息 token 与对应占位文案 token
    sizes = [_message_tokens(m, scale) for m in messages]
    placeholder_sizes = [
        estimate_tokens(_microcompact_placeholder(m.content), scale) if _microcompact_trimmable(m) else None
        for m in messages
    ]
    # 增量起点：keep >= n 时视图恒等原列表（cut=0）
    cut = max(0, n - keep)
    total = 64  # 与 count_message_tokens 同口径的分片缓冲
    for i in range(n):
        total += placeholder_sizes[i] if (i < cut and placeholder_sizes[i] is not None) else sizes[i]
    while total > budget and keep > 1:
        # keep 减一 → 裁剪区扩一：messages[cut] 进入裁剪区（长大工具结果
        # 计入占位文案，其余 token 不变）
        if cut < n and placeholder_sizes[cut] is not None:
            total += placeholder_sizes[cut] - sizes[cut]
        keep -= 1
        cut += 1
    return microcompact_view(messages, keep_recent=keep)
