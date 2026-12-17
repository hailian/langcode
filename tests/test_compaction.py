"""上下文压缩测试：token 估算、microcompact、auto compact、/compact 命令。"""

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage

from langcode.agent.compaction import (
    apply_auto_compact,
    count_message_tokens,
    estimate_tokens,
    microcompact_view,
    should_auto_compact,
    split_for_compaction,
    summarize_messages,
)
from langcode.agent.runner import AgentRunner
from langcode.config.models import CompactionConfig
from langcode.llm.mock import MockModel


def test_estimate_tokens_fallback():
    tokens = estimate_tokens("hello world, this is a test")
    assert tokens > 0
    assert estimate_tokens("") >= 1


def test_estimate_tokens_heuristic_cjk_aware():
    """无 tiktoken 时的启发式：CJK 约 1 token/字，拉丁约 0.25 token/字。"""
    from langcode.agent.compaction import _heuristic_tokens

    assert _heuristic_tokens("你好世界") == 4  # 旧实现 len//2 会低估成 2
    assert _heuristic_tokens("abcdefgh") == 2  # 8 拉丁字符 ≈ 2 token
    # 混合文本：CJK 计字数，其余向上取整除 4（"world" 5 字符 → 2）
    assert _heuristic_tokens("你好world你好") == 4 + 2
    # 中文长文本不再被系统性低估（对比旧 len//2）
    text = "这是一段中文内容" * 100
    assert _heuristic_tokens(text) >= len(text) * 0.9


def test_should_auto_compact_counts_overhead():
    """系统提示词等固定开销计入预算：小消息 + 大开销也要触发压缩。"""
    config = CompactionConfig(context_window_tokens=1000, buffer_tokens=100, reserve_output_tokens=100)
    small = [HumanMessage(content="hi")]
    assert not should_auto_compact(small, config)
    assert should_auto_compact(small, config, overhead_tokens=1500)


def test_count_message_tokens():
    messages = [HumanMessage(content="a" * 200), AIMessage(content="b" * 100)]
    total = count_message_tokens(messages)
    assert total > sum(estimate_tokens(m.content) for m in messages if isinstance(m.content, str))


PAD_TEXT = "这是一段较长的中文工具输出内容，用来撑爆上下文窗口进行压缩测试。"  # ~30 字 ≈ 30 token


def _long_tool_msgs(n: int, size: int = 2000) -> list:
    msgs = []
    for i in range(n):
        msgs.append(AIMessage(content="", tool_calls=[{"name": "bash", "args": {"command": f"cmd{i}"}, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content=PAD_TEXT * 80, tool_call_id=f"c{i}", name="bash"))
    return msgs


def test_should_auto_compact_threshold():
    config = CompactionConfig(context_window_tokens=1000, buffer_tokens=100, reserve_output_tokens=100)
    small = [HumanMessage(content="hi")]
    assert not should_auto_compact(small, config)
    big = _long_tool_msgs(20)
    assert should_auto_compact(big, config)
    config.enabled = False
    assert not should_auto_compact(big, config)


def test_microcompact_view_trims_old_keeps_recent():
    messages = [HumanMessage(content="任务"), *_long_tool_msgs(4)]
    view = microcompact_view(messages, keep_recent=2)
    # 最近 2 条保留原文
    assert PAD_TEXT in str(view[-1].content)
    # 旧的工具结果被压缩占位
    assert "已被压缩" in str(view[2].content)
    # 原状态不变
    assert PAD_TEXT * 80 == messages[2].content


def test_adaptive_microcompact_shrinks_keep_until_within_budget():
    """keep_recent 内仍有超大工具结果（64K bash 输出）时逐步收缩窗口，
    保证视图不超预算——静态 keep_recent 会带着巨消息直撞窗口上限。"""
    from langcode.agent.compaction import adaptive_microcompact

    config = CompactionConfig(context_window_tokens=5000, buffer_tokens=0, reserve_output_tokens=0)
    # 8 对（调用+结果）大工具消息，每条结果 ~2400 token；
    # keep_recent=6 时最近 3 对仍全量进视图 ≈ 7200 token > 5000 预算
    messages = [HumanMessage(content="任务"), *_long_tool_msgs(8)]
    static_view = microcompact_view(messages, keep_recent=config.keep_recent_messages)
    assert count_message_tokens(static_view, config.estimate_scale) > config.context_window_tokens

    view = adaptive_microcompact(messages, config)
    assert count_message_tokens(view, config.estimate_scale) <= config.context_window_tokens
    # 第一条 user 消息保留（请求含 user 的不变量仍成立）
    assert isinstance(view[0], HumanMessage)


def test_incremental_token_counter_matches_full_count():
    """增量计数与全量估算同口径：消息累积时只算新增，reset 后重建。"""
    from langcode.agent.compaction import IncrementalTokenCounter

    counter = IncrementalTokenCounter(scale=1.0)
    first = [HumanMessage(content="任务"), *_long_tool_msgs(2)]
    assert counter.add_messages(first) == count_message_tokens(first, 1.0)

    # 追加新消息：总量 = 全量估算（只算新增的两条）
    second = [*first, *_long_tool_msgs(1)]
    assert counter.add_messages(second) == count_message_tokens(second, 1.0)

    # 幂等：同一列表重复纳入不重复计数
    assert counter.add_messages(second) == count_message_tokens(second, 1.0)

    # reset 后从空重建（压缩改写状态场景）
    counter.reset()
    assert counter.add_messages(second) == count_message_tokens(second, 1.0)


def test_split_for_compaction_keeps_tool_chain():
    messages = [HumanMessage(content="任务"), *_long_tool_msgs(3), AIMessage(content="总结")]
    old, recent = split_for_compaction(messages, keep_recent=2)
    # recent 不应以 ToolMessage 开头（工具链不拆散）
    assert not isinstance(recent[0], ToolMessage)
    assert old and recent
    assert recent[-1].content == "总结"


async def test_summarize_messages_uses_model():
    model = MockModel.reply("用户要求做 X；已执行 Y。")
    summary = await summarize_messages(model, [HumanMessage(content="做 X"), AIMessage(content="完成 Y")])
    assert "上下文摘要" in summary.content
    assert "用户要求做 X" in summary.content


async def test_apply_auto_compact_removes_old_messages():
    config = CompactionConfig(
        context_window_tokens=4000, buffer_tokens=100, reserve_output_tokens=100, keep_recent_messages=2
    )
    messages = [HumanMessage(content="任务"), *_long_tool_msgs(5)]
    model = MockModel.reply("摘要内容")
    delta = await apply_auto_compact(model, messages, config)
    assert delta is not None
    removals = [m for m in delta["messages"] if isinstance(m, RemoveMessage)]
    summary = next(m for m in delta["messages"] if isinstance(m, HumanMessage))
    assert removals and summary
    # 全部旧消息 id 都有对应 RemoveMessage
    old, _ = split_for_compaction(messages, config.keep_recent_messages)
    assert {r.id for r in removals} == {m.id for m in old if m.id}


async def test_apply_auto_compact_below_threshold_returns_none():
    config = CompactionConfig(context_window_tokens=10**9)
    delta = await apply_auto_compact(MockModel.reply("s"), [HumanMessage(content="hi")], config)
    assert delta is None


async def test_compacted_request_view_contains_user_message():
    """回归（GLM 1214 "messages 参数非法" 防线）：recent 窗口为纯工具循环时，
    压缩后的请求视图仍必须含 user 消息——摘要须为 HumanMessage。

    GLM coding 端点要求 messages 至少含一条 user 消息；摘要若为 assistant
    且 recent 全是 AI(tool_calls)/tool 对，发出的请求没有任何 user，被端点
    以 code 1214 拒绝（实测复现）。
    """
    config = CompactionConfig(
        context_window_tokens=4000, buffer_tokens=100, reserve_output_tokens=100, keep_recent_messages=2
    )
    # 开头的 Human 在很早以前，recent 窗口全部落在工具循环里
    messages = [HumanMessage(content="最初任务"), *_long_tool_msgs(5)]
    model = MockModel.reply("摘要内容")
    delta = await apply_auto_compact(model, messages, config)
    assert delta is not None
    summary = next(m for m in delta["messages"] if isinstance(m, HumanMessage))
    assert "上下文摘要" in summary.content
    # 复现 call_model 的发送视图：[system, summary, *recent] → 必须含 user
    _, recent = split_for_compaction(messages, config.keep_recent_messages)
    view = [summary, *recent]
    assert any(isinstance(m, HumanMessage) for m in view), "压缩后请求缺少 user 消息（GLM 1214）"


async def test_split_into_chunks_respects_budget():
    """按 token 预算贪心切块：预算收紧则块数增加，单条超预算的消息独立成块。"""
    from langcode.agent.compaction import _message_tokens, _split_into_chunks

    messages = [HumanMessage(content="x" * 2000) for _ in range(4)]
    one = _message_tokens(messages[0])
    # 预算 = 两条的量 → 两条一块，共 2 块
    assert len(_split_into_chunks(messages, budget_tokens=one * 2)) == 2
    # 预算 < 一条 → 每条独立成块
    assert len(_split_into_chunks(messages, budget_tokens=one - 1)) == 4


async def test_summarize_messages_chunked_merges_multiple_chunks():
    """超预算的旧段走分块：两次块摘要 + 一次合并，模型被调用 3 次。"""
    from langcode.agent.compaction import count_message_tokens, summarize_messages_chunked

    model = MockModel.from_steps(
        [AIMessage(content="块1摘要"), AIMessage(content="块2摘要"), AIMessage(content="合并摘要")]
    )
    # 生成足够多消息，确保总量确实超过单块预算（BPE 对重复字符编码高效）
    messages = [HumanMessage(content=f"第 {i} 段历史记录 " + "x" * 3000) for i in range(80)]
    assert count_message_tokens(messages) > 24_000  # 确认确实超过单块预算
    summary = await summarize_messages_chunked(model, messages, chunk_budget_tokens=24_000)
    assert "分块压缩" in summary.content
    assert "合并摘要" in summary.content
    assert model._cursor >= 3  # 多块摘要 + 一次合并


async def test_summarize_messages_chunked_single_chunk_short_circuits():
    """小块直接单次摘要，不发无谓的合并调用。"""
    from langcode.agent.compaction import summarize_messages_chunked

    model = MockModel.reply("简短摘要")
    messages = [HumanMessage(content="小段历史")]
    summary = await summarize_messages_chunked(model, messages, chunk_budget_tokens=24_000)
    assert "上下文摘要" in summary.content and "分块压缩" not in summary.content


def test_chunk_budget_capped_by_summary_model_window():
    """块预算以摘要模型窗口为上限：主窗口 1M + 摘要模型窗口 100K → 25K（不是 250K）。"""
    from langcode.agent.compaction import chunk_budget_tokens

    config = CompactionConfig(context_window_tokens=1_000_000, model_window_tokens=100_000)
    assert chunk_budget_tokens(config) == 25_000
    # 未配置摘要模型窗口时维持既有口径：主窗口 1/4、下限 8000
    assert chunk_budget_tokens(CompactionConfig(context_window_tokens=1_000_000)) == 250_000
    assert chunk_budget_tokens(CompactionConfig(context_window_tokens=4000)) == 8_000
    # 摘要模型窗口反而更大时取小者（仍按主窗口）
    assert chunk_budget_tokens(CompactionConfig(context_window_tokens=40_000, model_window_tokens=10_000_000)) == 10_000


async def test_apply_auto_compact_budget_uses_summary_model_window(monkeypatch):
    """auto compact 的分块预算考虑摘要模型窗口：小窗口摘要模型不再收到超窗请求。"""
    from langcode.agent import compaction as compaction_mod

    captured = {}

    async def fake_chunked(model, old_messages, chunk_budget_tokens, scale):
        captured["budget"] = chunk_budget_tokens
        return HumanMessage(content="摘要")

    monkeypatch.setattr(compaction_mod, "summarize_messages_chunked", fake_chunked)
    config = CompactionConfig(
        context_window_tokens=200_000,
        buffer_tokens=100,
        reserve_output_tokens=100,
        keep_recent_messages=2,
        model_window_tokens=40_000,
    )
    messages = [HumanMessage(content="任务"), *_long_tool_msgs(5)]
    # overhead 计入触发判断：确保压缩确实触发（触发后预算才传给分块摘要）
    delta = await apply_auto_compact(MockModel.reply("s"), messages, config, overhead_tokens=190_000)
    assert delta is not None
    assert captured["budget"] == 10_000  # min(200K, 40K)//4；旧代码为 max(200K//4, 8K)=50_000


async def test_should_auto_compact_respects_estimate_scale():
    """estimate_scale 校准：scale 影响触发阈值（高 scale 提前压缩）。"""
    from langcode.agent.compaction import count_message_tokens

    # 用与真实分词差异明显的混合文本：400 条 BPE 编码效率高，堆量到数千 token
    text = " ".join(f"line {i} of the transcript " for i in range(400))
    messages = [HumanMessage(content=text)]
    base = count_message_tokens(messages)
    assert base > 1000, "测试样本需足够长，验证 scale 生效"  # 确保估算基数足够大
    tight = CompactionConfig(
        context_window_tokens=base * 2, buffer_tokens=10, reserve_output_tokens=5
    )
    # scale 1.0：估算 ≈ base < base*2-15 预算 → 不压缩
    assert not should_auto_compact(messages, tight, overhead_tokens=0)
    # scale 3.0：估算 × 3 > 预算 → 压缩
    assert should_auto_compact(
        messages, tight.model_copy(update={"estimate_scale": 3.0}), overhead_tokens=0
    )
    # scale 0.5：估算减半，更不可能触发
    assert not should_auto_compact(
        messages, tight.model_copy(update={"estimate_scale": 0.5}), overhead_tokens=0
    )


async def test_graph_auto_compact_integration():
    """工具结果撑爆小窗口时，第二次 call_model 收到摘要视图。"""
    from pathlib import Path

    from langcode.agent.runner import AgentRunner
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    seen = []

    class Inspect(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    config = CompactionConfig(
        context_window_tokens=1500, buffer_tokens=50, reserve_output_tokens=50, keep_recent_messages=2
    )
    import tempfile

    tmp = tempfile.mkdtemp()
    big_file = Path(tmp) / "big.txt"
    big_file.write_text(PAD_TEXT * 200, encoding="utf-8")
    # read_file 大输出（约 200 段中文 ≈ 6000 token）超过 1400 token 预算
    model2 = Inspect.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": str(big_file)}, "id": "c1"}]),
            AIMessage(content="读完了"),
        ]
    )
    ctx2 = ToolContext(working_dir=Path(tmp), session_id="t2", extra={"todo_store": []})
    runner2 = AgentRunner(
        model2,
        create_default_registry(),
        ctx2,
        thread_id="comp2",
        compaction_config=config,
        compaction_model=MockModel.reply("已读取大文件的全部内容。"),
    )
    final = await runner2.run("读大文件")
    assert final.content == "读完了"
    # 第二次 call_model 的输入里应包含摘要消息
    second = seen[1]
    assert any(isinstance(m, HumanMessage) and "上下文摘要" in str(m.content) for m in second)


async def test_graph_compaction_notifies_before_summarizing():
    """auto compact 摘要生成前经 on_compaction 回调告知 UI（此前静默阻塞）。"""
    from langcode.agent.runner import AgentRunner
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    notifications: list[str] = []
    seen = []

    class Inspect(MockModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(list(messages))
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    config = CompactionConfig(
        context_window_tokens=1500, buffer_tokens=50, reserve_output_tokens=50, keep_recent_messages=2
    )
    import tempfile

    tmp = tempfile.mkdtemp()
    from pathlib import Path

    big_file = Path(tmp) / "big.txt"
    big_file.write_text(PAD_TEXT * 200, encoding="utf-8")
    model2 = Inspect.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": str(big_file)}, "id": "c1"}]),
            AIMessage(content="读完了"),
        ]
    )
    ctx2 = ToolContext(working_dir=Path(tmp), session_id="t3", extra={"todo_store": []})
    runner2 = AgentRunner(
        model2,
        create_default_registry(),
        ctx2,
        thread_id="comp3",
        compaction_config=config,
        compaction_model=MockModel.reply("已读取大文件的全部内容。"),
        on_compaction=notifications.append,
    )
    final = await runner2.run("读大文件")
    assert final.content == "读完了"
    # 压缩触发时 UI 收到提示（而非静默等待摘要 LLM 请求）
    assert len(notifications) >= 1 and "压缩" in notifications[0]


def test_repl_wires_configured_compaction_model(tmp_path, monkeypatch):
    """配置 compaction.model 时，REPL 用独立模型做压缩摘要；未配置则随主模型。"""
    import langcode.repl.app as repl_app
    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    built = []

    def fake_build(config, cwd=None):
        built.append(config.provider.model)
        from langcode.llm.mock import MockModel

        return MockModel.reply("ok")

    monkeypatch.setattr(repl_app, "build_model", fake_build)

    config = langcodeConfig(
        provider={"mock": True},
        session={"store_path": str(tmp_path / "s1.sqlite3")},
        compaction={"model": "cheap-model"},
    )
    app = REPLApp(config, working_dir=tmp_path, headless=True)
    try:
        _ = app.runner
        assert built == ["glm-4.7", "cheap-model"]  # 主模型 + 压缩模型
    finally:
        app.store.close()

    built.clear()
    config_default = langcodeConfig(
        provider={"mock": True},
        session={"store_path": str(tmp_path / "s2.sqlite3")},
    )
    app2 = REPLApp(config_default, working_dir=tmp_path, headless=True)
    try:
        _ = app2.runner
        assert built == ["glm-4.7"]  # 未配置时只构建主模型
    finally:
        app2.store.close()


async def test_repl_compact_command(tmp_path):
    from rich.console import Console

    from langcode.agent.runner import AgentRunner
    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    config = langcodeConfig(provider={"mock": True}, compaction={"keep_recent_messages": 1})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        from langcode.agent.runner import AgentRunner
        from langcode.llm.mock import MockModel
        from langcode.tools.base import ToolContext
        from langcode.tools.registry import create_default_registry

        model = MockModel.from_steps(
            [
                AIMessage(content="第一轮回答"),
                AIMessage(content="第二轮回答"),
                AIMessage(content="摘要完成"),
            ]
        )
        ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
        app._runner = AgentRunner(model, create_default_registry(), ctx)
        await app.process_input("一")
        await app.process_input("二")
        assert len(app.history) >= 4  # 两轮 H/A
        await app.process_input("/compact")
        assert app.history and "上下文摘要" in str(app.history[0].content)
    finally:
        await app.aclose()


async def test_counter_not_inflated_after_auto_compact(tmp_path):
    """auto compact 后计数器按压缩后的新状态重建：后续轮次不再误报「正在压缩」。

    旧实现 reset 后重新计入压缩前全量——RemoveMessage 从状态删掉的旧消息
    永久留在计数里，触发条件每轮恒真：即使状态已远低于预算，on_compaction
    也每轮误触发、白跑一次全量重算（apply_auto_compact 返回 None）。
    回归锁定不变量：第一轮真实压缩后（大工具结果已被摘要移出状态），
    第二轮不新增任何压缩提示。
    """
    from langcode.agent.runner import AgentRunner
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    notifications: list[str] = []
    config = CompactionConfig(
        context_window_tokens=3000, buffer_tokens=100, reserve_output_tokens=50, keep_recent_messages=2
    )
    tmp = tmp_path / "counter"
    tmp.mkdir()
    big_file = tmp / "big.txt"
    big_file.write_text(PAD_TEXT * 300, encoding="utf-8")  # ~10k token，读入必触发压缩
    small_file = tmp / "small.txt"
    small_file.write_text("ok", encoding="utf-8")
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": str(big_file)}, "id": "c1"}]),
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": str(small_file)}, "id": "c2"}]),
            AIMessage(content="第一轮完成"),
            AIMessage(content="第二轮完成"),
        ]
    )
    ctx = ToolContext(working_dir=tmp, session_id="t4", extra={"todo_store": []})
    runner = AgentRunner(
        model,
        create_default_registry(),
        ctx,
        thread_id="comp4",
        compaction_config=config,
        compaction_model=MockModel.reply("已读取大文件的全部内容。"),
        on_compaction=notifications.append,
    )
    await runner.run("读两个文件")
    # 第一轮可能经历多次真实压缩（大结果被逐轮挤出 keep 窗口），均为合法触发
    first_turn_notifications = len(notifications)
    assert first_turn_notifications >= 1
    assert runner.last_values.get("messages"), "第一轮应产出状态"
    # 第二轮：状态已不含大工具结果（被摘要移出），远低于预算——不应新增提示
    await runner.run("继续")
    assert len(notifications) == first_turn_notifications, f"第二轮误报正在压缩: {notifications}"


async def test_repl_compact_uses_configured_compaction_model(tmp_path, monkeypatch):
    """/compact 手动压缩与 auto compact 同口径：优先用配置的独立摘要模型。

    旧实现手动压缩直接用主模型——配置了 compaction.model 的用户手动压缩
    照样烧主模型，两种压缩两套口径。
    """
    from rich.console import Console

    from langcode.agent.runner import AgentRunner
    from langcode.config.models import langcodeConfig
    from langcode.llm.mock import MockModel
    from langcode.repl.app import REPLApp
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    config = langcodeConfig(provider={"mock": True}, compaction={"keep_recent_messages": 1})
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        app._runner = AgentRunner(MockModel.reply("x"), create_default_registry(), ToolContext(working_dir=tmp_path))
        sentinel_model = MockModel.reply("[独立摘要模型生成的摘要]")
        calls = []
        monkeypatch.setattr(app, "_build_compaction_model", lambda: calls.append(1) or sentinel_model)
        await app.process_input("第一轮")
        await app.process_input("第二轮")
        await app.process_input("/compact")
        assert calls, "compact_now 未调用 _build_compaction_model"
        assert app.history and "[独立摘要模型生成的摘要]" in str(app.history[0].content)
    finally:
        await app.aclose()


# ---- 手动 /compact 与 auto 同口径（#3/#4 回归） ----


async def test_counter_rebuilt_after_manual_compact(tmp_path):
    """/compact 后计数器必须重建：否则缓存的旧消息估算虚高，之后每轮误触发压缩。

    旧实现 compact_now 绕过图内 auto 路径的计数器重建（那只覆盖自动压缩），
    手动压缩后短对话也会一直触发 on_compaction。
    """
    from rich.console import Console

    from langcode.agent.runner import AgentRunner
    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    notifications: list[str] = []
    # 小窗口：手动压缩后接近预算，但压缩后的状态本身远低于预算——
    # 若计数器没重建（残留被删消息的估算），第二轮会误触发压缩
    config = langcodeConfig(
        provider={"mock": True},
        compaction={
            "keep_recent_messages": 1,
            "context_window_tokens": 900,
            "buffer_tokens": 50,
            "reserve_output_tokens": 50,
        },
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        app._runner = AgentRunner(
            MockModel.from_steps(
                [
                    AIMessage(content="一"),
                    AIMessage(content="二"),
                    AIMessage(content="三"),
                ]
            ),
            create_default_registry(),
            ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []}),
            on_compaction=notifications.append,
        )
        await app.process_input("第一轮")
        await app.process_input("第二轮")
        await app.process_input("/compact")
        assert app.history and "上下文摘要" in str(app.history[0].content)
        notifications.clear()
        # 压缩后只剩摘要 + 1 条 keep，远低于预算；计数器已重建的话不再触发
        await app.process_input("第三轮")
        assert not notifications, f"手动压缩后误报正在压缩: {notifications}"
    finally:
        await app.aclose()


async def test_manual_compact_uses_estimate_scale(tmp_path, monkeypatch):
    """/compact 的摘要分块预算须按 estimate_scale 校准（与 auto 同口径）。

    旧实现不透传 scale（默认 1.0）：estimate_scale>1（非 OpenAI tokenizer
    校准）时手动压缩每块转写预算虚高，真实请求容易超窗。
    """
    from rich.console import Console

    import langcode.agent.compaction as comp_mod
    from langcode.agent.runner import AgentRunner
    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    captured: list[float] = []
    real = comp_mod.summarize_messages_chunked

    async def spy(model, messages, **kwargs):
        captured.append(float(kwargs.get("scale", 1.0)))
        return await real(model, messages, **kwargs)

    monkeypatch.setattr(comp_mod, "summarize_messages_chunked", spy)
    config = langcodeConfig(
        provider={"mock": True},
        compaction={"keep_recent_messages": 1, "estimate_scale": 2.5},
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        app._runner = AgentRunner(
            MockModel.from_steps([AIMessage(content="一"), AIMessage(content="二")]),
            create_default_registry(),
            ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []}),
        )
        await app.process_input("第一轮")
        await app.process_input("第二轮")
        await app.process_input("/compact")
        assert captured, "compact_now 未调用 summarize_messages_chunked"
        assert captured[-1] == 2.5, f"手动压缩 scale={captured[-1]}，未透传 estimate_scale"
    finally:
        await app.aclose()


async def test_switch_thread_rebuilds_counter(tmp_path):
    """切换会话线程后计数器必须重建：旧线程缓存与新线程消息无关。

    旧实现 switch_thread 只换 thread_id/config，token 估算跨会话残留累加。
    """
    from langcode.tools.base import ToolContext
    from langcode.tools.registry import create_default_registry

    (tmp_path / "a.txt").write_text(PAD_TEXT * 40, encoding="utf-8")  # ~1.4k token
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": str(tmp_path / "a.txt")}, "id": "c1"}]),
            AIMessage(content="读完"),
            AIMessage(content="新会话第一条回答"),
            AIMessage(content="新会话第二条回答"),
        ]
    )
    config = CompactionConfig(
        context_window_tokens=2000, buffer_tokens=100, reserve_output_tokens=50, keep_recent_messages=2
    )
    runner = AgentRunner(
        model,
        create_default_registry(),
        ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []}),
        thread_id="th-a",
        compaction_config=config,
        compaction_model=MockModel.reply("摘要"),
    )
    await runner.run("读文件")  # 线程 A 累计约 1.4k+ token
    holder = runner.graph.token_counter
    before_a = holder["current"]._total
    assert before_a > 500
    runner.switch_thread("th-b")  # 新线程：估算必须从零开始
    after_switch = holder["current"]._total
    assert after_switch < 100, f"切换线程后计数残留 {after_switch}（旧实现跨会话累加）"
    await runner.run("继续")  # 新线程小对话不应因残留估算触发压缩


# ---- 缺点 26：adaptive_microcompact 增量收缩（不再每档全量重算）----

def test_adaptive_microcompact_matches_reference_loop():
    """增量收缩与旧「每档重扫」参考实现逐档等价：同一消息集与配置下，
    收缩序列与最终视图一致（含收缩到下限 1 仍超预算的兜底形态）。"""
    from langcode.agent.compaction import adaptive_microcompact

    def reference(messages, config, overhead_tokens=0):
        budget = (
            config.context_window_tokens - config.buffer_tokens
            - config.reserve_output_tokens - overhead_tokens
        )
        keep = config.keep_recent_messages
        while True:
            view = microcompact_view(messages, keep_recent=keep)
            if count_message_tokens(view, config.estimate_scale) <= budget or keep <= 1:
                return view
            keep -= 1

    # 场景一：多档收缩后落回预算内
    config = CompactionConfig(context_window_tokens=5000, buffer_tokens=0, reserve_output_tokens=0)
    messages = [HumanMessage(content="任务"), *_long_tool_msgs(8)]
    assert adaptive_microcompact(messages, config) == reference(messages, config)

    # 场景二：预算极小，收缩到下限 1 仍超预算（兜底返回最小视图）
    tiny = CompactionConfig(context_window_tokens=100, buffer_tokens=0, reserve_output_tokens=0)
    assert adaptive_microcompact(messages, tiny) == reference(messages, tiny)
    assert len(adaptive_microcompact(messages, tiny)) == len(reference(messages, tiny))

    # 场景三：keep_recent >= 消息数（视图恒等原列表，无裁剪区）
    small = [HumanMessage(content="hi"), AIMessage(content="ok")]
    cfg_small = CompactionConfig(
        context_window_tokens=100_000, buffer_tokens=0, reserve_output_tokens=0,
        keep_recent_messages=10,
    )
    assert adaptive_microcompact(small, cfg_small) == reference(small, cfg_small) == small


def test_adaptive_microcompact_single_pass_token_estimation(monkeypatch):
    """token 估算只做一次全量扫描：收缩 N 档不再 N × O(n) 重算。

    旧实现每档收缩重跑 microcompact_view + count_message_tokens——最坏
    keep_recent 次 × 全量 token 扫描，与同文件 IncrementalTokenCounter
    的增量计数动机矛盾。monkeypatch 计数 _message_tokens 调用次数，
    强制多档收缩后断言调用次数为 O(n)。
    """
    import langcode.agent.compaction as compaction_mod
    from langcode.agent.compaction import adaptive_microcompact

    calls = {"n": 0}
    real = compaction_mod._message_tokens

    def counting(message, scale=1.0):
        calls["n"] += 1
        return real(message, scale)

    monkeypatch.setattr(compaction_mod, "_message_tokens", counting)

    config = CompactionConfig(context_window_tokens=5000, buffer_tokens=0, reserve_output_tokens=0)
    messages = [HumanMessage(content="任务"), *_long_tool_msgs(12)]  # 25 条消息，需收缩多档
    view = adaptive_microcompact(messages, config)
    assert count_message_tokens(view, config.estimate_scale) <= config.context_window_tokens
    n = len(messages)
    # 旧实现此场景估算调用 ≈ n × 收缩档数（数十次 × 25 条，数百次）；
    # 增量实现恒为 n（25 次）。放宽一倍余量防未来实现微调误伤
    assert calls["n"] <= n * 2, f"token 估算调用 {calls['n']} 次（消息数 {n}）——疑似每档全量重算"


# ---- 缺点 28：无 id 消息不再随每轮全量 add_messages 反复累计 ----

def _idless_messages():
    """无 id 消息（生产输入：旧格式还原的会话消息经 model_validate 后
    id 保持 None——fresh 构造的自动 id 不覆盖 model_validate 显式 None）。"""
    return [
        HumanMessage.model_validate({"content": "任务", "id": None, "type": "human"}),
        ToolMessage.model_validate(
            {"content": PAD_TEXT * 80, "tool_call_id": "c1", "name": "bash", "id": None, "type": "tool"}
        ),
    ]


def test_incremental_counter_dedups_idless_messages():
    """缺点 28：无 id 消息每轮全量重入不重复累计（旧实现估算逐轮虚高）。

    graph.py:113 每轮 call_model 以全量列表调用 add_messages——旧实现对
    无 id 消息无条件计入总量，同一列表重入 N 轮就虚高 N 倍该消息的估算，
    提前误触发 auto compact。
    """
    from langcode.agent.compaction import IncrementalTokenCounter

    counter = IncrementalTokenCounter(scale=1.0)
    msgs = _idless_messages()
    first = counter.add_messages(msgs)
    assert first == count_message_tokens(msgs, 1.0)  # 首轮与全量同口径
    # 之后每轮全量重入：估算不变（旧代码实测逐轮 +该消息估算 → 虚高）
    assert counter.add_messages(msgs) == first
    assert counter.add_messages(msgs) == first
    # 新增无 id 消息仍正常累计
    grown = [*msgs, AIMessage.model_validate({"content": "补充说明", "id": None, "type": "ai"})]
    assert counter.add_messages(grown) == first + count_message_tokens([grown[-1]], 1.0) - 64


def test_incremental_counter_id_and_idless_keys_independent():
    """去重键互不串扰：同内容的有 id 消息与无 id 消息各自独立计数；
    不同内容的有 id 消息不误合。"""
    from langcode.agent.compaction import IncrementalTokenCounter

    counter = IncrementalTokenCounter(scale=1.0)
    with_id = HumanMessage(content="同内容", id="explicit-1")
    without_id = HumanMessage.model_validate({"content": "同内容", "id": None, "type": "human"})
    total = counter.add_messages([with_id, without_id])
    # 两条都计入（键不同）
    assert total == count_message_tokens([with_id, without_id], 1.0)
    # 字节级相同的无 id 消息只计一次（签名去重的既定代价，文档已声明）
    dup = HumanMessage.model_validate({"content": "同内容", "id": None, "type": "human"})
    assert counter.add_messages([with_id, without_id, dup]) == total
