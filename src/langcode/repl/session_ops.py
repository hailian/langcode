"""会话生命周期与配置重载：REPLApp 的会话职责。

从 repl/app.py 拆出的独立关注面（缺点 21 God class 拆分）：
- 会话就绪（checkpointer 打开、元数据登记、SessionStart hook、MCP 连接）
- 新开/恢复/删除会话、清空上下文
- /reload 配置热重载、手动 /compact
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langcode.session.store import default_store_path


class SessionOpsMixin:
    """会话生命周期操作（状态经 _init_session_ops 装配）。"""

    def _init_session_ops(self) -> None:
        # 会话持久化：元数据与检查点共用同一 SQLite 文件（config 或默认路径）
        from langcode.session.store import SessionStore

        meta_path = (
            Path(self.config.session.store_path)
            if self.config.session.store_path
            else default_store_path()
        )
        self.store = self._session_store_override or SessionStore(meta_path)
        self.checkpointer: Any | None = None
        self._db: Any = None  # aiosqlite 连接（_ensure_session 打开；先初始化防早抛错时 finally 访问 AttributeError）
        self._session_ready = False
        self._fresh_session = True
        self._pending_context: str | None = None  # SessionStart 附加上下文

    def _store_path(self) -> Path:
        """会话 SQLite 文件路径（config 指定或用户默认）。"""
        return (
            Path(self.config.session.store_path)
            if self.config.session.store_path
            else default_store_path()
        )

    async def _ensure_session(self) -> None:
        """打开 checkpointer 连接并登记会话元数据（幂等）。"""
        if self._session_ready:
            return
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        db_path = self._store_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(db_path)
        self.checkpointer = AsyncSqliteSaver(self._db)
        await self.checkpointer.setup()
        self._db = getattr(self.checkpointer, "conn", self._db)
        # 会话元数据统一走 SessionStore 异步门面（aget/acreate_session）：
        # 同步 sqlite 不直接出现在事件循环热路径
        exists = await self.store.aget(self.ctx.session_id)
        if exists is None:
            await self.store.acreate_session(
                self.ctx.session_id,
                "新会话",
                str(self.working_dir),
                self.config.provider.model,
            )
            self._fresh_session = True
        source = "resume" if not self._fresh_session else "startup"
        # agent / skill 目录发现时跳过的坏文件，会话就绪时给出可读提示（而非静默丢弃）
        for error in self._agent_discovery_errors:
            self.renderer.info(f"子代理定义被跳过: {error}")
        for error in self._skill_errors:
            self.renderer.info(f"技能定义被跳过: {error}")
        if self.hooks.is_enabled():
            outcome = await self.hooks.run_event(
                "SessionStart", {"source": source, "session_id": self.ctx.session_id}
            )
            self._log_hook_failures(outcome)
            if outcome.additional_context:
                self._pending_context = "\n\n".join(outcome.additional_context)
        # MCP 连接与工具注册（失败 server 降级为状态提示，不中断会话）
        if self.mcp.config.enabled and self.mcp.available():
            statuses = await self.mcp.connect()
            for status in statuses:
                if status.error and status.error != "已禁用":
                    self.renderer.info(f"MCP {status.name} 连接失败: {status.error}")
            self._register_mcp_tools()
        self._session_ready = True

    def _compose_session_title(self, prompt: str) -> str:
        """从首个 prompt 生成会话标题：跳过无意义短行、按词边界截断。

        此前固定取首行前 40 字——多行输入的礼貌性短应答（「好的」「继续」）
        会占掉标题，正文任务行丢失；英文长句在 40 字符处硬切断词。
        现在：首行过短（<8 字符）且后续有更长行时改用最长行；截断优先在
        空格/词边界断开（中文无空格则按字符截断）。
        """
        lines = [line.strip() for line in prompt.splitlines() if line.strip()]
        if not lines:
            return "新会话"
        first = lines[0]
        chosen = first
        if len(first) < 8:
            # 首行是短应答：找后续最实质的行（含长英文句或较长中文行）
            for line in lines[1:]:
                if len(line) > len(chosen):
                    chosen = line
        if len(chosen) <= 40:
            return chosen
        cut = chosen[:40]
        # 词边界截断：40 字符内最后一个空格处断开（中文无空格自然按字符）
        space = cut.rfind(" ")
        if space > 20:  # 前段太短（<20 字符）时不截断，宁可断词
            cut = cut[:space]
        return cut.rstrip() + "…"

    async def _maybe_title_session(self, prompt: str) -> None:
        """首个用户输入作为会话标题（截断 40 字符）。走异步门面。"""
        if (
            self._fresh_session
            and await self.store.aget(self.ctx.session_id) is not None
        ):
            title = self._compose_session_title(prompt)
            await self.store.atouch(self.ctx.session_id, title)
            self._fresh_session = False

    async def aclose(self) -> None:
        """释放 checkpointer 连接（aiosqlite 有后台线程，必须显式关闭）。"""
        if self.checkpointer is not None:
            db = getattr(self.checkpointer, "conn", None) or self._db
            try:
                if db is not None:
                    await db.close()
            except Exception:  # noqa: BLE001 —— 退出清理尽力而为
                pass
            self.checkpointer = None
            self._db = None
        await self.mcp.aclose()
        self.store.close()

    async def reload_config(self) -> bool:
        """/reload：重读配置文件并应用变化项（不动会话上下文与会话规则）。

        配置在启动时加载一次，运行中修改 config.json/.env 不生效。
        现在重读分层配置并对比应用：模型端点/权限模式/压缩阈值等运行时
        生效项即时刷新；会话内「总是允许」规则、todo 清单、会话消息均
        不受影响。应用失败（如 JSON 损坏）保持旧配置并提示。
        """
        from langcode.config.loader import load_config

        try:
            # 与启动加载同源：透传嵌入方覆盖的用户级配置路径与环境变量
            # （此前漏传——嵌入方自定义配置来源时 /reload 静默读全局）
            fresh = load_config(
                cwd=self.working_dir,
                home_config=self._config_home_path,
                env=self._config_env,
            )
        except ValueError as exc:
            self.renderer.error(f"配置重载失败，保持旧配置: {exc}")
            return False
        old = self.config
        # provider：模型端点/名称变化需重建模型
        provider_changed = (
            fresh.provider.model != old.provider.model
            or fresh.provider.base_url != old.provider.base_url
            or fresh.provider.mock != old.provider.mock
        )
        # 权限：模式/规则变化即时生效（会话规则不动）
        perm_changed = (
            fresh.permission.mode != old.permission.mode
            or fresh.permission.allow != old.permission.allow
            or fresh.permission.ask != old.permission.ask
            or fresh.permission.deny != old.permission.deny
            or fresh.permission.critical_bash_patterns != old.permission.critical_bash_patterns
        )
        compact_changed = fresh.compaction.model_dump() != old.compaction.model_dump()
        if not (provider_changed or perm_changed or compact_changed):
            self.renderer.info("配置无变化")
            return True
        self.config = fresh
        runner_was_built = self._runner is not None
        if perm_changed:
            old_mode = self.permission_service.mode
            from langcode.permission.service import PermissionService

            self.permission_service = PermissionService(
                config=fresh.permission, mode=fresh.permission.mode, session_rules=self.permission_service.session_rules,
                working_dir=self.working_dir,
            )
            # broker 随模式变化（yolo/headless 的 broker 选择）
            self.set_permission_mode(fresh.permission.mode)
            self.renderer.info(f"权限配置已重载（模式 {old_mode} → {fresh.permission.mode}，会话规则保留）")
        if compact_changed:
            self.renderer.info("压缩配置已重载（下轮 call_model 生效）")
        if provider_changed:
            self.renderer.info(f"模型配置已重载: {fresh.provider.model}（下轮对话生效）")
        if runner_was_built:
            # 任何生效项变化都作废已构建的 runner：旧 runner 在构建期捕获了
            # 模型、压缩配置与权限服务（PermissionGate 持服务对象引用），
            # 原地替换 self._model / self.permission_service 对旧 runner 无效——
            # 此前仅置 _model=None，已构建的 runner 继续用旧模型/旧服务判定，
            # 而 UI 提示「已生效」。置 None 让下一轮经 runner property 重建：
            # 新模型、新压缩配置、新权限服务（会话规则已随 session_rules 迁入新服务保留）
            self._runner = None
            self._model = None
        return True

    async def new_session(self) -> str:
        """开新会话：换 thread、清上下文、登记元数据（异步门面，不阻塞事件循环）。"""
        session_id = uuid.uuid4().hex
        self._thread_id = session_id
        self.ctx.session_id = session_id
        self.history = []
        self._fresh_session = True
        # 会话级状态随换会话作废：已读快照（编辑需重新 read_file）与
        # todo 清单（todo.py 声称「换会话即清空」，此前实际残留）
        self.ctx.extra.pop("read_state", None)
        self.ctx.extra["todo_store"] = []
        if self._runner is not None:
            self._runner.switch_thread(session_id)
            self._runner.last_values = {}
        await self.store.acreate_session(
            session_id, "新会话", str(self.working_dir), self.config.provider.model
        )
        return session_id

    async def resume_session(self, session_id: str) -> bool:
        """切换到既有会话（checkpointer 按 thread 恢复消息）。异步门面。"""
        record = await self.store.aget(session_id) or await self.store.afind(session_id)
        if record is None:
            return False
        self._thread_id = record.id
        self.ctx.session_id = record.id
        self.history = []  # 历史由 checkpointer 提供
        self._fresh_session = False
        self.ctx.extra.pop("read_state", None)  # 已读快照不跨会话残留
        self.ctx.extra["todo_store"] = []  # todo 清单同样不跨会话（与 todo.py 声明一致）
        if self._runner is not None:
            self._runner.switch_thread(record.id)
            self._runner.last_values = {}
        return True

    async def delete_session_async(self, id_prefix: str) -> bool:
        """删除会话：检查点数据与元数据一并清理，避免孤儿 thread。

        删除当前会话时自动开启新会话。
        """
        record = await self.store.aget(id_prefix) or await self.store.afind(id_prefix)
        if record is None:
            self.renderer.info(f"未找到会话（前缀不唯一或不存在）: {id_prefix}")
            return False
        # 优先复用已打开的 saver 连接（避免双连接 SQLite 锁）；REPL 未建库时走独立清理
        saver = self.checkpointer
        if saver is not None and hasattr(saver, "adelete_thread"):
            try:
                await saver.adelete_thread(record.id)
            except Exception as exc:  # noqa: BLE001 —— 检查点清理失败不阻断元数据删除
                self.renderer.info(f"检查点数据清理失败（元数据仍会删除）: {exc}")
        else:
            from langcode.session.store import delete_thread_data

            try:
                await delete_thread_data(self._store_path(), record.id)
            except Exception as exc:  # noqa: BLE001
                self.renderer.info(f"检查点数据清理失败（元数据仍会删除）: {exc}")
        await self.store.adelete(record.id)
        self.renderer.info(f"已删除会话 {record.id[:8]}: {record.title}")
        if record.id == self.ctx.session_id:
            await self.new_session()
            self.renderer.info("删除的是当前会话，已自动开启新会话")
        return True

    async def clear_history(self) -> None:
        """清空对话上下文（todo 清单保留）。

        checkpointer 存在时必须同步清掉持久化状态，否则下一轮消息仍会
        从检查点恢复，/clear 形同虚设（REPL 默认启用 checkpointer）。
        注意：不能用 aupdate_state+RemoveMessage 清成空列表——langgraph 会
        在空状态上重估条件边（should_continue 取 messages[-1] 越界）；
        直接删除整个 thread 的检查点数据，下一轮从全新状态开始。
        """
        self.history = []
        if self._runner is not None:
            self._runner.last_values = {}
        if self.checkpointer is not None:
            if hasattr(self.checkpointer, "adelete_thread"):
                await self.checkpointer.adelete_thread(self._thread_id)
            else:
                # 旧版 langgraph-checkpoint-sqlite 无 adelete_thread：按同一 db
                # 路径开独立连接删检查点数据，而非静默不清持久状态
                from langcode.session.store import delete_thread_data

                await delete_thread_data(self._store_path(), self._thread_id)

    def _build_model(self, config, cwd):
        """经 REPLApp 模块解析 build_model：与 runner property 同一符号
        （测试以 monkeypatch(langcode.repl.app, "build_model", …) 注入假模型）。"""
        from langcode.repl.app import build_model

        return build_model(config, cwd=cwd)

    def _build_compaction_model(self):
        """压缩摘要模型：配置了 compaction.model 时用独立（可更便宜的）模型，否则随主模型。"""
        model_name = self.config.compaction.model
        if not model_name:
            return None
        # 只浅拷贝变更的子模型（provider），不深拷贝整个 langcodeConfig：
        # build_model 只读 provider 字段，整树深拷贝是为改一个字段付全量开销
        sub_provider = self.config.provider.model_copy(update={"model": model_name})
        sub_config = self.config.model_copy(update={"provider": sub_provider})
        return self._build_model(sub_config, self.working_dir)

    async def compact_now(self) -> bool:
        """手动 /compact：摘要替换旧消息（checkpointer 时经 aupdate_state 持久化）。"""
        from langchain_core.messages import RemoveMessage

        from langcode.agent.compaction import (
            chunk_budget_tokens,
            split_for_compaction,
            summarize_messages_chunked,
        )

        config = self.config.compaction
        # 手动压缩不设阈值：直接对当前状态全量执行
        messages = list(self.runner.last_values.get("messages", self.history))
        if self.checkpointer is not None:
            snapshot = await self.runner.graph.aget_state(self.runner.config)
            messages = list(snapshot.values.get("messages", []))
        if len(messages) <= config.keep_recent_messages:
            self.renderer.info("上下文不足，无需压缩")
            return False
        # 与 auto compact 同口径：优先用配置的独立摘要模型（生产可配更便宜的
        # 模型），未配置时随主模型——旧实现手动压缩直接用主模型，配置了
        # compaction.model 的用户手动压缩照样烧主模型，两种压缩两套口径
        model = self._build_compaction_model()
        if model is None:
            model = self._model or self._build_model(self.config, self.working_dir)
        # 手动压缩跳过阈值判断：直接摘要替换（大上下文同样走分块摘要，防请求超窗）
        old, recent = split_for_compaction(messages, config.keep_recent_messages)
        if not old:
            self.renderer.info("上下文不足，无需压缩")
            return False
        self.renderer.info(f"压缩中：{len(old)} 条旧消息生成摘要…")
        summary = await summarize_messages_chunked(
            model,
            old,
            # 与 auto compact 同口径：块预算以摘要模型窗口为上限（主窗口 1M
            # 而摘要模型窗口小时，按主窗口推导会把摘要请求自身撑爆）
            chunk_budget_tokens=chunk_budget_tokens(config),
            # 与 auto compact 同口径：非 OpenAI tokenizer 的分块预算要按
            # estimate_scale 校准，否则手动压缩的每块转写比自动压缩的更
            # 容易撑爆真实窗口
            scale=config.estimate_scale,
        )

        delta_messages = [*[RemoveMessage(id=m.id) for m in old if m.id], summary]
        if self.checkpointer is not None:
            await self.runner.graph.aupdate_state(self.runner.config, {"messages": delta_messages})
            self.history = []
        else:
            self.history = [summary, *recent]
            self.runner.last_values = {"messages": self.history}
        # 旧消息已被真删，计数器里按消息 id 缓存的估算全部失效——不重建
        # 的话累计估算停在虚高处，之后每轮误触发 auto compact（与 auto
        # 路径压缩后的重建同口径）
        self.runner.rebuild_token_counter()
        self.renderer.info(f"已压缩：保留最近 {len(recent)} 条消息")
        return True
