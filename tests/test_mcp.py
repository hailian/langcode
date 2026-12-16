"""MCP 客户端测试：真实 FastMCP stdio server 端到端桥接、状态、REPL 集成。"""

import asyncio
import sys

import pytest
from langchain_core.messages import AIMessage

from langcode.agent.runner import AgentCallbacks, AgentRunner
from langcode.config.models import McpConfig, McpServerConfig, langcodeConfig
from langcode.llm.mock import MockModel
from langcode.mcp_client import McpManager
from langcode.tools.base import ToolContext, run_tool
from langcode.tools.registry import create_default_registry

PY = sys.executable

MCP_SERVER_SCRIPT = """\
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("test-server")

@mcp.tool()
def add(a: int, b: int) -> int:
    \"\"\"两数相加\"\"\"
    return a + b

@mcp.tool()
def greet(name: str) -> str:
    \"\"\"打招呼\"\"\"
    return f"你好，{name}！"

@mcp.resource("config://greeting")
def greeting_resource() -> str:
    \"\"\"问候配置\"\"\"
    return "GREETING=你好"

@mcp.prompt()
def review_prompt(target: str) -> str:
    \"\"\"生成评审提示\"\"\"
    return f"请评审 {target}"

if __name__ == "__main__":
    mcp.run()
"""


@pytest.fixture()
def server_cfg(tmp_path):
    script = tmp_path / "mcp_server.py"
    script.write_text(MCP_SERVER_SCRIPT, encoding="utf-8")
    return McpServerConfig(type="stdio", command=PY, args=[str(script)], timeout_ms=30_000)


async def test_connect_stdio_and_bridge_tools(tmp_path, server_cfg):
    config = McpConfig(enabled=True, servers={"math": server_cfg})
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert statuses[0].connected, statuses[0].error
    assert statuses[0].tool_count >= 2
    assert manager.all_tools()
    assert "add" in {t.name for t in manager._tools["math"]}
    await manager.aclose()


async def test_disabled_and_missing_dep(tmp_path):
    # 全局 enabled=False
    config = McpConfig(enabled=False, servers={"s": McpServerConfig(type="stdio", command="x")})
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert statuses[0].error == "MCP 未启用"
    # 单 server enabled=False
    config_per = McpConfig(enabled=True, servers={"s": McpServerConfig(type="stdio", command="x", enabled=False)})
    manager_per = McpManager(config_per, tmp_path)
    statuses_per = await manager_per.connect()
    assert statuses_per[0].error == "已禁用"
    # 缺 command
    config2 = McpConfig(enabled=True, servers={"s": McpServerConfig(type="stdio")})
    manager2 = McpManager(config2, tmp_path)
    statuses2 = await manager2.connect()
    assert not statuses2[0].connected and "缺少" in statuses2[0].error


async def test_failed_server_isolated(tmp_path):
    config = McpConfig(
        enabled=True,
        servers={
            "bad": McpServerConfig(type="stdio", command=PY, args=[str(tmp_path / "nope.py")]),
            "badurl": McpServerConfig(type="http", url="http://127.0.0.1:1/mcp"),
        },
    )
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert len(statuses) == 2
    assert all(not s.connected for s in statuses)
    await manager.aclose()


def test_json_schema_to_model_nested_and_required_default():
    """schema 转换递归展开：嵌套 object 生成嵌套模型、array 保元素类型、
    required+default 保留真实类型（不再降级 Optional）。"""
    from pydantic import ValidationError

    from langcode.mcp_client import json_schema_to_model

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "名称"},
            "opts": {
                "type": "object",
                "properties": {"retries": {"type": "integer"}},
                "required": ["retries"],
            },
            "tags": {"type": "array", "items": {"type": "string"}},
            "forced": {"type": "integer", "default": 3},
        },
        "required": ["name", "opts", "forced"],
    }
    model = json_schema_to_model("Demo", schema)
    inst = model(name="n", opts={"retries": 1})  # forced 省略 → 默认 3（类型仍为 int）
    assert inst.forced == 3 and isinstance(inst.forced, int)
    with pytest.raises(ValidationError):
        model(name="n", forced=1)  # 缺 opts（必填）
    ok = model(name="n", forced=1, opts={"retries": "5"}, tags=["a", "b"])
    assert ok.opts.retries == 5 and isinstance(ok.opts.retries, int)  # 嵌套模型校验+转型
    assert ok.tags == ["a", "b"]


def test_json_schema_to_model_anyof_oneof_union():
    """anyOf/oneOf 组合合成 Union 类型：保住「字符串或数字」语义，
    不再整体回退为 str 导致模型可传任意类型或校验失真。"""
    from langcode.mcp_client import json_schema_to_model

    schema = {
        "type": "object",
        "properties": {
            "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            "choice": {"oneOf": [{"type": "string"}, {"type": "boolean"}]},
            "single": {"anyOf": [{"type": "string"}]},  # 单成员 anyOf 等价直接取该类型
        },
    }
    model = json_schema_to_model("Combo", schema)
    # anyOf：字符串与整数皆可
    assert model(id="abc").id == "abc"
    assert model(id=42).id == 42
    # oneOf：字符串与布尔皆可
    assert model(choice="yes").choice == "yes"
    assert model(choice=True).choice is True
    # 单成员：等价于 string
    assert model(single="x").single == "x"
    assert model.model_json_schema()  # 模型可序列化（Union 正常参与 schema 生成）


async def test_failed_connect_closes_client(tmp_path, monkeypatch):
    """get_tools 失败时已构造的 client 必须被关闭（否则 stdio 子进程/会话泄漏，
    aclose 永远关不到未入册的 client）。"""
    import langchain_mcp_adapters.client as adapters_client

    closed: list[object] = []

    class FakeClient:
        def __init__(self, connections) -> None:
            self.connections = connections

        async def get_tools(self):
            raise RuntimeError("boom")

        async def aclose(self):
            closed.append(self)

    monkeypatch.setattr(adapters_client, "MultiServerMCPClient", FakeClient)
    config = McpConfig(
        enabled=True, servers={"boom": McpServerConfig(type="http", url="http://127.0.0.1:1/mcp")}
    )
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert not statuses[0].connected and "RuntimeError" in statuses[0].error
    assert len(closed) == 1  # 泄漏路径：此前失败 client 不被关闭
    assert manager._clients == {}


async def test_mcp_tool_spec_registered_and_callable(tmp_path, server_cfg):
    """MCP 工具桥接为 ToolSpec（mcp__math__add）并可通过 run_tool 调用。"""
    config = McpConfig(enabled=True, servers={"math": server_cfg})
    manager = McpManager(config, tmp_path)
    await manager.connect()


    from langcode.mcp_client import json_schema_to_model
    from langcode.tools.base import RiskLevel, SideEffectScope, ToolSpec

    registry = create_default_registry()
    for server, tool in manager.all_tools():
        spec_name = f"mcp__{server}__{tool.name}"
        schema = tool.args_schema
        args_model = json_schema_to_model(spec_name, schema) if isinstance(schema, dict) else schema

        def _make_handler(t):
            async def _handler(args: dict, ctx: ToolContext) -> str:
                return str(await t.ainvoke(args))

            return _handler

        registry.register(
            ToolSpec(
                name=spec_name,
                description=f"[MCP:{server}] {tool.description}",
                handler=_make_handler(tool),
                args_model=args_model,
                read_only=False,
                risk_level=RiskLevel.MEDIUM,
                side_effect_scope=SideEffectScope.NETWORK,
            )
        )
    spec = registry.get("mcp__math__add")
    assert spec is not None
    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
    outcome = await run_tool(spec, {"a": 2, "b": 3}, ctx)
    assert outcome.ok and "5" in outcome.output
    await manager.aclose()


async def test_agent_calls_mcp_tool(tmp_path, server_cfg):
    """主 agent loop 直接调用 MCP 工具并回灌结果。"""
    registry = create_default_registry()


    from langcode.mcp_client import json_schema_to_model
    from langcode.tools.base import RiskLevel, SideEffectScope, ToolSpec

    manager = McpManager(McpConfig(enabled=True, servers={"math": server_cfg}), tmp_path)
    await manager.connect()
    for server, tool in manager.all_tools():
        spec_name = f"mcp__{server}__{tool.name}"
        schema = tool.args_schema
        args_model = json_schema_to_model(spec_name, schema) if isinstance(schema, dict) else schema

        def _make_handler(t):
            async def _handler(args: dict, ctx: ToolContext) -> str:
                return str(await t.ainvoke(args))

            return _handler

        registry.register(
            ToolSpec(
                name=spec_name,
                description=f"[MCP:{server}] {tool.description}",
                handler=_make_handler(tool),
                args_model=args_model,
                risk_level=RiskLevel.MEDIUM,
                side_effect_scope=SideEffectScope.NETWORK,
            )
        )
    ctx = ToolContext(working_dir=tmp_path, session_id="t", extra={"todo_store": []})
    model = MockModel.from_steps(
        [
            AIMessage(content="", tool_calls=[{"name": "mcp__math__add", "args": {"a": 20, "b": 22}, "id": "c1"}]),
            AIMessage(content="42"),
        ]
    )
    runner = AgentRunner(model, registry, ctx, thread_id="mcp1")
    final = await runner.run("算一下", AgentCallbacks())
    assert final.content == "42"
    await manager.aclose()


async def test_repl_mcp_lifecycle(tmp_path, server_cfg):
    """REPLApp 启动时连接 MCP 并注册工具；/mcp 展示状态。"""
    from rich.console import Console

    from langcode.repl.app import REPLApp

    config = langcodeConfig(
        provider={"mock": True},
        session={"store_path": str(tmp_path / "s.sqlite3")},
        mcp={"enabled": True, "servers": {"math": server_cfg.model_dump()}},
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        assert app.registry.get("mcp__math__add") is not None
        app.handle_command("/mcp")
        out = app.console.export_text()
        assert "math" in out and "已连接" in out
    finally:
        await app.aclose()


async def test_repl_mcp_tool_metadata_conservative(tmp_path, server_cfg):
    """MCP 工具元数据按保守上限声明：非并发安全、SYSTEM 范围、server 级调用超时。"""
    from rich.console import Console

    from langcode.repl.app import REPLApp

    server_cfg.tool_timeout_ms = 7_500
    config = langcodeConfig(
        provider={"mock": True},
        session={"store_path": str(tmp_path / "s.sqlite3")},
        mcp={"enabled": True, "servers": {"math": server_cfg.model_dump()}},
    )
    app = REPLApp(config, working_dir=tmp_path, console=Console(record=True, width=100))
    try:
        await app._ensure_session()
        spec = app.registry.get("mcp__math__add")
        assert spec is not None
        assert not spec.concurrent_safe
        assert spec.side_effect_scope.value == "system"
        assert spec.timeout_ms == 7_500
    finally:
        await app.aclose()


async def test_mcp_aclose_tolerates_legacy_clients(tmp_path, server_cfg):
    """aclose 对持有持久会话的旧版 client 尽力调用 aclose/close，不抛错。"""
    config = McpConfig(enabled=True, servers={"math": server_cfg})
    manager = McpManager(config, tmp_path)
    await manager.connect()

    class LegacyClient:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            self.closed = True

    legacy = LegacyClient()
    manager._clients["legacy"] = legacy
    await manager.aclose()
    assert legacy.closed
    assert manager._clients == {} and manager._tools == {}


async def test_mcp_read_only_server_declaration(tmp_path):
    """server 级 read_only 声明：只读 server 的桥接工具收窄标记。

    注入假 manager 让 _register_mcp_tools 走两个 server：声明 read_only 的
    工具 read_only=True / LOW 风险 / NONE 作用域（build 模式免确认、plan 可用），
    未声明的保持保守声明（MEDIUM / SYSTEM）。
    """
    from langcode.config.models import langcodeConfig
    from langcode.repl.app import REPLApp

    class FakeTool:
        name = "lookup"
        description = "查询文档"
        args_schema = None

        async def ainvoke(self, args):
            return "doc"

    class FakeManager:
        def __init__(self, config):
            self.config = config
            self._tools = {"docs": [FakeTool()], "writer": [FakeTool()]}

        def all_tools(self):
            return [("docs", self._tools["docs"][0]), ("writer", self._tools["writer"][0])]

    config = langcodeConfig(
        provider={"mock": True},
        mcp={
            "enabled": True,
            "servers": {
                "docs": {"read_only": True},
                "writer": {},
            },
        },
    )
    app = REPLApp(config, working_dir=tmp_path)
    app.mcp = FakeManager(config.mcp)  # type: ignore[assignment]
    app._register_mcp_tools()

    docs_spec = app.registry.get("mcp__docs__lookup")
    writer_spec = app.registry.get("mcp__writer__lookup")
    assert docs_spec is not None and writer_spec is not None
    assert docs_spec.read_only is True
    assert docs_spec.risk_level.value == "low"
    assert docs_spec.side_effect_scope.value == "none"
    assert writer_spec.read_only is False
    assert writer_spec.risk_level.value == "medium"
    assert writer_spec.side_effect_scope.value == "system"


def test_stdio_connection_env_strips_credentials(tmp_path, monkeypatch):
    """MCP stdio server 的环境变量与 bash 同口径：剥离凭据类变量，
    server.env 显式配置的键有意提供、优先合入且不剥离。"""
    from langcode.config.models import McpConfig, McpServerConfig
    from langcode.mcp_client import McpManager

    monkeypatch.setenv("langcode_API_KEY", "sk-secret")
    monkeypatch.setenv("PLAIN_VAR", "keep-me")
    server = McpServerConfig(
        type="stdio", command="x",
        env={"MY_EXPLICIT_KEY": "intentional", "langcode_TOKEN": "intentional-token"},
    )
    manager = McpManager(McpConfig(enabled=True, servers={"s": server}), tmp_path)
    connection = manager._connection(server)
    env = connection["env"]
    assert "langcode_API_KEY" not in env
    assert env["PLAIN_VAR"] == "keep-me"
    assert env["MY_EXPLICIT_KEY"] == "intentional"
    assert env["langcode_TOKEN"] == "intentional-token"  # 显式配置优先于剥离


# ---- 缺点 24：resources/prompts 桥接、并行连接、aclose 状态同步 ----

async def test_bridge_resources_and_prompts(tmp_path, server_cfg):
    """resources/prompts 桥接为标准命名的桥接工具并可调用（旧代码只桥接 tools）。

    list_resources/read_resource/list_prompts/get_prompt 经同一
    mcp__<server>__<tool> 命名管线暴露；tool_count 只计远程工具。
    """
    config = McpConfig(enabled=True, servers={"math": server_cfg})
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert statuses[0].connected, statuses[0].error
    names = {t.name for t in manager._tools["math"]}
    assert {"list_resources", "read_resource", "list_prompts", "get_prompt"} <= names
    assert statuses[0].tool_count >= 2  # 只计远程工具，不含 4 个桥接

    by_name = {t.name: t for t in manager._tools["math"]}
    listing = await by_name["list_resources"].ainvoke({})
    assert "config://greeting" in listing
    content = await by_name["read_resource"].ainvoke({"uri": "config://greeting"})
    assert "GREETING=你好" in content
    prompts = await by_name["list_prompts"].ainvoke({})
    assert "review_prompt" in prompts and "target" in prompts
    rendered = await by_name["get_prompt"].ainvoke(
        {"prompt_name": "review_prompt", "arguments": {"target": "src/auth.py"}}
    )
    assert "请评审 src/auth.py" in rendered
    await manager.aclose()


async def test_bridge_tools_yield_to_same_name_remote_tool(tmp_path, server_cfg, monkeypatch):
    """server 自身声明与桥接同名的工具时，桥接让位（不覆盖远程声明）。"""
    import langchain_mcp_adapters.client as adapters_client

    class FakeTool:
        name = "list_resources"
        description = "远程同名工具"
        args_schema = None

        async def ainvoke(self, args):
            return "remote"

    class FakeClient:
        def __init__(self, connections) -> None:
            pass

        async def get_tools(self):
            return [FakeTool()]

        async def aclose(self):
            pass

    monkeypatch.setattr(adapters_client, "MultiServerMCPClient", FakeClient)
    config = McpConfig(enabled=True, servers={"s": McpServerConfig(type="http", url="http://x/mcp")})
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert statuses[0].connected
    names = [t.name for t in manager._tools["s"]]
    assert names.count("list_resources") == 1
    assert "read_resource" in names  # 其余桥接照常
    await manager.aclose()


async def test_connect_servers_in_parallel(tmp_path, monkeypatch):
    """多 server 并行连接：所有 get_tools 同时在途（串行实现会互等超时）。"""
    import langchain_mcp_adapters.client as adapters_client

    gate = asyncio.Event()
    arrived = {"n": 0}

    class FakeClient:
        def __init__(self, connections) -> None:
            pass

        async def get_tools(self):
            arrived["n"] += 1
            if arrived["n"] == 2:
                gate.set()  # 全部到齐才放行：串行实现下首个 get_tools 永远等不到
            await asyncio.wait_for(gate.wait(), timeout=5)
            return []

        async def aclose(self):
            pass

    monkeypatch.setattr(adapters_client, "MultiServerMCPClient", FakeClient)
    config = McpConfig(
        enabled=True,
        servers={
            "a": McpServerConfig(type="http", url="http://a/mcp"),
            "b": McpServerConfig(type="http", url="http://b/mcp"),
        },
    )
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert arrived["n"] == 2  # 串行实现：首个 get_tools 永远等不到 gate 置位而超时
    assert [s.name for s in statuses] == ["a", "b"]  # 结果顺序与配置声明序一致
    assert all(s.connected for s in statuses)
    await manager.aclose()


async def test_aclose_marks_status_disconnected(tmp_path, server_cfg):
    """aclose 后 status_list() 不再报 connected（旧代码保留旧状态）。"""
    config = McpConfig(enabled=True, servers={"math": server_cfg})
    manager = McpManager(config, tmp_path)
    statuses = await manager.connect()
    assert statuses[0].connected
    await manager.aclose()
    after = manager.status_list()
    assert not after[0].connected
    assert after[0].tool_count == 0
    assert "已关闭" in after[0].error
    assert manager.all_tools() == []
