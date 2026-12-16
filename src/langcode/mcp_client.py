"""MCP 客户端：stdio/http(sse) server 连接与工具桥接（命名 mcp__<server>__<tool>）。

依赖可选安装：pip install -e ".[mcp]"（langchain-mcp-adapters + mcp）。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langcode.config.models import McpConfig, McpServerConfig
from langcode.proc_env import sanitized_env

_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
}


def _annotation_of(name: str, meta: dict) -> type:
    """JSON schema 片段 → pydantic 类型注解（object/array 递归展开）。"""
    schema_type = meta.get("type")
    if schema_type == "array":
        items = meta.get("items") if isinstance(meta.get("items"), dict) else {}
        return list[_annotation_of(name, items)]
    if schema_type == "object" and isinstance(meta.get("properties"), dict):
        # 嵌套对象：生成嵌套 pydantic 模型（塌缩成 dict 会丢失内部结构与必填语义）
        import pydantic

        nested_fields = _fields_from_properties(f"{name}_", meta["properties"], meta.get("required") or [])
        if not nested_fields:
            return dict
        return pydantic.create_model(f"{name}_Nested", **nested_fields)
    # anyOf/oneOf 组合：成员类型合成 Union（单成员 anyOf 等价直接取该成员），
    # 保住「字符串或数字」这类语义；全部回退后仍是 str 兜底
    combos = [k for k in ("anyOf", "oneOf") if isinstance(meta.get(k), list)]
    if combos:
        members = []
        for branch in meta[combos[0]]:
            branch_type = _annotation_of(name, branch if isinstance(branch, dict) else {})
            if branch_type not in members:
                members.append(branch_type)
        if members:
            if len(members) == 1:
                return members[0]
            result: Any = members[0]
            for member in members[1:]:
                result = result | member  # typing 联合类型语法（| 运算符）
            return result
    return _TYPE_MAP.get(schema_type, str)


def _fields_from_properties(prefix: str, properties: dict, required: list[str]) -> dict[str, tuple]:
    """properties + required → pydantic 字段表。

    required 且带 default：保留真实类型（非 | None）+ 默认值——旧实现降级为
    Optional 类型，下发模型的参数 schema 失真（模型可传 null）。
    """
    import pydantic

    fields: dict[str, tuple] = {}
    for prop, meta in properties.items():
        meta = meta if isinstance(meta, dict) else {}
        py_type = _annotation_of(f"{prefix}{prop}", meta)
        description = meta.get("description", "")
        if prop in required:
            if "default" in meta:
                fields[prop] = (py_type, pydantic.Field(default=meta["default"], description=description))
            else:
                fields[prop] = (py_type, pydantic.Field(..., description=description))
        else:
            fields[prop] = (py_type | None, pydantic.Field(default=meta.get("default"), description=description))
    return fields


def json_schema_to_model(name: str, schema: dict) -> type:
    """把 MCP 工具的 JSON schema 转为 pydantic 模型（供 ToolSpec 校验与 bind_tools）。

    支持嵌套 object（递归生成嵌套模型）与 array 元素类型；仅顶层原始类型
    映射无法表达的（如 anyOf/oneOf 组合）回退为 str/dict 保守处理。
    """
    import pydantic

    fields = _fields_from_properties(f"{name}_", schema.get("properties") or {}, schema.get("required") or [])
    if not fields:
        fields["payload"] = (dict | None, pydantic.Field(default=None, description="自由参数"))
    return pydantic.create_model(f"{name}_Args", **fields)


@dataclass
class McpServerStatus:
    name: str
    type: str
    connected: bool
    tool_count: int = 0
    error: str = ""


class McpManager:
    """按配置逐个连接 MCP server；单 server 失败不影响其他。"""

    def __init__(self, config: McpConfig, working_dir: Path) -> None:
        self.config = config
        self.working_dir = working_dir
        self._clients: dict[str, Any] = {}
        self._tools: dict[str, list[Any]] = {}  # server -> tools
        self._status: dict[str, McpServerStatus] = {}

    @staticmethod
    def available() -> bool:
        try:
            import langchain_mcp_adapters  # noqa: F401

            return True
        except ImportError:
            return False

    def _connection(self, server: McpServerConfig) -> dict[str, Any] | None:
        """配置转连接定义；缺关键字段返回 None（状态里给原因）。"""
        if server.type == "stdio":
            if not server.command:
                return None
            return {
                "transport": "stdio",
                "command": server.command,
                "args": server.args,
                # 与 bash 工具同口径剥离凭据类环境变量；server.env 是用户
                # 显式配置（有意提供的键优先合入、不剥离）
                "env": sanitized_env(server.env),
                "cwd": str(server.cwd) if server.cwd else str(self.working_dir),
            }
        if server.type in ("http", "sse"):
            if not server.url:
                return None
            transport = "streamable_http" if server.type == "http" else "sse"
            return {"transport": transport, "url": server.url, "headers": server.headers}
        return None

    async def connect(self) -> list[McpServerStatus]:
        """连接全部 enabled server 并拉取工具。

        各 server 并行连接（此前逐个串行，一个慢 server 拖长全部启动时间）；
        结果顺序与配置声明序一致（gather 保序），单 server 失败隔离不变。
        """
        self._status = {}
        self._tools = {}
        self._clients = {}
        if not self.config.enabled or not self.available():
            reason = "MCP 未启用" if not self.config.enabled else "MCP 依赖未安装（pip install -e '.[mcp]'）"
            for name, server in self.config.servers.items():
                self._status[name] = McpServerStatus(name, server.type, False, error=reason)
            return self.status_list()
        from langchain_mcp_adapters.client import MultiServerMCPClient

        async def _connect_one(name: str, server: McpServerConfig) -> None:
            if not server.enabled:
                self._status[name] = McpServerStatus(name, server.type, False, error="已禁用")
                return
            connection = self._connection(server)
            if connection is None:
                self._status[name] = McpServerStatus(
                    name, server.type, False, error="缺少 command/url 配置"
                )
                return
            try:
                client = MultiServerMCPClient({name: connection})
                try:
                    # 连接/发现超时接线（此前 timeout_ms 是死配置）：
                    # get_tools 失败路径先关闭已构造的 client 再降级
                    tools = await asyncio.wait_for(
                        client.get_tools(), timeout=server.timeout_ms / 1000
                    )
                except BaseException:
                    # 连接失败也必须关闭已构造的 client：stdio 会话/子进程可能已启动，
                    # 不入 _clients 意味着 aclose 永远关不到它（进程/连接泄漏）
                    await self._close_client(client)
                    raise
                bridge = self._build_bridge_tools(name, client, {t.name for t in tools})
                self._clients[name] = client
                self._tools[name] = tools + bridge
                # tool_count 只计 server 声明的远程工具（/mcp 展示口径不变），
                # resources/prompts 桥接工具经 all_tools() 进入注册管线
                self._status[name] = McpServerStatus(name, server.type, True, tool_count=len(tools))
            except asyncio.TimeoutError:
                self._status[name] = McpServerStatus(
                    name, server.type, False, error=f"连接超时（>{server.timeout_ms}ms）"
                )
            except Exception as exc:  # noqa: BLE001 —— 单 server 失败不影响整体
                self._status[name] = McpServerStatus(
                    name, server.type, False, error=f"{type(exc).__name__}: {exc}"
                )

        await asyncio.gather(*(_connect_one(name, server) for name, server in self.config.servers.items()))
        return self.status_list()

    def _build_bridge_tools(self, name: str, client: Any, remote_names: set[str]) -> list[Any]:
        """为已连接 server 构造 resources/prompts 桥接工具（此前只桥接 tools）。

        四个标准 MCP 原语按同一 mcp__<server>__<tool> 命名入管线：
        list_resources / read_resource / list_prompts / get_prompt——经
        client.session 会话逐个调用（adapters 口径：按调用建会话用完即关）。
        与 server 自身同名工具冲突时让位（不覆盖远程声明）。
        """
        import pydantic
        from langchain_core.tools import StructuredTool

        class ReadResourceArgs(pydantic.BaseModel):
            uri: str = pydantic.Field(..., description="资源 URI（先经 list_resources 枚举）")

        class GetPromptArgs(pydantic.BaseModel):
            prompt_name: str = pydantic.Field(..., description="prompt 名称（先经 list_prompts 枚举）")
            arguments: dict[str, str] | None = pydantic.Field(
                default=None, description="prompt 模板参数"
            )

        async def list_resources() -> str:
            async with client.session(name) as session:
                result = await session.list_resources()
            lines = [
                "  ".join(filter(None, [str(r.uri), r.name, r.mimeType or "", r.description or ""]))
                for r in result.resources
            ]
            return "\n".join(lines) or "（该 server 未声明 resource）"

        async def read_resource(uri: str) -> str:
            async with client.session(name) as session:
                result = await session.read_resource(uri)
            parts = []
            for c in result.contents:
                text = getattr(c, "text", None)
                if text is not None:
                    parts.append(f"[{c.uri}]\n{text}")
                else:
                    blob = getattr(c, "blob", "") or ""
                    parts.append(f"[{c.uri}]（二进制内容 base64，{len(blob)} 字符）")
            return "\n".join(parts) or "（空资源）"

        async def list_prompts() -> str:
            async with client.session(name) as session:
                result = await session.list_prompts()
            lines = []
            for p in result.prompts:
                args_desc = ", ".join(
                    f"{a.name}{'(必填)' if getattr(a, 'required', False) else ''}"
                    for a in (p.arguments or [])
                )
                lines.append(
                    "  ".join(filter(None, [p.name, p.description or "", args_desc]))
                )
            return "\n".join(lines) or "（该 server 未声明 prompt）"

        async def get_prompt(prompt_name: str, arguments: dict[str, str] | None = None) -> str:
            async with client.session(name) as session:
                result = await session.get_prompt(prompt_name, arguments)
            rendered = []
            for m in result.messages:
                text = getattr(m.content, "text", None)
                rendered.append(f"{m.role}: {text if text is not None else f'（非文本内容: {type(m.content).__name__}）'}")
            return "\n".join(rendered) or "（空 prompt）"

        builders = [
            StructuredTool.from_function(
                coroutine=list_resources, name="list_resources",
                description="[MCP bridge] 枚举该 server 声明的 resources（uri/名称/类型/描述）",
            ),
            StructuredTool.from_function(
                coroutine=read_resource, name="read_resource", args_schema=ReadResourceArgs,
                description="[MCP bridge] 按 URI 读取 resource 内容",
            ),
            StructuredTool.from_function(
                coroutine=list_prompts, name="list_prompts",
                description="[MCP bridge] 枚举该 server 声明的 prompts（名称/描述/参数）",
            ),
            StructuredTool.from_function(
                coroutine=get_prompt, name="get_prompt", args_schema=GetPromptArgs,
                description="[MCP bridge] 渲染指定 prompt（含参数），返回消息文本",
            ),
        ]
        return [b for b in builders if b.name not in remote_names]

    def all_tools(self) -> list[tuple[str, Any]]:
        """全部已连接 server 的工具 [(server, tool)]。"""
        pairs: list[tuple[str, Any]] = []
        for server, tools in self._tools.items():
            for tool in tools:
                pairs.append((server, tool))
        return pairs

    def status_list(self) -> list[McpServerStatus]:
        ordered = []
        for name in self.config.servers:
            if name in self._status:
                ordered.append(self._status[name])
        return ordered

    @staticmethod
    async def _close_client(client: Any) -> None:
        """尽力关闭单个 client（aclose/close 依次尝试，同步/异步兼容）。"""
        import inspect

        for closer_name in ("aclose", "close"):
            closer = getattr(client, closer_name, None)
            if closer is None:
                continue
            try:
                result = closer()
                if inspect.isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001 —— 清理尽力而为
                pass
            break

    async def aclose(self) -> None:
        """释放 client 引用并尽力关闭底层连接。

        langchain-mcp-adapters ≥0.2 按"每次工具调用新建会话、用完即关"管理
        stdio/http 连接，client 本身不持有持久会话；对旧版可能持有持久
        session/子进程的实现，尽力调用其 aclose/close，避免进程残留。
        """
        for client in self._clients.values():
            await self._close_client(client)
        self._clients = {}
        self._tools = {}
        # 状态同步：关闭后不再报 connected——此前 _status 保留旧状态，
        # status_list()（/mcp 展示）在 aclose 后仍显示「已连接」
        for status in self._status.values():
            status.connected = False
            status.tool_count = 0
            status.error = "已关闭"
