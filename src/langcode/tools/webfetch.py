"""webfetch 工具：抓取 URL，剥除 HTML 标签转纯文本后返回。

带 SSRF 防护：目标主机（含每一跳重定向）解析出的 IP 若落在
私网/回环/链路本地/保留段则拒绝——webfetch 是只读工具，plan/build
模式免确认放行，不设防会被 prompt 注入借道探测内网。

DNS rebinding 防护的实现：校验通过的解析结果登记为"pin"，本次请求
（含每跳重定向重新 pin）的 TCP 连接使用同一批已校验 IP，不再二次查询
DNS。pin 存于进程级注册表，socket.getaddrinfo 一次性替换为查表 shim
——不同主机的并发抓取各自 pin 并存、互不阻塞，只有注册/注销 pin
这一瞬间需要互斥。
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import threading
from urllib.parse import urlsplit

import httpx
import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

USER_AGENT = "langcode-agent/0.1 (+https://github.com/langcode)"

# 手动跟随的重定向跳数上限（每跳都做内网校验）
MAX_REDIRECTS = 5

# 原始响应体流式读取的字节上限：此前 resp.text 全量下载并转文本后才被
# run_tool 的 64K 截断——MB 级页面全量进内存再截，峰值内存与转换开销
# 都浪费。流式读到上限即停，正文预处理（去标签）只作用于截断后的文本。
_MAX_BODY_BYTES = 5 * 1024 * 1024

# 进程级 DNS pin 注册表：host -> {token: (已校验解析结果, 在用引用数)}。
# shim installed 一次后常驻；并发请求对不同 host 各自登记 pin、互不阻塞，
# 锁只保护注册表读写这个瞬间，不覆盖请求全程。
# 引用计数：同 host 并发时各自持有独立 token 的 pin，互不覆盖；
# 请求结束只注销自己的 token，全部 token 归零才清理 host——防止
# 先完成者的 pop 摘掉后发请求仍在用的 pin，导致其回退真实 DNS
#（DNS rebinding TOCTOU）。
_PIN_REGISTRY: dict[str, dict[int, tuple[list[tuple], int]]] = {}
_PINS_LOCK = threading.Lock()
_real_getaddrinfo = socket.getaddrinfo
_shim_installed = False


def _ensure_shim_installed() -> None:
    """把 socket.getaddrinfo 一次性替换为查表 shim（幂等，线程内安全）。"""
    global _shim_installed
    if _shim_installed:
        return
    with _PINS_LOCK:
        if _shim_installed:
            return
        socket.getaddrinfo = _registry_getaddrinfo
        _shim_installed = True


# 说明：shim 安装后常驻——请求可能并发在途，无法安全卸载；对未 pin 的
# host 是无锁透明转发（见 _registry_getaddrinfo），常驻开销为一次 dict 查找。
def _registry_getaddrinfo(host: str, port, *args, **kwargs):
    """查表 shim：命中 pin 的 host 直接返回已校验结果，其余透传真实解析。

    读路径无锁：注册表的增删在写入方持锁完成，读侧 `dict.get` 与
    `list(dict.values())` 在 CPython（GIL）下是原子操作——未 pin 的 host
    （LLM API、MCP、会话存储等进程内全部 DNS）不再为每次解析付出锁竞争。
    并发 pop 的竞态由「取值后再判空」兜底：极端情况下可能短暂返回一个
    刚注销但已通过校验的 pin，安全性不变。
    """
    entries = _PIN_REGISTRY.get(host)
    if entries:
        values = list(entries.values())
        if values:
            infos = values[0][0]
            # 原始 infos 端口为 0，按实际请求端口重建 sockaddr（兼容 IPv6 四元组）
            return [(f, t, p, cn, (sa[0], port, *sa[2:])) for f, t, p, cn, sa in infos]
    return _real_getaddrinfo(host, port, *args, **kwargs)


class WebFetchArgs(pydantic.BaseModel):
    url: str = pydantic.Field(description="要抓取的 URL（http/https）")


_TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s{2,}")


def _html_to_text(html: str) -> str:
    html = _TAG_RE.sub(" ", html)
    text = _ANY_TAG_RE.sub(" ", html)
    text = _WHITESPACE_RE.sub("\n", text)
    return text.strip()


# 运营商级 NAT 段（Python is_private 不覆盖），同样视为非公网
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def is_blocked_ip(ip: str) -> bool:
    """私网/回环/链路本地/保留/多播/未指定/CGNAT 地址一律视为内网。"""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return True  # 解析不出的地址按拒绝处理
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
        or addr in _CGNAT_NETWORK
    )


def _host_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").strip()
    if not host:
        raise ValueError(f"URL 缺少主机名: {url}")
    return host


async def resolve_public_host(url: str) -> list[tuple]:
    """解析目标主机并校验全部 IP 均为公网；返回校验通过的 addrinfo（供连接钉死复用）。"""
    host = _host_of(url)
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    except (OSError, ValueError) as exc:
        raise ValueError(f"主机解析失败: {host}（{exc}）") from exc
    blocked = sorted({info[4][0] for info in infos if is_blocked_ip(info[4][0])})
    if blocked:
        raise ValueError(
            f"拒绝访问内网/保留地址 {host} → {', '.join(blocked)}（webfetch 仅允许公网目标）"
        )
    return infos


async def _send_with_pinned_dns(client: httpx.AsyncClient, request: httpx.Request, url: str) -> httpx.Response:
    """校验并连接使用同一次解析结果：登记 pin 后发送，请求结束精确注销自己的 pin。

    以 stream=True 发送：响应体不随 send 预读进内存（默认 stream=False 会在
    返回前把整个响应体读完，后续的 5MB 截断只作用于已缓冲内容，「停止下载」
    形同虚设），读取侧由 _read_body_capped 流式封顶，调用方负责 aclose。
    注册表方案下不同主机的并发请求互不阻塞；同主机并发时各自 pin 独立
    存放（token 隔离，互不覆盖），先完成者只注销自己的 token——不会
    出现"pin 被提前 pop、后发请求回退真实 DNS"的 TOCTOU 窗口。
    """
    host = _host_of(url)
    infos = await resolve_public_host(url)
    _ensure_shim_installed()
    token = id(infos)  # infos 由本请求持有且登记在册，id 唯一
    with _PINS_LOCK:
        _PIN_REGISTRY.setdefault(host, {})[token] = (infos, 1)
    try:
        return await client.send(request, stream=True, follow_redirects=False)
    finally:
        with _PINS_LOCK:
            entries = _PIN_REGISTRY.get(host)
            if entries is not None:
                entries.pop(token, None)
                if not entries:
                    _PIN_REGISTRY.pop(host, None)


async def _read_body_capped(resp: httpx.Response) -> str:
    """流式读取响应体，达 _MAX_BODY_BYTES 即停止下载（send 以 stream=True 发出）。

    达到上限时附截断说明——正文本身后续还会被 run_tool 按 max_chars 截断，
    此处先拦内存峰值与下载量。调用方负责 resp.aclose()（含未读完即停止的路径）。
    """
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        chunks.append(chunk)
        total += len(chunk)
        if total >= _MAX_BODY_BYTES:
            break
    text = b"".join(chunks).decode("utf-8", errors="replace")
    if total >= _MAX_BODY_BYTES:
        text += f"\n…[响应体超过 {_MAX_BODY_BYTES} 字节，已截断]"
    return text


async def _run_webfetch(args: dict, ctx: ToolContext) -> str:
    url = args["url"]
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"仅支持 http/https URL: {url}")
    async with httpx.AsyncClient(
        timeout=30,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        # 手动跟随重定向：每一跳都重新校验并钉死 DNS，防公网 302 跳内网
        current_url = url
        resp = None
        for _ in range(MAX_REDIRECTS + 1):
            request = client.build_request("GET", current_url)
            resp = await _send_with_pinned_dns(client, request, current_url)
            if resp.is_redirect and resp.has_redirect_location:
                current_url = str(resp.next_request.url)
                # 流式响应未读体：显式关闭释放连接，不留悬挂流
                await resp.aclose()
                continue
            break
        else:
            return f"错误: 重定向超过 {MAX_REDIRECTS} 跳，已中止: {url}"
        # 流式读体封顶后必须关闭响应（含异常路径），否则连接池挂悬挂流
        try:
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            body = await _read_body_capped(resp)
        finally:
            await resp.aclose()
    if "html" in content_type:
        body = _html_to_text(body)
    return f"[{url}]（{resp.status_code}，content-type: {content_type or '未知'}）\n{body}"


def webfetch_tool() -> ToolSpec:
    return ToolSpec(
        name="webfetch",
        description=(
            "抓取网页/接口内容并转为纯文本返回（自动跟随重定向，仅公网目标，"
            "内网/回环/链路本地地址被拒绝，DNS 解析钉死防 rebinding）。仅 http/https。"
        ),
        handler=_run_webfetch,
        args_model=WebFetchArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.MEDIUM,
        side_effect_scope=SideEffectScope.NETWORK,
        timeout_ms=45_000,
        resume_hint="页面过长时可改用 bash curl + 管道过滤，或要求抓取更具体的子路径。",
    )
