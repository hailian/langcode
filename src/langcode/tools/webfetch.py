"""webfetch 工具：抓取 URL，剥除 HTML 标签转纯文本后返回。

带 SSRF 防护：目标主机（含每一跳重定向）解析出的 IP 若落在
私网/回环/链路本地/保留段则拒绝——webfetch 是只读工具，plan/build
模式免确认放行，不设防会被 prompt 注入借道探测内网。

DNS rebinding 防护的实现：校验通过的解析结果直接钉死到连接层——请求
URL 的 host 改写为已校验 IP（Host 头与 TLS SNI 经 sni_hostname 扩展
保持原主机，证书校验与虚拟主机路由不受影响），连接过程完全不查 DNS。
旧实现靠进程级替换 socket.getaddrinfo 查表（pin 注册表 shim）：全局
monkeypatch 只能拦截"调用点动态查找 socket.getaddrinfo"的库，进程内
任何在首次 webfetch 前已 `from socket import getaddrinfo` 捕获原引用的
第三方库都绕过 pin 回退真实解析，rebinding 防护对该路径失效——
连接层钉死不依赖任何全局替换，per-request 无状态、无注册表竞态。
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
from urllib.parse import urljoin, urlsplit, urlunsplit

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


def _build_pinned_request(client: httpx.AsyncClient, url: str, infos: list[tuple]) -> httpx.Request:
    """构造连向已校验 IP 的请求：URL host 改写为校验通过的首个 IP
    （getaddrinfo 序即 OS 偏好序），Host 头与 TLS SNI（sni_hostname 扩展，
    httpcore 连接层取此值做 server_hostname，证书校验随之按原主机名进行）
    保持原主机——虚拟主机路由与 HTTPS 校验不受影响，连接过程不查 DNS。

    旧实现把解析结果登记进注册表、替换全局 socket.getaddrinfo 查表：
    全局替换无法约束已捕获原引用的库（rebinding 防护可被绕过），且需要
    注册表互斥与引用计数防提前注销。改写 URL 后 DNS 校验结果即连接目标，
    无状态、无可绕过面。
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    ip = infos[0][4][0]
    ip_netloc = f"[{ip}]" if ":" in ip else ip  # IPv6 字面量需方括号
    if parts.port is not None:
        ip_netloc = f"{ip_netloc}:{parts.port}"
    rewritten = urlunsplit((parts.scheme, ip_netloc, parts.path or "/", parts.query, ""))
    return client.build_request(
        "GET",
        rewritten,
        # Host 头用原 authority（含显式端口、去 userinfo）——与 httpx 对
        # 原 URL 的自动 Host 一致
        headers={"Host": parts.netloc.rsplit("@", 1)[-1]},
        extensions={"sni_hostname": host},
    )


async def _read_body_capped(resp: httpx.Response) -> str:
    """流式读取响应体，达 _MAX_BODY_BYTES 即停止下载（send 以 stream=True 发出）。

    达到上限时附截断说明——正文本身后续还会被 run_tool 按 max_chars 截断，
    此处先拦内存峰值与下载量。调用方负责 resp.aclose()（含未读完即停止的路径）。
    跨过上限的 chunk 只取到上限为止的部分（旧实现先 append 后判——超限块
    整块入内存，下载量与内存峰值多出一个 chunk）。
    """
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        overflow = total + len(chunk) - _MAX_BODY_BYTES
        if overflow >= 0:
            chunks.append(chunk[: len(chunk) - overflow])
            total = _MAX_BODY_BYTES
            break
        chunks.append(chunk)
        total += len(chunk)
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
        # 手动跟随重定向：每一跳都重新校验并钉死连接 IP，防公网 302 跳内网。
        # 下一跳 URL 以语义 URL（原主机）为基解析（urljoin）——连接用的
        # IP 改写 URL 不参与重定向基址，相对 Location 仍指向原主机
        current_url = url
        resp = None
        for _ in range(MAX_REDIRECTS + 1):
            infos = await resolve_public_host(current_url)
            request = _build_pinned_request(client, current_url, infos)
            resp = await client.send(request, stream=True, follow_redirects=False)
            if resp.is_redirect and resp.has_redirect_location:
                next_url = urljoin(current_url, resp.headers["location"])
                # 流式响应未读体：显式关闭释放连接，不留悬挂流
                await resp.aclose()
                current_url = next_url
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
