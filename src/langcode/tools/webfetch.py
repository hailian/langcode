"""webfetch 工具：抓取 URL，剥除 HTML 标签转纯文本后返回。

带 SSRF 防护：目标主机（含每一跳重定向）解析出的 IP 若落在
私网/回环/链路本地/保留段则拒绝——webfetch 是只读工具，plan/build
模式免确认放行，不设防会被 prompt 注入借道探测内网。
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
from urllib.parse import urlsplit

import httpx
import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

USER_AGENT = "langcode-agent/0.1 (+https://github.com/langcode)"

# 手动跟随的重定向跳数上限（每跳都做内网校验）
MAX_REDIRECTS = 5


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


async def assert_public_host(url: str) -> None:
    """校验 URL 目标主机解析出的全部 IP 均为公网地址；否则抛 ValueError。"""
    host = (urlsplit(url).hostname or "").strip()
    if not host:
        raise ValueError(f"URL 缺少主机名: {url}")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    except (OSError, ValueError) as exc:
        raise ValueError(f"主机解析失败: {host}（{exc}）") from exc
    blocked = sorted({info[4][0] for info in infos if is_blocked_ip(info[4][0])})
    if blocked:
        raise ValueError(
            f"拒绝访问内网/保留地址 {host} → {', '.join(blocked)}（webfetch 仅允许公网目标）"
        )


async def _run_webfetch(args: dict, ctx: ToolContext) -> str:
    url = args["url"]
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"仅支持 http/https URL: {url}")
    async with httpx.AsyncClient(
        timeout=30,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        # 手动跟随重定向：每一跳都重新校验目标，防公网 302 跳内网
        current_url = url
        resp = None
        for _ in range(MAX_REDIRECTS + 1):
            await assert_public_host(current_url)
            resp = await client.send(client.build_request("GET", current_url), follow_redirects=False)
            if resp.is_redirect and resp.has_redirect_location:
                current_url = str(resp.next_request.url)
                continue
            break
        else:
            return f"错误: 重定向超过 {MAX_REDIRECTS} 跳，已中止: {url}"
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "")
    if "html" in content_type:
        body = _html_to_text(resp.text)
    else:
        body = resp.text
    return f"[{url}]（{resp.status_code}，content-type: {content_type or '未知'}）\n{body}"


def webfetch_tool() -> ToolSpec:
    return ToolSpec(
        name="webfetch",
        description=(
            "抓取网页/接口内容并转为纯文本返回（自动跟随重定向，仅公网目标，"
            "内网/回环/链路本地地址被拒绝）。仅 http/https。"
        ),
        handler=_run_webfetch,
        args_model=WebFetchArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.MEDIUM,
        side_effect_scope=SideEffectScope.NETWORK,
        timeout_ms=45_000,
    )
