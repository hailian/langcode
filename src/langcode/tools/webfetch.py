"""webfetch 工具：抓取 URL，剥除 HTML 标签转纯文本后返回。"""

from __future__ import annotations

import re

import httpx
import pydantic

from langcode.tools.base import RiskLevel, SideEffectScope, ToolContext, ToolSpec

USER_AGENT = "langcode-agent/0.1 (+https://github.com/langcode)"


class WebFetchArgs(pydantic.BaseModel):
    url: str = pydantic.Field(description="要抓取的 URL（http/https）")


_TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_RE = re.compile(r"\s{2,}")


def _html_to_text(html: str) -> str:
    html = _TAG_RE.sub(" ", html)
    text = _ANY_TAG_RE.sub(" ", html)
    text = _SCRIPT_RE.sub("\n", text)
    return text.strip()


async def _run_webfetch(args: dict, ctx: ToolContext) -> str:
    url = args["url"]
    if not url.startswith(("http://", "https://")):
        return f"错误: 仅支持 http/https URL: {url}"
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=30,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        resp = await client.get(url)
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
        description="抓取网页/接口内容并转为纯文本返回（自动跟随重定向）。仅 http/https。",
        handler=_run_webfetch,
        args_model=WebFetchArgs,
        read_only=True,
        concurrent_safe=True,
        risk_level=RiskLevel.MEDIUM,
        side_effect_scope=SideEffectScope.NETWORK,
        timeout_ms=45_000,
    )
