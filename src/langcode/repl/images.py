"""用户输入指向图片文件时的多模态内容构造：REPLApp 的图片输入职责。

从 repl/app.py 拆出的独立关注面（缺点 21 God class 拆分）：
- 扩展名/MIME 判定、字节上限、stat 预检 + TOCTOU 复查
- base64 data URL 构造（超限时拒绝并给可读提示）
"""

from __future__ import annotations

import asyncio
from pathlib import Path


class ImageInputMixin:
    """图片输入支持（纯无状态：常量在类上，方法经 self 引用装配属性）。"""

    _IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
    # 标准 MIME：.jpg 的正确类型是 image/jpeg（image/jpg 非标准，
    # 主流模型 API 会拒绝）；未列扩展名回退 image/{ext}
    _IMAGE_MIME = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }

    # 图片输入 base64 编码前字节上限：全量读入并编码会把整张图塞进上下文
    # 才由上游报错，撑爆窗口前没有拦截点（参考 read_file 的 10MB 防线）
    MAX_IMAGE_BYTES = 10 * 1024 * 1024

    async def _image_content(self, user_text: str) -> list[dict] | None:
        """用户输入指向图片文件时构造多模态内容块（text + image_url data URL）。

        模型不支持多模态时由上游报错（fail loud 而非静默丢图）。
        超过 MAX_IMAGE_BYTES 的图片拒绝：base64 后约放大 33%，在入参侧
        拦截并引导改用文件描述/裁剪后的小图，而非等上下文爆炸。
        文件 stat + 读字节是同步 I/O：放 to_thread，避免接近 10MB 上限的
        大图读取阻塞事件循环（与 fs 工具、grep 的 to_thread 口径一致）。
        """
        candidate = Path(user_text.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = self.working_dir / candidate
        try:
            is_file = candidate.is_file()
        except (OSError, ValueError):
            # 超长输入（单段 >255 字节）等 stat 失败：ENAMETOOLONG 不在
            # pathlib 的忽略表、会从 is_file 逃逸——按非图片路径处理
            return None
        if not is_file or candidate.suffix.lower() not in self._IMAGE_EXTS:
            return None
        try:
            size, data = await asyncio.to_thread(self._read_image_bytes, candidate)
        except OSError:
            return None
        if size > self.MAX_IMAGE_BYTES:
            self.renderer.info(
                f"图片过大（{size} 字节 > {self.MAX_IMAGE_BYTES} 上限），拒绝整图输入：{candidate}。"
                "可用 bash 裁剪（如 imagemagick/ffmpeg）后指向小图，或直接文字描述内容"
            )
            return None
        import base64

        encoded = base64.b64encode(data).decode("ascii")
        suffix = candidate.suffix.lower()
        mime = self._IMAGE_MIME.get(suffix, f"image/{suffix[1:]}")
        return [
            {"type": "text", "text": f"用户附上了图片 {candidate}，请分析其中的内容。"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ]

    def _read_image_bytes(self, candidate: Path) -> tuple[int, bytes]:
        """同步读图片字节（供 to_thread 调用）：返回 (大小, 数据)。

        stat 预检在读取之前：超限文件不发起读取——旧实现先 read_bytes
        全量进内存、调用方再按 stat.st_size 判超限，GB 级图片先撑内存
        才被拒。读取后按实际字节数返回（调用方复查）：stat 与 read 之间
        文件变大时超限数据不漏网（TOCTOU）。
        """
        size = candidate.stat().st_size
        if size > self.MAX_IMAGE_BYTES:
            return size, b""
        data = candidate.read_bytes()
        return len(data), data
