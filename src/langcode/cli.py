"""CLI 入口：REPL、无交互模式与子命令。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# 导入 readline 以启用行编辑：未加载时 input() 退回终端驱动，
# 退格按字节删除，中文等多字节字符会删出乱码（每字 3 字节只删 1 字节）。
try:
    import readline  # noqa: F401
except ImportError:  # pragma: no cover - 平台无 readline（如 Windows）
    pass

from langcode import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langcode",
        description="LangGraph 版生产级 Agent CLI",
    )
    parser.add_argument("-V", "--version", action="version", version=f"langcode {__version__}")
    parser.add_argument(
        "-p",
        "--print",
        dest="prompt",
        metavar="PROMPT",
        help="无交互模式：执行单个 prompt 后退出",
    )
    parser.add_argument(
        "-C",
        "--cwd",
        dest="cwd",
        metavar="DIR",
        help="工作目录（默认当前目录）",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="工具结果完整输出",
    )
    parser.add_argument(
        "--permission-mode",
        dest="permission_mode",
        choices=["plan", "build", "edit", "yolo"],
        help="覆盖权限模式（同 langcode_PERMISSION_MODE）",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        metavar="ID",
        help="恢复指定会话（id 或 id 前缀），用于 REPL 或 -p 一次性模式",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["sessions", "workflow", "estimate-tokens"],
        help="子命令：sessions 列出历史会话；workflow <name|path> [k=v ...] 运行工作流；"
        "estimate-tokens --text <sample> 离线估算 token 数（校准 compaction.estimate_scale 用）",
    )
    parser.add_argument(
        "--text",
        dest="text",
        metavar="SAMPLE",
        help="estimate-tokens 的文本样本（stdin 可用 -）",
    )
    parser.add_argument(
        "extra_args",
        nargs="*",
        help="子命令参数",
    )
    return parser


def _run(args: argparse.Namespace) -> int:
    from langcode.config.loader import load_config
    from langcode.logging import setup_logging
    from langcode.repl.app import REPLApp
    from langcode.session.store import SessionStore

    setup_logging()
    config = load_config(cwd=Path(args.cwd) if args.cwd else None)
    if args.permission_mode:
        config.permission.mode = args.permission_mode  # pydantic v2 默认可变，直接覆盖 CLI 优先级
    working_dir = Path(args.cwd) if args.cwd else Path.cwd()

    if args.command == "estimate-tokens":
        from langcode.agent.compaction import estimate_tokens

        text = args.text
        if text == "-":
            text = sys.stdin.read()
        if not text:
            print("错误: estimate-tokens 需要 --text <样本>（或 - 读 stdin）", file=sys.stderr)
            return 2
        tokens = estimate_tokens(text)
        print(f"估算 token 数: {tokens}")
        print("提示：若实际分词与该估算偏差大，可设 compaction.estimate_scale 校准（估算值 × scale ≈ 实际）")
        return 0

    if args.command == "sessions":
        # 存储路径与 REPL 同源（config.session.store_path，缺省 ~/.langcode/state/）：
        # 自定义存储时 CLI 列表/删除与 REPL 操作同一套库
        meta_path = Path(config.session.store_path) if config.session.store_path else None
        store = SessionStore(meta_path)
        # sessions export <id 前缀> <文件>：导出会话为可移植 JSON（元数据+消息）
        if args.extra_args and args.extra_args[0] in ("export", "dump"):
            if len(args.extra_args) < 3:
                print("错误: 用法 langcode sessions export <id 前缀> <输出文件>", file=sys.stderr)
                return 2
            from langcode.session.store import export_session

            record = store.get(args.extra_args[1]) or store.find(args.extra_args[1])
            if record is None:
                print(f"未找到会话（前缀不唯一或不存在）: {args.extra_args[1]}", file=sys.stderr)
                return 2
            ok = asyncio.run(export_session(meta_path, record.id, Path(args.extra_args[2])))
            if not ok:
                print(f"导出失败: 会话 {record.id[:8]} 无检查点数据", file=sys.stderr)
                return 1
            print(f"已导出会话 {record.id[:8]}: {args.extra_args[2]}")
            return 0
        # sessions import <文件> [--id 新id]：从导出 JSON 恢复会话
        if args.extra_args and args.extra_args[0] in ("import", "restore"):
            if len(args.extra_args) < 2:
                print("错误: 用法 langcode sessions import <文件> [--id 新id]", file=sys.stderr)
                return 2
            from langcode.session.store import import_session

            rest = args.extra_args[1:]
            new_id = None
            if "--id" in rest:
                idx = rest.index("--id")
                if idx + 1 >= len(rest):
                    print("错误: --id 后需要指定新会话 id", file=sys.stderr)
                    return 2
                new_id = rest[idx + 1]
                rest = rest[:idx] + rest[idx + 2 :]
            # rest 应只剩一个位置参数（文件路径）；多余参数显式报错不静默
            if len(rest) != 1:
                print(f"错误: 用法 langcode sessions import <文件> [--id 新id]（无效参数: {', '.join(rest)}）", file=sys.stderr)
                return 2
            try:
                session_id = asyncio.run(import_session(meta_path, Path(rest[0]), new_id))
            except ValueError as exc:
                print(f"错误: {exc}", file=sys.stderr)
                return 2
            print(f"已导入会话 {session_id[:8]}")
            return 0
        # sessions rm <id 前缀>：删除会话（检查点数据 + 元数据）
        if args.extra_args and args.extra_args[0] in ("rm", "delete"):
            if len(args.extra_args) < 2:
                print("错误: 用法 langcode sessions rm <id 前缀>", file=sys.stderr)
                return 2
            target = args.extra_args[1]
            record = store.get(target) or store.find(target)
            if record is None:
                print(f"未找到会话（前缀不唯一或不存在）: {target}", file=sys.stderr)
                return 2
            from langcode.session.store import delete_thread_data

            asyncio.run(delete_thread_data(meta_path, record.id))
            store.delete(record.id)
            print(f"已删除会话 {record.id[:8]}: {record.title}")
            return 0
        sessions = store.list_sessions()
        if not sessions:
            print("（暂无会话）")
        for record in sessions:
            print(f"{record.id[:8]}  {record.updated_at}  {record.title}")
        return 0

    if args.command == "workflow":
        if not args.extra_args:
            print("错误: workflow 子命令需要 <name|path> [k=v ...]", file=sys.stderr)
            return 2
        name = args.extra_args[0]
        extra = args.extra_args[1:]
        bad = [arg for arg in extra if "=" not in arg]  # 缺 = 的参数显式报错，不再静默丢弃
        if bad:
            print(f"错误: workflow 参数需 k=v 形式，无效项: {', '.join(bad)}", file=sys.stderr)
            return 2
        inputs = dict(arg.split("=", 1) for arg in extra)
        app = REPLApp(config, working_dir=working_dir, verbose=args.verbose, headless=True)
        try:
            result = asyncio.run(app.run_workflow(name, inputs))
        except Exception as exc:  # noqa: BLE001 —— workflow 失败要给可读错误与非零退出码，不打印裸 traceback
            print(f"workflow 执行失败: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(result.final_report or "（workflow 完成，无输出）")
        return 0

    if args.prompt is not None:
        if not args.prompt:
            # -p 显式传了空串：报错而非因 falsy 静默落入交互模式（用户预期是单轮）
            print("错误: -p 的 prompt 不能为空", file=sys.stderr)
            return 2
        app = REPLApp(config, working_dir=working_dir, verbose=args.verbose, headless=True)
        if args.resume and not asyncio.run(app.resume_session(args.resume)):
            print(f"未找到会话: {args.resume}", file=sys.stderr)
            return 2
        final, error = asyncio.run(app.run_once(args.prompt))
        if final is not None:
            return 0
        # run_once 返回错误信息：输出到 stderr 并以非零退出码退出
        print(f"错误: {error}", file=sys.stderr)
        return 1

    app = REPLApp(config, working_dir=working_dir, verbose=args.verbose)
    if args.resume and not asyncio.run(app.resume_session(args.resume)):
        print(f"未找到会话: {args.resume}", file=sys.stderr)
        return 2
    return asyncio.run(app.run_interactive())


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cwd and not Path(args.cwd).is_dir():
        parser.error(f"工作目录不存在: {args.cwd}")
    try:
        return _run(args)
    except KeyboardInterrupt:  # 二次 Ctrl+C 强退（首次已被 REPL 捕获为"中断本轮"）
        print("\n已中断（Ctrl+C）")
        return 130
    except RuntimeError as exc:  # 配置类错误（缺 key 等）
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:  # 配置文件损坏
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
