"""CLI 入口：REPL、无交互模式与子命令。

当前为脚手架阶段的最小入口，后续功能提交逐步扩展。
"""

import argparse
import sys

from langcode import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langcode",
        description="LangGraph 版生产级 Agent CLI（参照 ZCode 架构）",
    )
    parser.add_argument("-V", "--version", action="version", version=f"langcode {__version__}")
    parser.add_argument(
        "-p",
        "--print",
        dest="prompt",
        metavar="PROMPT",
        help="无交互模式：执行单个 prompt 后退出",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.prompt:
        # 无交互模式在后续功能提交中接入 agent。
        print(f"langcode {__version__}：-p 模式尚未接入 agent（脚手架阶段）")
        return 0
    if not sys.stdin.isatty():
        parser.print_help()
        return 0
    print(f"langcode {__version__}：REPL 将在后续功能提交中提供")
    return 0


if __name__ == "__main__":
    sys.exit(main())
