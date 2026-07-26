"""RAG 学习应用的命令行入口。"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_study_demo.config import Settings
from rag_study_demo.document import load_pdf_chunks
from rag_study_demo.graph import graph
from rag_study_demo.vector_store import VectorIndex

_DEFAULT_PDF_PATH = Path("../大模型RAG实战.pdf")
_INDEX_DIRECTORY = Path(".rag_index")


class _ChineseArgumentParser(argparse.ArgumentParser):
    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "用法：", 1)

    def format_help(self) -> str:
        return (
            super()
            .format_help()
            .replace("usage:", "用法：", 1)
            .replace("positional arguments:", "位置参数：")
            .replace("options:", "选项：")
        )

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, "参数错误，请运行 --help 查看正确用法。\n")


def _add_help_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-h", "--help", action="help", help="显示帮助信息并退出")


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = _ChineseArgumentParser(
        prog="rag-study-demo",
        description="基于书籍内容构建索引并回答问题",
        add_help=False,
    )
    _add_help_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser(
        "index",
        help="构建本地向量索引",
        add_help=False,
    )
    _add_help_argument(index_parser)
    index_parser.add_argument(
        "--pdf",
        type=Path,
        default=_DEFAULT_PDF_PATH,
        help="要读取的 PDF 文件路径",
    )

    ask_parser = subparsers.add_parser("ask", help="向本地索引提问", add_help=False)
    _add_help_argument(ask_parser)
    ask_parser.add_argument("question", help="要询问的问题")
    return parser


def _run_index(pdf_path: Path) -> int:
    settings = Settings.from_environment()
    chunks = load_pdf_chunks(pdf_path)
    index_directory = _INDEX_DIRECTORY.resolve()
    index_directory.mkdir(parents=True, exist_ok=True)
    index = VectorIndex.from_settings(settings, index_directory)
    index.build(chunks)
    print(f"已索引 {len(chunks)} 个文本块")
    print(f"索引目录：{index_directory}")
    return 0


def _run_ask(question: str) -> int:
    result = graph.invoke({"question": question})
    citations = "、".join(f"第 {page_number} 页" for page_number in result["citations"])
    print("答案")
    print(result["answer"])
    print("\n引用页码")
    print(citations or "无")
    print("\n检索证据")
    retrieved_chunks = result["retrieved_chunks"]
    if not retrieved_chunks:
        print("无")
    for position, retrieved in enumerate(retrieved_chunks, start=1):
        chunk = retrieved.chunk
        print(f"[{position}] 第 {chunk.page_number} 页｜{chunk.chapter_title}")
        print(chunk.text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """解析参数并执行所选命令。"""
    try:
        args = build_parser().parse_args(argv)
        if args.command == "index":
            return _run_index(args.pdf)
        if args.command == "ask":
            return _run_ask(args.question)
    except Exception as error:  # noqa: BLE001  命令行边界需要统一报告所有运行时错误
        print(f"执行失败：{error}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
