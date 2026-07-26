from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from rag_study_demo.cli import build_parser
from rag_study_demo.models import SourceChunk
from rag_study_demo.vector_store import RetrievedChunk


def test_index_command_uses_default_book_path() -> None:
    args = build_parser().parse_args(["index"])

    assert args.pdf.name == "大模型RAG实战.pdf"


def test_index_command_builds_index_and_reports_result(tmp_path: Path, monkeypatch, capsys) -> None:
    from rag_study_demo.cli import main

    monkeypatch.chdir(tmp_path)
    pdf_path = tmp_path / "示例.pdf"
    chunks = [
        SourceChunk(text="第一段", page_number=1, chapter_title="第一章"),
        SourceChunk(text="第二段", page_number=2, chapter_title="第一章"),
    ]
    index = Mock()
    settings = object()

    with (
        patch("rag_study_demo.cli.Settings.from_environment", return_value=settings),
        patch("rag_study_demo.cli.load_pdf_chunks", return_value=chunks) as load_chunks,
        patch("rag_study_demo.cli.VectorIndex.for_build", return_value=index) as open_index,
    ):
        exit_code = main(["index", "--pdf", str(pdf_path)])

    output = capsys.readouterr().out
    assert exit_code == 0
    load_chunks.assert_called_once_with(pdf_path)
    open_index.assert_called_once_with(settings, tmp_path / ".rag_index")
    assert "已索引 2 个文本块" in output
    assert f"索引目录：{tmp_path / '.rag_index'}" in output
    assert (tmp_path / ".rag_index").is_dir()
    index.build.assert_called_once_with(chunks)


def test_ask_command_prints_answer_citations_and_evidence(capsys) -> None:
    from rag_study_demo.cli import main

    retrieved = RetrievedChunk(
        chunk=SourceChunk(
            text="RAG 先检索资料，再依据资料生成回答。",
            page_number=12,
            chapter_title="第三章",
        ),
        relevance_score=0.91,
    )
    result = {
        "question": "RAG 是什么？",
        "answer": "RAG 结合检索与生成。【第 12 页】",
        "citations": [12],
        "retrieved_chunks": [retrieved],
    }

    with patch("rag_study_demo.cli.graph.invoke", return_value=result):
        exit_code = main(["ask", "RAG 是什么？"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert output == (
        "答案\n"
        "RAG 结合检索与生成。【第 12 页】\n\n"
        "引用页码\n"
        "第 12 页\n\n"
        "检索证据\n"
        "[1] 第 12 页｜第三章\n"
        "RAG 先检索资料，再依据资料生成回答。\n"
    )


def test_command_returns_nonzero_and_prints_chinese_error(capsys) -> None:
    from rag_study_demo.cli import main

    with patch("rag_study_demo.cli.graph.invoke", side_effect=RuntimeError("模拟失败")):
        exit_code = main(["ask", "RAG 是什么？"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err == "执行失败：模拟失败\n"


def test_invalid_command_prints_chinese_argument_error(capsys) -> None:
    from rag_study_demo.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(["unknown"])

    captured = capsys.readouterr()
    assert exit_info.value.code == 2
    assert captured.err.startswith("用法：")
    assert captured.err.endswith("参数错误，请运行 --help 查看正确用法。\n")
