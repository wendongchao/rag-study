from itertools import pairwise
from pathlib import Path

import pytest

from rag_study_demo.document import chunk_page_text, load_pdf_chunks


def test_chunk_page_text_preserves_page_and_chapter() -> None:
    chunks = chunk_page_text(
        text="第一章 RAG 基础\n\n" + "内容。" * 500,
        page_number=12,
        chapter_title="第一章 RAG 基础",
        chunk_size=80,
        overlap=20,
    )

    assert len(chunks) > 1
    assert {chunk.page_number for chunk in chunks} == {12}
    assert {chunk.chapter_title for chunk in chunks} == {"第一章 RAG 基础"}
    assert all(chunk.text for chunk in chunks)


def test_chunk_page_text_uses_configured_overlap_for_split_paragraph() -> None:
    chunks = chunk_page_text(
        text="abcdefghijklmnopqrstuvwxyz",
        page_number=1,
        chapter_title="未识别章节",
        chunk_size=10,
        overlap=3,
    )

    assert [chunk.text for chunk in chunks] == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]
    assert all(left.text[-3:] == right.text[:3] for left, right in pairwise(chunks))


def test_load_pdf_chunks_rejects_missing_pdf() -> None:
    with pytest.raises(FileNotFoundError, match="PDF 文件不存在"):
        load_pdf_chunks(Path("不存在.pdf"))


def test_load_pdf_chunks_skips_empty_pages_and_keeps_pages_separate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class FakePage:
        def __init__(self, text: str | None) -> None:
            self.text = text

        def extract_text(self) -> str | None:
            return self.text

    class FakeReader:
        def __init__(self, _: Path) -> None:
            self.pages = [
                FakePage("第一章 RAG 基础\n\n第一页内容"),
                FakePage("  \n\t"),
                FakePage("第二页内容"),
            ]

    pdf_path = tmp_path / "示例.pdf"
    pdf_path.touch()
    monkeypatch.setattr("rag_study_demo.document.PdfReader", FakeReader)

    chunks = load_pdf_chunks(pdf_path, chunk_size=80, overlap=20)

    assert [(chunk.text, chunk.page_number, chunk.chapter_title) for chunk in chunks] == [
        ("第一章 RAG 基础\n\n第一页内容", 1, "第一章 RAG 基础"),
        ("第二页内容", 3, "未识别章节"),
    ]
