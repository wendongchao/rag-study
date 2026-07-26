"""PDF 文本读取、章节识别与切块。"""

import re
from pathlib import Path

from pypdf import PdfReader

from rag_study_demo.models import SourceChunk

_CHAPTER_PATTERN = re.compile(r"^\s*(第[^\n]*?章[^\n]*)\s*$", re.MULTILINE)
_DEFAULT_CHAPTER_TITLE = "未识别章节"


def chunk_page_text(
    text: str,
    page_number: int,
    chapter_title: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[SourceChunk]:
    """按空行边界优先把单页文本切成携带来源信息的文本块。"""
    _validate_chunk_options(chunk_size, overlap)
    normalized_text = text.strip()
    if not normalized_text:
        return []

    chunk_texts = _split_text_at_paragraph_boundaries(normalized_text, chunk_size, overlap)
    return [
        SourceChunk(text=chunk_text, page_number=page_number, chapter_title=chapter_title)
        for chunk_text in chunk_texts
    ]


def load_pdf_chunks(
    pdf_path: Path,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[SourceChunk]:
    """从 PDF 的每一页读取文本并生成不跨页的来源文本块。"""
    _validate_chunk_options(chunk_size, overlap)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF 文件不存在：{pdf_path}")

    try:
        reader = PdfReader(pdf_path)
    except Exception as error:
        raise ValueError(f"无法读取 PDF 文件：{pdf_path}") from error

    chunks: list[SourceChunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        chunks.extend(
            chunk_page_text(
                text=text,
                page_number=page_number,
                chapter_title=_find_chapter_title(text),
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    return chunks


def _find_chapter_title(text: str) -> str:
    match = _CHAPTER_PATTERN.search(text)
    return match.group(1).strip() if match else _DEFAULT_CHAPTER_TITLE


def _split_text_at_paragraph_boundaries(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        target_end = min(start + chunk_size, text_length)
        end = _find_paragraph_boundary(text, start, target_end, overlap)
        if end == start:
            end = target_end
        chunks.append(text[start:end])
        if end == text_length:
            break
        start = end - overlap

    return chunks


def _find_paragraph_boundary(text: str, start: int, target_end: int, overlap: int) -> int:
    boundaries = list(re.finditer(r"\n\s*\n+", text[start:target_end]))
    for boundary in reversed(boundaries):
        end = start + boundary.end()
        if end - start > overlap:
            return end
    return start


def _validate_chunk_options(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("切块长度必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("重叠长度必须大于等于 0 且小于切块长度")
