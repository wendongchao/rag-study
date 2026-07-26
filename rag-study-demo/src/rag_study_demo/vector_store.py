"""本地 Chroma 向量索引的构建与检索适配器。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from rag_study_demo.config import Settings
from rag_study_demo.models import SourceChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """包含检索相关度的来源文本块。"""

    chunk: SourceChunk
    relevance_score: float


class VectorIndex:
    """封装可替换的向量存储实现。"""

    def __init__(self, store: Any) -> None:
        self._store = store

    @classmethod
    def from_store(cls, store: Any) -> Self:
        """从已构造的向量存储创建索引，便于测试或替换实现。"""
        return cls(store)

    @classmethod
    def from_settings(cls, settings: Settings, persist_directory: Path) -> Self:
        """根据配置打开已有的本地 Chroma 索引。"""
        if not persist_directory.exists():
            raise ValueError("请先运行索引命令")

        embeddings = OpenAIEmbeddings(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
        )
        store = Chroma(
            persist_directory=str(persist_directory),
            embedding_function=embeddings,
        )
        return cls(store)

    def build(self, chunks: list[SourceChunk]) -> None:
        """把文本块及其来源元数据写入本地索引。"""
        documents = [
            Document(
                page_content=chunk.text,
                metadata={
                    "page_number": chunk.page_number,
                    "chapter_title": chunk.chapter_title,
                },
            )
            for chunk in chunks
        ]
        if documents:
            self._store.add_documents(documents)

    def retrieve(self, question: str, k: int = 4) -> list[RetrievedChunk]:
        """检索与问题最相关的文本块。"""
        matches = self._store.similarity_search_with_relevance_scores(question, k=k)
        return [
            RetrievedChunk(
                chunk=SourceChunk(
                    text=document.page_content,
                    page_number=document.metadata["page_number"],
                    chapter_title=document.metadata["chapter_title"],
                ),
                relevance_score=float(score),
            )
            for document, score in matches
        ]
