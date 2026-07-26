from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

import rag_study_demo.graph as graph_module
from rag_study_demo.models import SourceChunk
from rag_study_demo.vector_store import VectorIndex


class FakeVectorStore:
    """在临时目录中模拟一次索引后的向量存储。"""

    def __init__(self, persist_directory: Path) -> None:
        self.persist_directory = persist_directory
        self.documents: list[Document] = []

    def add_documents(self, documents: list[Document]) -> None:
        self.documents.extend(documents)

    def similarity_search_with_relevance_scores(
        self,
        _question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]:
        return [(document, 0.95) for document in self.documents[:k]]


class FakeChatModel:
    """返回固定、带书内页码的离线回答。"""

    def invoke(self, _messages: object) -> AIMessage:
        return AIMessage(content="RAG 包含检索与生成两个阶段。【第 42 页】")


def test_index_once_then_graph_invoke_returns_answer_with_page_number(tmp_path: Path) -> None:
    """防止编译图无法注入离线索引和模型，导致端到端测试访问真实服务。"""
    index_directory = tmp_path / ".rag_index"
    index_directory.mkdir()
    vector_store = FakeVectorStore(index_directory)
    index = VectorIndex.from_store(vector_store)
    index.build(
        [
            SourceChunk(
                text="RAG 的推理过程分为检索阶段和生成阶段。",
                page_number=42,
                chapter_title="第二章 RAG 基础",
            )
        ]
    )

    with patch(
        "rag_study_demo.graph.Settings.from_environment",
        side_effect=AssertionError("离线端到端测试不应读取真实环境配置"),
    ):
        test_graph = graph_module.create_graph(index=index, model=FakeChatModel())
        result = test_graph.invoke({"question": "RAG 的两个推理阶段是什么？"})

    assert result["answer"] == "RAG 包含检索与生成两个阶段。【第 42 页】"
    assert result["citations"] == [42]
    assert result["retrieved_chunks"][0].chunk.page_number == 42
