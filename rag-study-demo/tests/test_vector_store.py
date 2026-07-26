from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from rag_study_demo.config import Settings
from rag_study_demo.models import SourceChunk
from rag_study_demo.vector_store import VectorIndex


def test_retrieve_uses_requested_top_k(fake_vector_store: Mock) -> None:
    index = VectorIndex.from_store(fake_vector_store)

    index.retrieve("RAG 是什么？", k=4)

    assert fake_vector_store.similarity_search_with_relevance_scores.call_args.kwargs["k"] == 4


def test_from_settings_requires_existing_index(tmp_path: Path) -> None:
    settings = Settings(
        openai_base_url="https://example.test/v1",
        openai_api_key="test-key",
        openai_model="test-chat-model",
        openai_embedding_model="test-embedding-model",
        langsmith_api_key=None,
    )

    with pytest.raises(ValueError, match="请先运行索引命令"):
        VectorIndex.from_settings(settings, tmp_path / "missing-index")


def test_retrieve_restores_source_metadata_and_relevance_score(fake_vector_store: Mock) -> None:
    document = Mock(
        page_content="检索增强生成结合检索与生成。",
        metadata={"page_number": 12, "chapter_title": "RAG 基础"},
    )
    fake_vector_store.similarity_search_with_relevance_scores.return_value = [(document, 0.92)]
    index = VectorIndex.from_store(fake_vector_store)

    results = index.retrieve("RAG 是什么？")

    assert results[0].chunk == SourceChunk(
        text="检索增强生成结合检索与生成。",
        page_number=12,
        chapter_title="RAG 基础",
    )
    assert results[0].relevance_score == 0.92


def test_build_creates_documents_without_reading_environment(
    fake_vector_store: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = VectorIndex.from_store(fake_vector_store)
    monkeypatch.setattr("rag_study_demo.config.os.getenv", Mock(side_effect=AssertionError))

    index.build([SourceChunk(text="示例内容", page_number=3, chapter_title="示例章节")])

    documents = fake_vector_store.add_documents.call_args.args[0]
    assert documents[0].page_content == "示例内容"
    assert documents[0].metadata == {"page_number": 3, "chapter_title": "示例章节"}


def test_from_settings_creates_embedding_and_chroma(tmp_path: Path) -> None:
    settings = Settings(
        openai_base_url="https://example.test/v1",
        openai_api_key="test-key",
        openai_model="test-chat-model",
        openai_embedding_model="test-embedding-model",
        langsmith_api_key=None,
    )
    index_directory = tmp_path / "index"
    index_directory.mkdir()

    with (
        patch("rag_study_demo.vector_store.OpenAIEmbeddings") as embeddings,
        patch("rag_study_demo.vector_store.Chroma") as chroma,
    ):
        index = VectorIndex.from_settings(settings, index_directory)

    assert isinstance(index, VectorIndex)
    assert embeddings.call_args.kwargs == {
        "base_url": settings.openai_base_url,
        "api_key": settings.openai_api_key,
        "model": settings.openai_embedding_model,
    }
    assert chroma.call_args.kwargs == {
        "persist_directory": str(index_directory),
        "embedding_function": embeddings.return_value,
    }
