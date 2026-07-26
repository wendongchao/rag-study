from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from rag_study_demo.config import Settings
from rag_study_demo.graph import answer_from_evidence, graph
from rag_study_demo.models import SourceChunk
from rag_study_demo.vector_store import RetrievedChunk


def test_answer_from_evidence_refuses_when_no_chunks() -> None:
    result = answer_from_evidence(question="RAG 是什么？", chunks=[], model=None)

    assert result["answer"] == "书中未找到足够依据"
    assert result["citations"] == []


def test_answer_from_evidence_refuses_when_best_score_is_too_low() -> None:
    model = Mock()
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="相关性很低的内容", page_number=8, chapter_title="示例章节"),
            relevance_score=0.24,
        )
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": "书中未找到足够依据", "citations": []}
    model.invoke.assert_not_called()


def test_answer_from_evidence_sends_only_question_and_evidence_to_model() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(content="RAG 结合检索和生成。")
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="检索阶段查找相关资料。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        ),
        RetrievedChunk(
            chunk=SourceChunk(text="生成阶段依据资料作答。", page_number=3, chapter_title="第一章"),
            relevance_score=0.25,
        ),
        RetrievedChunk(
            chunk=SourceChunk(text="回答需要标明来源。", page_number=9, chapter_title="第二章"),
            relevance_score=0.82,
        ),
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    messages = model.invoke.call_args.args[0]
    assert len(messages) == 2
    assert messages[1].content == (
        "问题：RAG 是什么？\n\n"
        "检索证据：\n"
        "[证据 1]\n页码：9\n章节：第二章\n内容：检索阶段查找相关资料。\n\n"
        "[证据 2]\n页码：3\n章节：第一章\n内容：生成阶段依据资料作答。\n\n"
        "[证据 3]\n页码：9\n章节：第二章\n内容：回答需要标明来源。"
    )
    assert result == {"answer": "书中未找到足够依据", "citations": []}


def test_answer_from_evidence_accepts_inline_citations_and_returns_only_cited_pages() -> None:
    model = Mock()
    answer = (
        "检索阶段先查找相关资料。【第 9 页】"
        "生成阶段再依据资料作答。【第 3 页】"
        "答案还需要标明来源。【第 9 页】"
    )
    model.invoke.return_value = AIMessage(content=answer)
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="检索阶段查找相关资料。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        ),
        RetrievedChunk(
            chunk=SourceChunk(text="生成阶段依据资料作答。", page_number=3, chapter_title="第一章"),
            relevance_score=0.82,
        ),
        RetrievedChunk(
            chunk=SourceChunk(text="其他未使用证据。", page_number=12, chapter_title="第三章"),
            relevance_score=0.80,
        ),
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": answer, "citations": [3, 9]}


def test_answer_from_evidence_accepts_quoted_fact_with_immediate_inline_citation() -> None:
    model = Mock()
    answer = "“检索增强生成会先检索相关资料。”【第 9 页】"
    model.invoke.return_value = AIMessage(content=answer)
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="检索阶段查找相关资料。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        )
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": answer, "citations": [9]}


def test_answer_from_evidence_refuses_citation_for_unretrieved_page() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(content="RAG 结合检索和生成。【第 99 页】")
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="检索阶段查找相关资料。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        )
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": "书中未找到足够依据", "citations": []}


def test_answer_from_evidence_refuses_when_only_one_of_two_facts_is_cited() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="RAG 会先检索相关资料。【第 9 页】然后依据资料生成回答。"
    )
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="检索阶段查找相关资料。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        )
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": "书中未找到足够依据", "citations": []}


def test_answer_from_evidence_refuses_citation_placed_before_fact() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(content="【第 9 页】RAG 会先检索相关资料。")
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="检索阶段查找相关资料。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        )
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": "书中未找到足够依据", "citations": []}


def test_answer_from_evidence_refuses_two_facts_sharing_one_trailing_citation() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="RAG 会先检索相关资料。然后依据资料生成回答。【第 9 页】"
    )
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="RAG 包含检索和生成。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        )
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": "书中未找到足够依据", "citations": []}


def test_answer_from_evidence_refuses_two_quoted_facts_sharing_one_citation() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(
        content='"检索阶段会先查找相关资料." 生成阶段再依据资料回答。【第 9 页】'
    )
    chunks = [
        RetrievedChunk(
            chunk=SourceChunk(text="RAG 包含检索和生成。", page_number=9, chapter_title="第二章"),
            relevance_score=0.87,
        )
    ]

    result = answer_from_evidence(question="RAG 是什么？", chunks=chunks, model=model)

    assert result == {"answer": "书中未找到足够依据", "citations": []}


def test_graph_retrieves_top_four_and_returns_observable_state() -> None:
    settings = Settings(
        openai_base_url="https://api.example.test/v1",
        openai_api_key="test-api-key",
        openai_model="test-chat-model",
        openai_embedding_model="test-embedding-model",
        langsmith_api_key=None,
    )
    retrieved_chunks = [
        RetrievedChunk(
            chunk=SourceChunk(
                text="RAG 在生成前检索外部知识。",
                page_number=12,
                chapter_title="第三章",
            ),
            relevance_score=0.91,
        )
    ]
    index = Mock()
    index.retrieve.return_value = retrieved_chunks
    model = Mock()
    model.invoke.return_value = AIMessage(content="RAG 在生成前检索外部知识。【第 12 页】")

    with (
        patch("rag_study_demo.graph.Settings.from_environment", return_value=settings),
        patch("rag_study_demo.graph.VectorIndex.from_settings", return_value=index),
        patch("rag_study_demo.graph.ChatOpenAI", return_value=model) as chat_openai,
    ):
        result = graph.invoke({"question": "RAG 是什么？"})

    index.retrieve.assert_called_once_with("RAG 是什么？", k=4)
    assert chat_openai.call_args.kwargs == {
        "base_url": "https://api.example.test/v1",
        "api_key": "test-api-key",
        "model": "test-chat-model",
    }
    assert result == {
        "question": "RAG 是什么？",
        "retrieved_chunks": retrieved_chunks,
        "answer": "RAG 在生成前检索外部知识。【第 12 页】",
        "citations": [12],
    }
