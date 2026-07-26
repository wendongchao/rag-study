"""可在 LangGraph Studio 中观察的 RAG 问答图。"""

import re
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from rag_study_demo.config import Settings
from rag_study_demo.prompts import REFUSAL_ANSWER, SYSTEM_PROMPT
from rag_study_demo.vector_store import RetrievedChunk, VectorIndex

_INDEX_DIRECTORY = Path(".rag_index")
_CITATION_PATTERN = re.compile(r"【第 (\d+) 页】")
_FACT_BOUNDARY_PATTERN = re.compile(
    r"""[。！？!?；;.]["'”’）】》〉」』\])]*(?=\s|$)|(?<=[。！？!?；;])|[\r\n]+"""
)


class RagState(TypedDict, total=False):
    """检索与回答节点之间传递的可观察状态。"""

    question: str
    retrieved_chunks: list[RetrievedChunk]
    answer: str
    citations: list[int]


class AnswerResult(TypedDict):
    """答案节点返回的数据。"""

    answer: str
    citations: list[int]


def _validated_cited_pages(answer: str, allowed_pages: set[int]) -> set[int] | None:
    """验证每个非空事实片段都紧跟一个来自检索结果的页码引用。"""
    cited_pages: set[int] = set()
    cursor = 0
    saw_fact = False
    previous_item_was_citation = False

    for citation_match in _CITATION_PATTERN.finditer(answer):
        text_before_citation = answer[cursor : citation_match.start()].strip()
        if text_before_citation:
            fact_segments = [
                segment.strip()
                for segment in _FACT_BOUNDARY_PATTERN.split(text_before_citation)
                if segment.strip()
            ]
            if len(fact_segments) != 1:
                return None
            saw_fact = True
            previous_item_was_citation = False
        elif not (saw_fact and previous_item_was_citation):
            return None

        page_number = int(citation_match.group(1))
        if page_number not in allowed_pages:
            return None
        cited_pages.add(page_number)
        previous_item_was_citation = True
        cursor = citation_match.end()

    if answer[cursor:].strip() or not saw_fact or not previous_item_was_citation:
        return None
    return cited_pages


def answer_from_evidence(
    question: str,
    chunks: list[RetrievedChunk],
    model: Any,
) -> AnswerResult:
    """仅依据检索文本块回答问题。"""
    if not chunks or max(chunk.relevance_score for chunk in chunks) < 0.25:
        return {"answer": REFUSAL_ANSWER, "citations": []}

    evidence = "\n\n".join(
        (
            f"[证据 {position}]\n"
            f"页码：{retrieved.chunk.page_number}\n"
            f"章节：{retrieved.chunk.chapter_title}\n"
            f"内容：{retrieved.chunk.text}"
        )
        for position, retrieved in enumerate(chunks, start=1)
    )
    response = model.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT.strip()),
            HumanMessage(content=f"问题：{question}\n\n检索证据：\n{evidence}"),
        ]
    )
    answer = str(response.content).strip()
    if not answer or answer == REFUSAL_ANSWER:
        return {"answer": REFUSAL_ANSWER, "citations": []}

    allowed_pages = {retrieved.chunk.page_number for retrieved in chunks}
    cited_pages = _validated_cited_pages(answer, allowed_pages)
    if cited_pages is None:
        return {"answer": REFUSAL_ANSWER, "citations": []}

    citations = sorted(cited_pages)
    return {"answer": answer, "citations": citations}


def retrieve_node(state: RagState) -> RagState:
    """从本地向量索引召回固定的四个相关文本块。"""
    settings = Settings.from_environment()
    index = VectorIndex.from_settings(settings, _INDEX_DIRECTORY)
    return {"retrieved_chunks": index.retrieve(state["question"], k=4)}


def answer_node(state: RagState) -> RagState:
    """用配置的聊天模型基于检索证据生成答案。"""
    settings = Settings.from_environment()
    model = ChatOpenAI(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        model=settings.openai_model,
    )
    return answer_from_evidence(
        question=state["question"],
        chunks=state["retrieved_chunks"],
        model=model,
    )


def create_graph(
    *,
    index: VectorIndex | None = None,
    model: Any | None = None,
) -> Any:
    """编译 RAG 图，并允许离线测试注入索引与聊天模型。"""

    def configured_retrieve_node(state: RagState) -> RagState:
        if index is None:
            return retrieve_node(state)
        return {"retrieved_chunks": index.retrieve(state["question"], k=4)}

    def configured_answer_node(state: RagState) -> RagState:
        if model is None:
            return answer_node(state)
        return answer_from_evidence(
            question=state["question"],
            chunks=state["retrieved_chunks"],
            model=model,
        )

    workflow = StateGraph(RagState)
    workflow.add_node("retrieve", configured_retrieve_node)
    workflow.add_node("answer", configured_answer_node)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "answer")
    workflow.add_edge("answer", END)
    return workflow.compile()


graph = create_graph()
