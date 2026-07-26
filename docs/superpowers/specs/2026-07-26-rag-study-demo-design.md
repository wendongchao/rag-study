# rag-study-demo Design

## Goal

Build a small, observable RAG application around `大模型RAG实战.pdf` so the learner can understand the RAG pipeline and use LangGraph Studio to inspect its retrieval and answer-generation steps.

## Scope

The application lives in `rag-study-demo/` at the repository root. It indexes only the supplied PDF. It provides a command-line question interface and a LangGraph graph for Studio inspection. It does not include a web UI, document uploads, accounts, multi-document management, hybrid search, reranking, or a hosted deployment.

## Architecture

The application separates offline indexing from online question answering.

1. The indexer extracts PDF text, preserves source page numbers and chapter titles, splits text on paragraph boundaries into chunks of about 800 Chinese characters with 120 characters of overlap, and embeds the chunks using `text-embedding-3-small`.
2. Chroma persists the local vector index. Generated index data is local-only and must not be committed.
3. The LangGraph question flow has a `retrieve` node followed by an `answer` node. `retrieve` returns the top four similar chunks. `answer` uses `gpt-4o` and receives only the question plus retrieved evidence and metadata.
4. The command-line interface prints the answer, source page citations, and retrieved evidence. LangGraph Studio loads the same graph for node-level debugging.

The companion architecture diagram is `docs/rag-study-demo-architecture.html`.

## Configuration and Safety

Runtime configuration uses a local `.env` file that is never committed. The application reads these variables:

- `OPENAI_BASE_URL=https://api.gptsapi.net`
- `OPENAI_API_KEY`
- `OPENAI_MODEL=gpt-4o`
- `OPENAI_EMBEDDING_MODEL=text-embedding-3-small`

`.env.example` contains only variable names and non-secret example values. No API key may appear in source code, documentation, tests, logs, or commits.

## Grounding Rules

Every answer must include page citations from the retrieved chunks. If the top-four chunks do not contain enough evidence, the system must respond with `书中未找到足够依据` and must not use general model knowledge to fill gaps.

## Error Handling

The CLI must explain and stop for these cases: absent required environment variables, missing PDF, empty PDF extraction, missing vector index, and provider API failure. It must never silently fall back to unguided model generation.

## Testing

Tests use pytest and mock all provider calls. They cover paragraph chunking and metadata preservation, retrieval result forwarding to the answer node, the insufficient-evidence response, citation rendering, and configuration validation. Ruff provides formatting and lint checks.

## Learning Completion Criteria

Over seven days at 60-90 minutes per day, the learner completes three outcomes:

1. Explain the full RAG pipeline in their own words.
2. Describe the role and sequence of the book's eight chapters.
3. Answer ten book-grounded questions through the application, each with correct page citations.
