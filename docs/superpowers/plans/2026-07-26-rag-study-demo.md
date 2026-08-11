# rag-study-demo 实现计划

> **供自动化执行者使用：** 必须使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans` 逐任务执行。步骤使用复选框追踪。

**目标：** 在 `rag-study-demo/` 中构建一个可通过命令行提问、可在 LangGraph Studio 中观察的单 PDF RAG 学习应用。

**架构：** 离线命令从仓库根目录的 `大模型RAG实战.pdf` 提取文本、保留页码和章节元数据、切块并持久化到本地 Chroma。在线 LangGraph 依次执行 `retrieve` 和 `answer`：前者召回四个文本块，后者仅依赖这些证据回答并输出页码引用；证据不足时直接拒答。

**技术栈：** Python 3.11、Conda、pip、LangGraph、LangGraph CLI、LangChain OpenAI、LangChain Chroma、Chroma、pypdf、python-dotenv、pytest、Ruff。

## 全局约束

- 所有面向人的说明、命令行输出、错误提示和文档使用中文；代码标识符、文件名、环境变量、模型名与 API 字段保持英文。
- 应用目录固定为 `rag-study-demo/`，Python 包名固定为 `rag_study_demo`。
- 真实密钥仅存在于 `rag-study-demo/.env`；不得提交 `.env`、Chroma 索引或任何密钥。
- 生成模型固定通过 `OPENAI_MODEL` 配置，默认示例为 `gpt-4o`；嵌入模型固定通过 `OPENAI_EMBEDDING_MODEL` 配置，默认示例为 `text-embedding-3-small`。
- 召回固定为 Top-4；每个正常答案必须带来源页码；缺少可靠证据时固定输出 `书中未找到足够依据`。
- 外部模型和向量服务在测试中必须 Mock；测试不能读取真实密钥或发起网络请求。

---

## 目标文件结构

```text
rag-study-demo/
├── .env.example
├── .gitignore
├── README.md
├── langgraph.json
├── pyproject.toml
├── src/rag_study_demo/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── document.py
│   ├── graph.py
│   ├── models.py
│   ├── prompts.py
│   └── vector_store.py
└── tests/
    ├── conftest.py
    ├── test_cli.py
    ├── test_config.py
    ├── test_document.py
    ├── test_graph.py
    └── test_vector_store.py
```

### Task 1：初始化可复现的 Python 应用

**文件：**
- 新建：`rag-study-demo/pyproject.toml`
- 新建：`rag-study-demo/.gitignore`
- 新建：`rag-study-demo/.env.example`
- 新建：`rag-study-demo/langgraph.json`
- 新建：`rag-study-demo/src/rag_study_demo/__init__.py`
- 新建：`rag-study-demo/README.md`

**接口：**
- 依赖：无。
- 产出：可在激活的 Conda 环境中运行的 Python 项目骨架，并预先提供供 Task 5 图实现使用的 `langgraph.json` 配置；`langgraph dev` 的图加载在 Task 5 创建真实图后验证。

- [ ] **步骤 1：创建项目目录和 Python 项目元数据**

在 `rag-study-demo/pyproject.toml` 声明 Python 版本、运行依赖和开发依赖：

```toml
[project]
name = "rag-study-demo"
version = "0.1.0"
description = "基于《大模型 RAG 实战》的可观测 RAG 学习应用"
requires-python = ">=3.11"
dependencies = [
  "chromadb>=1.0",
  "langchain-chroma>=0.2",
  "langchain-openai>=0.3",
  "langgraph>=0.3",
  "langgraph-cli[inmem]>=0.2",
  "pypdf>=5.0",
  "python-dotenv>=1.0",
]

[dependency-groups]
dev = ["pytest>=8.0", "ruff>=0.9"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"
```

- [ ] **步骤 2：创建安全配置与 Studio 配置文件**

写入 `.env.example`，不填写实际密钥：

```dotenv
OPENAI_BASE_URL=https://api.gptsapi.net
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
LANGSMITH_API_KEY=
LANGSMITH_TRACING=true
```

写入 `.gitignore`：

```gitignore
.env
.rag_index/
__pycache__/
.pytest_cache/
.ruff_cache/
```

写入 `langgraph.json`：

```json
{
  "dependencies": ["."],
  "graphs": {
    "rag_study": "./src/rag_study_demo/graph.py:graph"
  },
  "env": ".env"
}
```

- [ ] **步骤 3：创建 Conda 环境并安装依赖**

运行：`conda create -n rag-study-demo python=3.11`，随后执行 `conda activate rag-study-demo`。

在已激活的环境中运行：`pip install -e .`，然后执行 `pip install pytest ruff`。

预期：项目及开发检查依赖安装在独立的 Conda 环境中。

- [ ] **步骤 4：验证空项目工具链**

运行：`python -c "import rag_study_demo"`

预期：退出码为 0，说明 Conda 环境中的本地包可被导入。

运行：`python -m ruff check . && python -m ruff format --check .`

预期：退出码为 0。

- [ ] **步骤 5：提交项目骨架**

```bash
git add rag-study-demo
git commit -m "feat: scaffold RAG study demo"
```

### Task 2：实现并测试运行时配置

**文件：**
- 新建：`rag-study-demo/src/rag_study_demo/config.py`
- 新建：`rag-study-demo/tests/test_config.py`

**接口：**
- 消费：`.env` 与 `os.environ`。
- 产出：`Settings` 数据类以及 `Settings.from_environment() -> Settings`。

- [ ] **步骤 1：编写配置校验失败测试**

```python
import pytest

from rag_study_demo.config import Settings


def test_from_environment_rejects_missing_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings.from_environment()
```

- [ ] **步骤 2：运行测试确认失败**

运行：`python -m pytest tests/test_config.py::test_from_environment_rejects_missing_openai_api_key -v`

预期：失败，提示 `rag_study_demo.config` 或 `Settings` 尚不存在。

- [ ] **步骤 3：实现最小配置对象**

```python
from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_base_url: str
    openai_api_key: str
    openai_model: str
    openai_embedding_model: str
    langsmith_api_key: str | None

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv()
        required = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL")
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise ValueError(f"缺少必需环境变量：{', '.join(missing)}")
        return cls(
            openai_base_url=os.environ["OPENAI_BASE_URL"],
            openai_api_key=os.environ["OPENAI_API_KEY"],
            openai_model=os.environ["OPENAI_MODEL"],
            openai_embedding_model=os.environ["OPENAI_EMBEDDING_MODEL"],
            langsmith_api_key=os.getenv("LANGSMITH_API_KEY"),
        )
```

- [ ] **步骤 4：补齐默认配置与成功路径测试**

测试必须验证：完整环境变量能生成 `Settings`；`LANGSMITH_API_KEY` 缺失不阻止命令行 RAG 运行；错误消息为中文且列出所有缺失变量。

- [ ] **步骤 5：运行本任务检查**

运行：`python -m pytest tests/test_config.py -v && python -m ruff check src tests && python -m ruff format --check src tests`

预期：全部通过。

- [ ] **步骤 6：提交配置实现**

```bash
git add rag-study-demo/src/rag_study_demo/config.py rag-study-demo/tests/test_config.py
git commit -m "feat: validate RAG runtime settings"
```

### Task 3：实现带页码和章节元数据的 PDF 切块

**文件：**
- 新建：`rag-study-demo/src/rag_study_demo/models.py`
- 新建：`rag-study-demo/src/rag_study_demo/document.py`
- 新建：`rag-study-demo/tests/test_document.py`

**接口：**
- 消费：`Path` 指向的 PDF。
- 产出：`SourceChunk` 和 `load_pdf_chunks(pdf_path: Path, chunk_size: int = 800, overlap: int = 120) -> list[SourceChunk]`。

- [ ] **步骤 1：编写元数据保留测试**

```python
from pathlib import Path

from rag_study_demo.document import chunk_page_text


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
```

- [ ] **步骤 2：运行测试确认失败**

运行：`python -m pytest tests/test_document.py::test_chunk_page_text_preserves_page_and_chapter -v`

预期：失败，提示目标模块或函数不存在。

- [ ] **步骤 3：定义数据模型和切块函数**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceChunk:
    text: str
    page_number: int
    chapter_title: str
```

`chunk_page_text` 必须优先以空行分段；段落超过限制时再按字符切分；相邻块保留 120 个字符重叠。章节标题从首个符合 `第...章` 的行识别；未识别时使用 `未识别章节`。

- [ ] **步骤 4：实现 PDF 读取和边界测试**

`load_pdf_chunks` 使用 `pypdf.PdfReader`，页码从 1 开始。新增测试覆盖：不存在的 PDF 抛出中文错误、空页被跳过、重叠长度正确、跨页文本不合并。

- [ ] **步骤 5：运行本任务检查**

运行：`python -m pytest tests/test_document.py -v && python -m ruff check src tests && python -m ruff format --check src tests`

预期：全部通过。

- [ ] **步骤 6：提交文档处理模块**

```bash
git add rag-study-demo/src/rag_study_demo/models.py rag-study-demo/src/rag_study_demo/document.py rag-study-demo/tests/test_document.py
git commit -m "feat: extract PDF chunks with source metadata"
```

### Task 4：实现本地 Chroma 索引和检索适配器

**文件：**
- 新建：`rag-study-demo/src/rag_study_demo/vector_store.py`
- 新建：`rag-study-demo/tests/conftest.py`
- 新建：`rag-study-demo/tests/test_vector_store.py`

**接口：**
- 消费：`Settings`、`SourceChunk`、本地索引目录。
- 产出：`VectorIndex.build(chunks: list[SourceChunk]) -> None` 和 `VectorIndex.retrieve(question: str, k: int = 4) -> list[RetrievedChunk]`。

- [ ] **步骤 1：编写 Top-4 参数测试**

先在 `tests/conftest.py` 定义共享的 Mock：

```python
from unittest.mock import Mock

import pytest


@pytest.fixture
def fake_vector_store() -> Mock:
    store = Mock()
    store.similarity_search_with_relevance_scores.return_value = []
    return store
```

再写入测试：

```python
from rag_study_demo.vector_store import VectorIndex


def test_retrieve_uses_requested_top_k(fake_vector_store) -> None:
    index = VectorIndex.from_store(fake_vector_store)

    index.retrieve("RAG 是什么？", k=4)

    assert fake_vector_store.similarity_search_with_relevance_scores.call_args.kwargs["k"] == 4
```

- [ ] **步骤 2：运行测试确认失败**

运行：`python -m pytest tests/test_vector_store.py::test_retrieve_uses_requested_top_k -v`

预期：失败，提示 `VectorIndex` 不存在。

- [ ] **步骤 3：实现可替换的向量索引适配器**

`VectorIndex.from_settings(settings, persist_directory)` 必须创建 `OpenAIEmbeddings` 和 `Chroma`，并将 Base URL、API Key 与嵌入模型传入构造器。`build` 必须把 `SourceChunk.text` 作为文档内容，并把 `page_number`、`chapter_title` 写入 metadata。`retrieve` 必须调用 `similarity_search_with_relevance_scores(question, k=k)` 并把结果转成：

```python
@dataclass(frozen=True)
class RetrievedChunk:
    chunk: SourceChunk
    relevance_score: float
```

- [ ] **步骤 4：补齐无索引与元数据映射测试**

测试必须验证：没有持久化索引时抛出 `请先运行索引命令`；检索结果能恢复页码、章节标题和相关度；`build` 不直接读取环境变量。

- [ ] **步骤 5：运行本任务检查**

运行：`python -m pytest tests/test_vector_store.py -v && python -m ruff check src tests && python -m ruff format --check src tests`

预期：全部通过。

- [ ] **步骤 6：提交向量索引模块**

```bash
git add rag-study-demo/src/rag_study_demo/vector_store.py rag-study-demo/tests/conftest.py rag-study-demo/tests/test_vector_store.py
git commit -m "feat: add local Chroma retrieval"
```

### Task 5：实现可观测且基于证据的 LangGraph

**文件：**
- 新建：`rag-study-demo/src/rag_study_demo/prompts.py`
- 新建：`rag-study-demo/src/rag_study_demo/graph.py`
- 新建：`rag-study-demo/tests/test_graph.py`

**接口：**
- 消费：`VectorIndex.retrieve`、`Settings`、`ChatOpenAI`。
- 产出：编译后的 `graph`，输入状态为 `{"question": str}`，输出状态含 `answer`、`citations` 与 `retrieved_chunks`。

- [ ] **步骤 1：编写证据不足测试**

```python
from rag_study_demo.graph import answer_from_evidence


def test_answer_from_evidence_refuses_when_no_chunks() -> None:
    result = answer_from_evidence(question="RAG 是什么？", chunks=[], model=None)

    assert result["answer"] == "书中未找到足够依据"
    assert result["citations"] == []
```

- [ ] **步骤 2：运行测试确认失败**

运行：`python -m pytest tests/test_graph.py::test_answer_from_evidence_refuses_when_no_chunks -v`

预期：失败，提示 `answer_from_evidence` 不存在。

- [ ] **步骤 3：实现提示词和答案节点**

`prompts.py` 的系统提示必须使用中文，明确要求只采用证据回答，无法由证据支持时输出固定拒答文本，并在每条事实后以 `【第 N 页】` 形式标注来源。

`answer_from_evidence(question, chunks, model)` 必须在空结果或最高相关度低于 `0.25` 时直接返回固定拒答；否则调用模型并生成去重、升序排列的页码列表。模型实例必须由依赖注入传入，便于 Mock。

- [ ] **步骤 4：组装 LangGraph 并补齐测试**

使用 `TypedDict` 定义状态，使用 `StateGraph`、`START`、`END` 连接 `retrieve` 到 `answer`：

```python
workflow = StateGraph(RagState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("answer", answer_node)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "answer")
workflow.add_edge("answer", END)
graph = workflow.compile()
```

测试必须 Mock 检索器与 `ChatOpenAI`，并验证：检索节点固定请求 `k=4`；模型只收到问题和检索证据；正常结果包含 `【第 N 页】`；图可由 `graph.invoke({"question": "RAG 是什么？"})` 运行。

- [ ] **步骤 5：运行本任务检查**

运行：`python -m pytest tests/test_graph.py -v && python -m ruff check src tests && python -m ruff format --check src tests`

预期：全部通过。

- [ ] **步骤 6：提交 LangGraph 实现**

```bash
git add rag-study-demo/src/rag_study_demo/prompts.py rag-study-demo/src/rag_study_demo/graph.py rag-study-demo/tests/test_graph.py
git commit -m "feat: add grounded RAG graph"
```

### Task 6：实现命令行入口和中文使用说明

**文件：**
- 新建：`rag-study-demo/src/rag_study_demo/cli.py`
- 新建：`rag-study-demo/tests/test_cli.py`
- 修改：`rag-study-demo/pyproject.toml`
- 修改：`rag-study-demo/README.md`

**接口：**
- 消费：`Settings.from_environment`、`load_pdf_chunks`、`VectorIndex` 与 `graph.invoke`。
- 产出：`rag-study-demo index` 和 `rag-study-demo ask "问题"` 两个命令。

- [ ] **步骤 1：编写索引命令参数测试**

```python
from rag_study_demo.cli import build_parser


def test_index_command_uses_default_book_path() -> None:
    args = build_parser().parse_args(["index"])

    assert args.pdf.name == "大模型RAG实战.pdf"
```

- [ ] **步骤 2：运行测试确认失败**

运行：`python -m pytest tests/test_cli.py::test_index_command_uses_default_book_path -v`

预期：失败，提示 `cli` 或 `build_parser` 不存在。

- [ ] **步骤 3：实现两个命令和控制台脚本**

在 `pyproject.toml` 增加：

```toml
[project.scripts]
rag-study-demo = "rag_study_demo.cli:main"
```

`index` 默认读取 `../大模型RAG实战.pdf`，允许 `--pdf PATH` 覆盖；成功时输出文本块数量和索引目录。`ask` 接收一个必填问题，打印“答案”“引用页码”“检索证据”三段内容。所有异常捕获后以中文输出并返回非零退出码。

- [ ] **步骤 4：编写中文 README**

README 必须提供以下可复制命令：

```bash
cd rag-study-demo
conda create -n rag-study-demo python=3.11
conda activate rag-study-demo
cp .env.example .env
pip install -e .
pip install pytest ruff
rag-study-demo index
rag-study-demo ask "RAG 与微调有什么区别？"
langgraph dev
```

说明 Studio 需要 `LANGSMITH_API_KEY`，并解释浏览器无法连接本机服务时使用 `langgraph dev --tunnel`。

- [ ] **步骤 5：运行本任务检查**

运行：`python -m pytest tests/test_cli.py -v && python -m ruff check src tests && python -m ruff format --check src tests`

预期：全部通过。

- [ ] **步骤 6：提交 CLI 与使用说明**

```bash
git add rag-study-demo/pyproject.toml rag-study-demo/src/rag_study_demo/cli.py rag-study-demo/tests/test_cli.py rag-study-demo/README.md
git commit -m "feat: add RAG study commands"
```

### Task 7：端到端验证与学习验收资料

**文件：**
- 新建：`rag-study-demo/tests/test_end_to_end.py`
- 修改：`rag-study-demo/README.md`

**接口：**
- 消费：已构建的 CLI、图和本地索引。
- 产出：可重复的本地验证清单以及十道书内问题。

- [ ] **步骤 1：编写离线端到端测试**

使用临时目录、虚假向量索引和虚假聊天模型，验证一次索引后可从 `graph.invoke` 获得带页码的回答。测试不得使用真实 PDF、真实密钥或网络。

- [ ] **步骤 2：运行测试确认失败并完成最小接线**

运行：`python -m pytest tests/test_end_to_end.py -v`

预期：先因集成接口不完整失败；补齐依赖注入或路径参数后通过。

- [ ] **步骤 3：在 README 增加人工验收清单**

列出十个书内问题，至少包括 RAG 定义、RAG 与微调、文本切块、稠密与稀疏检索、重排序、向量数据库、提示词、评估、LangChain 实战和复杂问题处理。每题记录“答案是否基于书内证据”和“页码是否正确”。

- [ ] **步骤 4：执行完整质量检查**

运行：

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

预期：全部通过。

- [ ] **步骤 5：执行真实环境的手动冒烟验证**

在用户已经填好 `.env` 后运行：

```bash
rag-study-demo index
rag-study-demo ask "RAG 的两个推理阶段是什么？"
langgraph dev
```

预期：索引成功；回答包含书内页码；Studio 能显示 `retrieve → answer`。若浏览器无法访问本机服务，改运行 `langgraph dev --tunnel`，再由用户在 Studio 中手动批准隧道地址。

- [ ] **步骤 6：提交验证资料**

```bash
git add rag-study-demo/tests/test_end_to_end.py rag-study-demo/README.md
git commit -m "test: add RAG demo acceptance coverage"
```

## 计划自检

- 设计覆盖：七项任务分别覆盖项目结构、配置安全、PDF 切块、向量检索、图工作流、命令行与 Studio、自动化和人工验收。
- 无占位符：已定义所有待创建文件、核心接口、测试名称、命令与预期结果。
- 类型一致性：`Settings` 提供模型配置；`SourceChunk` 被索引与图共享；`RetrievedChunk` 由检索器输出并由答案节点消费；`graph` 是 `langgraph.json` 暴露的编译图。
