# RAG 学习演示

这是一个基于《大模型 RAG 实战》的可观测 RAG 学习应用。它可以把书籍 PDF
构建为本地向量索引，再基于检索证据回答问题并显示引用页码。

## 快速开始

需要 Python 3.11 或更高版本，并已安装 `uv`。从仓库根目录依次运行：

```bash
cd rag-study-demo
cp .env.example .env
uv sync --all-groups
uv run rag-study-demo index
uv run rag-study-demo ask "RAG 与微调有什么区别？"
uv run langgraph dev
```

请先按 `.env.example` 的说明填写 `.env`。默认索引上一级目录中的
`大模型RAG实战.pdf`；如需指定其他文件，运行
`uv run rag-study-demo index --pdf /你的路径/书籍.pdf`。本地索引写入
`.rag_index/`，不要将它提交到 Git。

## 使用 LangGraph Studio

运行 `uv run langgraph dev` 前，需要在 `.env` 中配置
`LANGSMITH_API_KEY`。如果 Studio 页面在浏览器中无法连接本机开发服务，请改用：

```bash
uv run langgraph dev --tunnel
```

隧道会让浏览器通过可访问的地址连接开发服务，仅应在可信环境中使用。

## 开发检查

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

不要提交 `.env`、本地向量索引、模型权重、API 密钥或大规模下载语料。
