# RAG 学习演示

这是一个基于《大模型 RAG 实战》的可观测 RAG 学习应用。项目使用 `uv` 管理 Python 环境和依赖，并可通过 LangGraph Studio 调试后续构建的工作流。

## 环境准备

需要 Python 3.11 或更高版本，以及已安装的 `uv`。

```bash
uv sync --all-groups
cp .env.example .env
```

请在 `.env` 中填入自己的 API 密钥；该文件不会被 Git 跟踪。

## 常用命令

```bash
# 验证本地包可以导入
uv run python -c "import rag_study_demo"

# 运行测试
uv run pytest

# 检查代码风格与格式
uv run ruff check .
uv run ruff format --check .

# 启动 LangGraph Studio 开发服务（工作流完成后可用）
uv run langgraph dev
```

## 目录结构

```text
src/rag_study_demo/  # 应用代码
tests/               # 自动化测试
assets/              # 小型示例数据和静态资源
docs/                # 设计说明与学习笔记
```

不要提交 `.env`、本地向量索引、模型权重或大规模下载语料。
