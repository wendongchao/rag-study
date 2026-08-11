# RAG 学习项目

本仓库用于整理和实践检索增强生成（Retrieval-Augmented Generation，RAG）相关知识，包括学习资料、实验记录与可复现的示例代码。

## 当前内容

- `大模型RAG实战.pdf`：RAG 实战学习资料。
- `AGENTS.md`：仓库协作规范与建议的项目组织方式。

## 推荐目录结构

随着项目扩展，请按以下结构组织内容：

```text
src/          # 可复用的 RAG 应用代码
tests/        # 自动化测试，与 src 路径对应
assets/       # 小型示例数据和静态资源
docs/         # 学习笔记、设计说明和实验结论
experiments/  # Notebook、原型和一次性实验脚本
```

## 开始实践

1. 阅读 `大模型RAG实战.pdf`，了解 RAG 的基本流程。
2. 在 `docs/` 记录检索、切分、嵌入和生成环节的学习结论。
3. 在 `src/` 实现可复用模块，并在 `tests/` 中补充对应测试。

## Python 环境规范

本项目使用 Conda 创建和管理 Python 环境，并在激活环境后使用 `pip` 安装项目依赖：

```bash
conda create -n rag-study python=3.11
conda activate rag-study
```

请为每个 Python 项目创建独立的 Conda 环境，避免不同项目的依赖互相影响。引入代码后，使用
`pytest` 运行测试，并使用 Ruff 进行格式化与静态检查；详细约定见 `AGENTS.md`。

## 贡献

提交前请保持改动聚焦，避免上传 API 密钥、模型权重、生成的向量索引或大规模下载数据。提交和拉取请求规范请参阅 `AGENTS.md`。
