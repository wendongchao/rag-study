# RAG 学习演示

这是一个基于《大模型 RAG 实战》的可观测 RAG 学习应用。它可以把书籍 PDF
构建为本地向量索引，再基于检索证据回答问题并显示引用页码。

## 快速开始

需要 Conda。请为本项目创建并激活独立的 Python 3.11 环境；随后使用 `pip` 安装项目依赖。
从仓库根目录依次运行：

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

请先按 `.env.example` 的说明填写 `.env`。默认索引上一级目录中的
`大模型RAG实战.pdf`；如需指定其他文件，运行
`rag-study-demo index --pdf /你的路径/书籍.pdf`。本地索引写入
`.rag_index/`，不要将它提交到 Git。

## 使用 LangGraph Studio

运行 `langgraph dev` 前，需要在 `.env` 中配置
`LANGSMITH_API_KEY`。如果 Studio 页面在浏览器中无法连接本机开发服务，请改用：

```bash
langgraph dev --tunnel
```

隧道会让浏览器通过可访问的地址连接开发服务，仅应在可信环境中使用。

## 人工学习验收

先完成一次索引，再逐题运行 `rag-study-demo ask "问题"`。核对回答内容确实来自
“检索证据”，并回到书中检查引用页码；完成后在表格中勾选两项结果。若书中证据不足，
应用应明确回答“书中未找到足够依据”，而不是补充书外知识。

| 序号 | 书内问题 | 答案基于书内证据 | 页码正确 |
| --- | --- | --- | --- |
| 1 | 什么是 RAG？它在推理时包含哪两个阶段？ | [ ] | [ ] |
| 2 | RAG 与微调分别适合解决什么问题，两者有什么区别？ | [ ] | [ ] |
| 3 | 为什么要进行文本切块，切块大小和重叠长度会如何影响检索？ | [ ] | [ ] |
| 4 | 稠密检索与稀疏检索的原理和适用场景有什么不同？ | [ ] | [ ] |
| 5 | 重排序在检索流程中的位置和作用是什么？ | [ ] | [ ] |
| 6 | 向量数据库在 RAG 系统中负责什么，通常保存哪些信息？ | [ ] | [ ] |
| 7 | RAG 提示词应如何约束模型基于检索证据回答并标注来源？ | [ ] | [ ] |
| 8 | 应从哪些维度评估 RAG 的检索质量和回答质量？ | [ ] | [ ] |
| 9 | 如何使用 LangChain 连接文档加载、向量检索和问答链？ | [ ] | [ ] |
| 10 | 面对需要多步推理或跨章节证据的复杂问题，RAG 应如何处理？ | [ ] | [ ] |

### 真实环境冒烟检查

以下命令会使用本地 PDF、`.env` 中的模型配置和网络服务，应由已经配置好真实环境的
使用者手动运行：

```bash
rag-study-demo index
rag-study-demo ask "RAG 的两个推理阶段是什么？"
langgraph dev
```

逐项确认：

- [ ] 索引命令成功，并报告索引的文本块数量与 `.rag_index/` 路径。
- [ ] 问答命令返回基于检索证据的答案，答案内含正确的书内页码。
- [ ] Studio 中可观察到 `retrieve → answer` 两个节点及其状态变化。

若 Studio 页面无法访问本机开发服务，请停止当前服务，改运行
`langgraph dev --tunnel`，再在 Studio 中手动批准隧道地址。不要公开隧道地址，
也不要把 `.env`、密钥或生成的 `.rag_index/` 提交到 Git。

## 开发检查

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

不要提交 `.env`、本地向量索引、模型权重、API 密钥或大规模下载语料。
