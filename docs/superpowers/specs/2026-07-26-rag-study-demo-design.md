# rag-study-demo 设计说明

## 目标

围绕 `大模型RAG实战.pdf` 构建小型、可观测的 RAG 应用，让学习者理解 RAG 链路，并使用 LangGraph Studio 检查检索与答案生成步骤。

## 范围

应用位于仓库根目录的 `rag-study-demo/`。它只索引指定 PDF，提供命令行提问界面和供 Studio 检查的 LangGraph 图。不包含网页界面、文档上传、账号、多文档管理、混合检索、重排序或托管部署。

## 架构

应用将离线建库和在线问答分离。

1. 索引器提取 PDF 文本，保留来源页码和章节标题，按段落边界切分为约 800 个中文字符、120 个字符重叠的文本块，并使用 `text-embedding-3-small` 生成向量。
2. Chroma 持久化本地向量索引。生成的索引仅保留在本地，禁止提交。
3. LangGraph 问答流程包含 `retrieve` 节点和 `answer` 节点。`retrieve` 返回最相似的四个文本块；`answer` 使用 `gpt-4o`，且只接收问题、检索证据和元数据。
4. 命令行界面输出答案、来源页码引用和检索证据。LangGraph Studio 加载同一张图进行节点级调试。

配套架构图位于 `docs/rag-study-demo-architecture.html`。

## 配置与安全

运行时配置使用永不提交的本地 `.env` 文件。应用读取以下变量：

- `OPENAI_BASE_URL=https://api.gptsapi.net`
- `OPENAI_API_KEY`
- `OPENAI_MODEL=gpt-4o`
- `OPENAI_EMBEDDING_MODEL=text-embedding-3-small`
- `LANGSMITH_API_KEY`
- `LANGSMITH_TRACING=true`

`.env.example` 只包含变量名和非敏感示例值。`LANGSMITH_API_KEY` 用于让本地 LangGraph 服务连接 LangGraph Studio；不需要远程追踪时，可将 `LANGSMITH_TRACING` 改为 `false`。任何 API Key 不得出现在源码、文档、测试、日志或提交记录中。

## 基于证据回答的规则

每个答案必须包含检索文本块的页码引用。如果前四个文本块没有足够证据，系统必须回复 `书中未找到足够依据`，且不得用模型常识补全。

## 错误处理

命令行在以下情况必须给出明确说明并停止：缺少必需环境变量、PDF 缺失、PDF 提取为空、向量索引未构建、服务商 API 调用失败。不得静默降级为无证据的模型生成。

## 测试

测试使用 pytest，并 Mock 所有服务商调用。覆盖段落切块与元数据保留、检索结果传入回答节点、证据不足响应、引用渲染和配置校验。Ruff 用于格式化和静态检查。

## 学习完成标准

在七天内、每天投入 60-90 分钟，学习者完成以下三项目标：

1. 用自己的话解释完整 RAG 链路。
2. 描述本书八章的作用和学习顺序。
3. 通过应用回答十个基于书本的问题，且每题都提供正确页码引用。
