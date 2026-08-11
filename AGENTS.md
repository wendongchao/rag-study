# 仓库指南

## 项目结构与模块组织

本仓库是一个新的 RAG 学习项目，目前尚未包含代码。应用代码放在 `src/`，自动化检查放在 `tests/`，可复用的示例数据或静态文件放在 `assets/`，设计说明放在 `docs/`。测试目录应与源码路径对应；例如，为 `src/retrieval/chunker.py` 编写测试时，使用 `tests/retrieval/test_chunker.py`。

实验性 Notebook 和一次性脚本应放在生产模块外，例如 `experiments/`。不要提交生成的索引、模型权重、API 密钥或大规模下载语料。

## 构建、测试与开发命令

项目尚未配置构建或测试工具。Python 项目使用 Conda 创建和管理独立环境，并在激活环境后使用 `pip` 安装项目依赖。例如：

- `conda create -n <项目名> python=3.11`：创建项目专用环境。
- `conda activate <项目名>`：激活项目环境。
- `pip install -e .`：安装项目依赖。
- `pip install pytest ruff`：安装开发检查依赖。

引入运行时后，请将标准命令补充到本指南和项目 README。建议保持命令集精简且可重复执行，例如：

- `python -m pytest`：运行完整的 Python 测试套件。
- `python -m ruff check .`：检查 Python 代码风格和静态问题。
- `python -m ruff format --check .`：验证代码格式。

提交拉取请求前，运行与改动相关的检查。确定包管理工具后，应提交其依赖锁定文件。

## 代码风格与命名规范

Python 代码使用四个空格缩进，并遵循标准命名：文件、函数和变量使用 `snake_case`；类使用 `PascalCase`；常量使用 `UPPER_SNAKE_CASE`。模块应职责单一，并为公共接口添加类型标注。模型名称、路径和凭据应使用明确的配置对象或环境变量，不要硬编码。

若项目采用 Python，请使用 Ruff 进行格式化和代码检查，避免手动格式调整与格式化工具产生冲突。

## 测试指南

使用 `pytest`，测试文件命名为 `test_*.py`；测试名称应说明可观察行为，例如 `test_chunker_preserves_source_metadata`。覆盖检索边界情况、空输入和配置校验。外部模型与向量数据库调用应使用 Mock，确保测试稳定且不依赖凭据。

## 提交与拉取请求规范

当前尚无提交历史。请使用简短的祈使式 Conventional Commit 风格，例如 `feat: add document chunker` 或 `test: cover empty query`。每次提交应保持范围明确。

拉取请求应说明问题和实现方案，列出已运行的验证命令，关联相关 Issue，并在行为变化时提供截图或示例输出。不得在提交、日志、测试夹具或评审评论中包含任何密钥。
