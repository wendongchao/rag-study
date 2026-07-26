"""文档处理模块使用的数据模型。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceChunk:
    """携带来源页码与章节信息的文本块。"""

    text: str
    page_number: int
    chapter_title: str
