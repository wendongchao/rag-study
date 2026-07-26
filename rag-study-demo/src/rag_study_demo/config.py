"""运行时配置加载与校验。"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """RAG 应用运行所需的环境变量。"""

    openai_base_url: str
    openai_api_key: str
    openai_model: str
    openai_embedding_model: str
    langsmith_api_key: str | None

    @classmethod
    def from_environment(cls) -> "Settings":
        """从 .env 和环境变量读取并校验运行时配置。"""
        load_dotenv()
        required = (
            "OPENAI_BASE_URL",
            "OPENAI_API_KEY",
            "OPENAI_MODEL",
            "OPENAI_EMBEDDING_MODEL",
        )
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
