import pytest

from rag_study_demo.config import Settings


@pytest.fixture(autouse=True)
def disable_dotenv_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """防止本地 .env 文件影响受控的环境变量测试。"""
    monkeypatch.setattr("rag_study_demo.config.load_dotenv", lambda: False)


def test_from_environment_rejects_missing_openai_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings.from_environment()


def test_from_environment_lists_all_missing_required_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_EMBEDDING_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError, match="缺少必需环境变量") as error:
        Settings.from_environment()

    message = str(error.value)
    assert "OPENAI_BASE_URL" in message
    assert "OPENAI_API_KEY" in message
    assert "OPENAI_MODEL" in message
    assert "OPENAI_EMBEDDING_MODEL" in message


def test_from_environment_creates_settings_from_complete_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")

    settings = Settings.from_environment()

    assert settings == Settings(
        openai_base_url="https://api.example.test/v1",
        openai_api_key="test-api-key",
        openai_model="gpt-4.1-mini",
        openai_embedding_model="text-embedding-3-small",
        langsmith_api_key="test-langsmith-key",
    )


def test_from_environment_allows_missing_optional_langsmith_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    settings = Settings.from_environment()

    assert settings.langsmith_api_key is None
