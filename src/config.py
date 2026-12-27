"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str | None = None
    mongodb_uri: str | None = None
    mongodb_db_name: str = "shramii_voice_ai"

    app_env: str = "development"
    log_level: str = "INFO"
    default_timezone: str = "Asia/Kolkata"

    llm_provider: str = "mock"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "shramii-voice-ai"
    langsmith_endpoint: str = "https://aws.api.smith.langchain.com"

    # Security guard: keep disabled on public cloud demos
    demo_allow_db_view: bool = False
    demo_allow_db_writes: bool = False

    def normalized_database_url(self) -> str:
        """Return a SQLAlchemy psycopg v3 URL from DATABASE_URL."""
        if not self.database_url:
            raise ValueError("DATABASE_URL environment variable is not set.")
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql+psycopg://", 1)
        if url.startswith("postgresql://") and "+psycopg" not in url:
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
        return url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance, falling back to Streamlit secrets when available."""
    settings = Settings()
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets:
            updates: dict[str, object] = {}
            for field in (
                "database_url",
                "mongodb_uri",
                "mongodb_db_name",
                "llm_provider",
                "gemini_api_key",
                "gemini_model",
                "langsmith_tracing",
                "langsmith_api_key",
                "langsmith_project",
                "langsmith_endpoint",
                "demo_allow_db_view",
                "demo_allow_db_writes",
            ):
                env_key = field.upper()
                if getattr(settings, field) in (None, "", False) and env_key in secrets:
                    updates[field] = secrets[env_key]
            if updates:
                settings = settings.model_copy(update=updates)
    except Exception:
        pass
    return settings
