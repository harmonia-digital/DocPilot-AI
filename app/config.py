"""
Application configuration via pydantic-settings.
All values are loaded from environment variables / .env file.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── OpenAI ────────────────────────────────────────────────────────────
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_model: str = Field("gpt-4o", description="Chat completion model")
    openai_embedding_model: str = Field(
        "text-embedding-3-small", description="Embedding model"
    )

    # ── Application ───────────────────────────────────────────────────────
    app_env: Literal["development", "production"] = Field("development")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field("INFO")
    max_upload_size_mb: int = Field(50, ge=1, le=500)

    # ── RAG ───────────────────────────────────────────────────────────────
    chunk_size: int = Field(1000, ge=200, le=4000)
    chunk_overlap: int = Field(150, ge=0, le=500)
    rag_top_k: int = Field(6, ge=1, le=20)

    # ── FastAPI ───────────────────────────────────────────────────────────
    api_host: str = Field("0.0.0.0")
    api_port: int = Field(8000, ge=1, le=65535)

    # ── Streamlit ─────────────────────────────────────────────────────────
    streamlit_port: int = Field(8501, ge=1, le=65535)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()
