"""Application configuration (pydantic-settings v2).

All configuration is read from environment variables / .env. Nothing here
reaches out to a network at import time, so it is safe to import in tests.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_name: str = "Index"
    environment: str = "development"
    debug: bool = False

    # --- security ---
    jwt_secret: str = "dev-insecure-change-me"
    jwt_algorithm: str = "HS256"
    access_token_ttl_minutes: int = 30
    refresh_token_ttl_days: int = 14

    # --- datastores ---
    database_url: str = "postgresql+asyncpg://index:index@localhost:5432/index"
    sync_database_url: str = "postgresql+psycopg://index:index@localhost:5432/index"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    redis_url: str = "redis://localhost:6379/0"

    # --- AI ---
    openai_api_key: str | None = None
    embed_model: str = "text-embedding-3-large"
    embed_dim: int = 3072
    chat_model: str = "gpt-4o-mini"

    # --- uploads / retrieval ---
    max_upload_mb: int = 25
    default_top_k: int = 5
    # none | lexical | cross-encoder (cross-encoder needs requirements/rerank.txt)
    reranker: Literal["none", "lexical", "cross-encoder"] = "lexical"
    rerank_candidate_k: int = 10
    cors_origins: list[str] = ["*"]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, v):
        if isinstance(v, str) and not v.strip().startswith("["):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
