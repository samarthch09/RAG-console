"""Application configuration (pydantic-settings v2).

All configuration is read from environment variables / .env. Nothing here
reaches out to a network at import time, so it is safe to import in tests.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEV_JWT_SECRET = "dev-only-insecure-jwt-secret-change-me-in-prod"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_name: str = "Index"
    environment: str = "development"
    debug: bool = False

    # --- security ---
    jwt_secret: str = DEV_JWT_SECRET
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
    # openai | hashing (hashing: offline, deterministic, weak; for dev and tests)
    embedder: Literal["openai", "hashing"] = "openai"
    # The legacy console (main.py) embeds with its own model; these are the platform's.
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536
    # Platform collection (the legacy console uses "docs"). One point per chunk.
    qdrant_collection: str = "index_chunks"
    chat_model: str = "gpt-4o-mini"
    # openai | extractive (extractive: offline, quotes the best sentence; no LLM)
    generator: Literal["openai", "extractive"] = "openai"

    # --- uploads / retrieval ---
    max_upload_mb: int = 25
    default_top_k: int = 5
    # none | lexical | cross-encoder (cross-encoder needs requirements/rerank.txt)
    reranker: Literal["none", "lexical", "cross-encoder"] = "lexical"
    rerank_candidate_k: int = 10
    cors_origins: list[str] = ["*"]

    @model_validator(mode="after")
    def _require_real_secret_outside_dev(self):
        # Refuse to start a non-development deployment that signs tokens with the
        # public default key, or with one too short for HS256 (RFC 7518 §3.2).
        if self.environment not in ("development", "test"):
            if self.jwt_secret == DEV_JWT_SECRET or len(self.jwt_secret.encode()) < 32:
                raise ValueError("JWT_SECRET must be set to a random value of at least 32 bytes "
                                 f"when ENVIRONMENT={self.environment!r}")
        return self

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, v):
        if isinstance(v, str) and not v.strip().startswith("["):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
