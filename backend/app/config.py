"""Application configuration loaded from environment variables (and an optional .env)."""

from __future__ import annotations

import secrets
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore")

    environment: Literal["development", "test", "production"] = "development"
    app_name: str = "SupportFlow"
    api_prefix: str = "/api"

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "supportflow"
    mongodb_timeout_ms: int = 3000

    # AI provider
    llm_provider: Literal["auto", "gemini", "simulation"] = "auto"
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: int = 768
    llm_timeout_s: float = 45.0

    # Knowledge retrieval
    vector_search_backend: Literal["local", "atlas"] = "local"
    atlas_vector_index: str = "knowledge_chunks_vector"

    # Security
    jwt_secret: SecretStr = SecretStr("")
    jwt_ttl_minutes: int = 480
    cookie_secure: bool | None = None
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    rate_limit_per_minute: int = 300
    login_rate_limit_per_minute: int = 10
    max_upload_bytes: int = 2_000_000

    # Workers
    embedded_worker: bool = False
    worker_concurrency: int = 4
    job_lease_seconds: int = 60
    job_max_attempts: int = 5
    worker_poll_interval_s: float = 1.0

    # Chaos engineering (never in production)
    chaos_enabled: bool = False

    # Observability
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    otel_service_name: str = "supportflow"
    otel_exporter_otlp_endpoint: str = ""
    otel_console_exporter: bool = False

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.environment == "production":
            if len(self.jwt_secret.get_secret_value()) < 32:
                raise ValueError("JWT_SECRET must be set to at least 32 characters in production")
            if self.chaos_enabled:
                raise ValueError("CHAOS_ENABLED cannot be true in production")
        if not self.jwt_secret.get_secret_value():
            # Development convenience: an ephemeral secret (sessions reset on restart).
            self.jwt_secret = SecretStr(secrets.token_urlsafe(48))
        if self.cookie_secure is None:
            self.cookie_secure = self.environment == "production"
        return self

    @property
    def resolved_llm_provider(self) -> str:
        if self.llm_provider == "auto":
            return "gemini" if self.gemini_api_key.get_secret_value() else "simulation"
        return self.llm_provider

    @property
    def chaos_allowed(self) -> bool:
        return self.chaos_enabled and self.environment != "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
