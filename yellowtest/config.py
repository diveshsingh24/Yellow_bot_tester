"""
Centralised settings loaded from .env. Import these rather than calling
os.getenv() throughout the codebase.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All config that isn't a CLI flag lives here. Loaded from .env by default;
    env vars override .env. Type-coerced by pydantic.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider
    llm_provider: Literal["gemini", "groq"] = "gemini"
    llm_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    groq_api_key: str = ""

    # Bot under test
    bot_url: str = ""

    # Runner defaults
    default_workers: int = 4
    default_retries: int = 2

    # Cache
    cache_dir: Path = Field(default=Path("cache"))


def get_settings() -> Settings:
    """Factory, so tests can monkeypatch this without import-order headaches."""
    return Settings()