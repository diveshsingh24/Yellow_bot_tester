"""
Factory for LLMProvider instances. Callers use `get_provider()` — they never
import concrete providers directly, so swapping Gemini ↔ Groq is a one-line
config change (LLM_PROVIDER in .env).
"""
from __future__ import annotations

from yellowtest.config import get_settings
from yellowtest.generate.llm.base import LLMError, LLMProvider


def get_provider() -> LLMProvider:
    """Instantiate the provider named in settings."""
    settings = get_settings()

    if settings.llm_provider == "gemini":
        from yellowtest.generate.llm.gemini import GeminiProvider

        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
        )
    if settings.llm_provider == "groq":
        from yellowtest.generate.llm.groq import GroqProvider

        return GroqProvider(
            api_key=settings.groq_api_key,
            model=settings.llm_model,
        )
    raise LLMError(f"Unknown LLM provider: {settings.llm_provider}")


__all__ = ["LLMProvider", "LLMError", "get_provider"]