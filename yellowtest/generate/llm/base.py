"""
Provider-agnostic LLM interface.

Concrete providers (Gemini, Groq, …) implement generate_json. Business logic
above this layer only ever sees the abstract class, so swapping providers is
a one-line config change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMError(Exception):
    """Raised when a provider fails after retries or returns malformed output."""


class LLMProvider(ABC):
    """
    Minimal interface for an LLM backend.

    Providers must:
      - Accept a system prompt and user message
      - Return a parsed Python object (dict or list) — never raw text
      - Handle their own retries for transient errors
      - Raise LLMError if they give up
    """

    model: str

    @abstractmethod
    def generate_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> Any:
        """
        Send a prompt and return parsed JSON.

        Args:
            system: high-level instruction shaping the model's behaviour
            user:   the specific task for this call
            max_tokens: upper bound on response length
            temperature: 0.0 = deterministic, 1.0 = more varied

        Returns:
            Parsed JSON (typically list[str] for paraphrases, list[dict] for
            scenarios). The contract is "whatever shape the caller asked for
            in `system`".

        Raises:
            LLMError: after exhausting retries or on malformed JSON output.
        """
        ...