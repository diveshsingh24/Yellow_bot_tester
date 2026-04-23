"""
Groq implementation of LLMProvider.

Groq's free tier is generous (~14k req/day on Llama 8B) and very fast.
Uses the official groq SDK with the OpenAI-compatible chat API.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from yellowtest.generate.llm.base import LLMError, LLMProvider

log = logging.getLogger(__name__)

_MAX_RETRIES = 4
_BASE_BACKOFF_S = 2.0


class GroqProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile") -> None:
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set")

        from groq import Groq  # type: ignore[import-not-found]

        self._client = Groq(api_key=api_key)
        self.model = model

    def generate_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> Any:
        last_error: Exception | None = None

        for attempt in range(_MAX_RETRIES):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                text = (response.choices[0].message.content or "").strip()
                if not text:
                    raise LLMError("Groq returned empty response")
                return json.loads(text)

            except json.JSONDecodeError as e:
                raise LLMError(f"Groq returned invalid JSON: {e}") from e

            except Exception as e:
                err_str = str(e).lower()
                is_retryable = any(
                    hint in err_str
                    for hint in ("429", "503", "500", "timeout", "unavailable")
                )
                last_error = e
                if not is_retryable or attempt == _MAX_RETRIES - 1:
                    raise LLMError(f"Groq call failed: {e}") from e

                backoff = _BASE_BACKOFF_S * (2**attempt)
                log.warning(
                    "Groq attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt + 1,
                    _MAX_RETRIES,
                    e,
                    backoff,
                )
                time.sleep(backoff)

        raise LLMError(f"Groq exhausted retries: {last_error}")