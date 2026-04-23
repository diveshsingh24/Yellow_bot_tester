"""
Gemini implementation of LLMProvider.

Uses Gemini's native JSON response mode so we get parsed objects back rather
than text we have to clean. Retries transient errors (429 rate limit, 5xx)
with exponential backoff.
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


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")

        # Import here so the google-genai dep is only required when actually used
        from google import genai  # type: ignore[import-not-found]

        self._client = genai.Client(api_key=api_key)
        self.model = model

    def generate_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> Any:
        from google.genai import types  # type: ignore[import-not-found]

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        )

        last_error: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=user,
                    config=config,
                )
                text = (response.text or "").strip()
                if not text:
                    raise LLMError("Gemini returned empty response")
                return json.loads(text)

            except json.JSONDecodeError as e:
                # Non-retryable — model produced bad JSON
                raise LLMError(f"Gemini returned invalid JSON: {e}") from e

            except Exception as e:
                # Heuristic: 429 / 503 / transient errors get retried
                err_str = str(e).lower()
                is_retryable = any(
                    hint in err_str
                    for hint in ("429", "503", "500", "timeout", "unavailable")
                )
                last_error = e
                if not is_retryable or attempt == _MAX_RETRIES - 1:
                    raise LLMError(f"Gemini call failed: {e}") from e

                backoff = _BASE_BACKOFF_S * (2**attempt)
                log.warning(
                    "Gemini attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt + 1,
                    _MAX_RETRIES,
                    e,
                    backoff,
                )
                time.sleep(backoff)

        raise LLMError(f"Gemini exhausted retries: {last_error}")