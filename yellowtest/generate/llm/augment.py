"""
LLM-backed augmentation of the deterministic test plan.

Two operations:

1. paraphrase_utterances(intent_name, seeds, n)
   → generate `n` natural paraphrases of seed utterances. Used to expand
     NLU coverage beyond the intent's training set.

2. suggest_cross_journey_scenarios(journeys, n)
   → propose `n` scenarios that span multiple journeys (e.g. "change
     language mid-conversation then try to go back"). Used to stress-test
     state transitions.

Both operations are cached to disk on first call. Re-running `generate`
does not re-hit the API unless inputs change.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from yellowtest.config import get_settings
from yellowtest.generate.llm import get_provider
from yellowtest.generate.llm.base import LLMError

log = logging.getLogger(__name__)


# =========================================================================
# Public API
# =========================================================================


def paraphrase_utterances(
    intent_name: str,
    seeds: list[str],
    n: int = 10,
) -> list[str]:
    """
    Generate up to `n` natural paraphrases of the intent's seed utterances.

    Returns an empty list (not an exception) if the LLM call fails — callers
    should treat augmentation as best-effort.
    """
    if not seeds:
        return []

    cache_key = _hash("paraphrase", intent_name, seeds, n)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    system = (
        "You generate natural paraphrases of short user utterances for chatbot "
        "NLU testing. Return ONLY a JSON object with key 'paraphrases' whose "
        "value is an array of strings. No markdown, no commentary, no other keys."
    )
    user = (
        f"Intent name: {intent_name}\n"
        f"Seed utterances: {json.dumps(seeds, ensure_ascii=False)}\n\n"
        f"Generate exactly {n} new paraphrases. Keep each under 80 characters. "
        f"Mix formal and casual phrasings. Vary sentence structure. "
        f"Do NOT repeat any of the seeds."
    )

    try:
        provider = get_provider()
        raw = provider.generate_json(system, user, max_tokens=800, temperature=0.9)
        paraphrases = _extract_string_list(raw, key="paraphrases")
    except LLMError as e:
        log.warning("paraphrase failed for intent '%s': %s", intent_name, e)
        return []

    _cache_put(cache_key, paraphrases)
    return paraphrases


def suggest_cross_journey_scenarios(
    journeys: list[dict[str, str]],
    n: int = 10,
) -> list[dict[str, str]]:
    """
    Propose scenarios that cross multiple journeys.

    Args:
        journeys: list of {"name": ..., "description": ...} — don't pass full
                  step trees; keep the prompt small.
        n: how many scenarios to request.

    Returns:
        List of {"title": str, "description": str} dicts. Empty on failure.
    """
    if not journeys:
        return []

    cache_key = _hash("scenarios", journeys, n)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    system = (
        "You design end-to-end test scenarios for conversational chatbots. "
        "Given a list of journeys the bot supports, propose scenarios that a "
        "real user might hit which cross two or more journeys — e.g. "
        "'user starts in tracking, changes language mid-flow, returns to main menu'. "
        "Return ONLY a JSON object with key 'scenarios' whose value is an array "
        "of objects each with keys 'title' and 'description'. No markdown."
    )
    user = (
        f"Journeys available:\n{json.dumps(journeys, ensure_ascii=False, indent=2)}\n\n"
        f"Propose exactly {n} cross-journey scenarios. Each 'title' should be "
        f"a short label (under 60 chars). Each 'description' should explain "
        f"the user's path in 1-2 sentences."
    )

    try:
        provider = get_provider()
        raw = provider.generate_json(system, user, max_tokens=2000, temperature=0.8)
        scenarios = _extract_dict_list(raw, key="scenarios")
    except LLMError as e:
        log.warning("scenario suggestion failed: %s", e)
        return []

    _cache_put(cache_key, scenarios)
    return scenarios


# =========================================================================
# Internals — caching
# =========================================================================


def _hash(*parts: Any) -> str:
    """Stable content hash for cache keys."""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _cache_path(key: str) -> Path:
    cache_dir = get_settings().cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}.json"


def _cache_get(key: str) -> Any | None:
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        log.debug("cache read failed for %s: %s", key, e)
        return None


def _cache_put(key: str, value: Any) -> None:
    path = _cache_path(key)
    try:
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        log.warning("cache write failed for %s: %s", key, e)


# =========================================================================
# Internals — defensive unwrapping of LLM output
# =========================================================================


def _extract_string_list(raw: Any, key: str) -> list[str]:
    """
    Normalise provider output to list[str].

    Providers may return:
      - {"paraphrases": [...]}            ← expected
      - {"paraphrases": [{"text": "..."}]} ← some models wrap in objects
      - [...]                              ← Gemini sometimes returns top-level array
    """
    if isinstance(raw, list):
        return [_as_string(item) for item in raw if _as_string(item)]
    if isinstance(raw, dict):
        value = raw.get(key, [])
        if isinstance(value, list):
            return [_as_string(item) for item in value if _as_string(item)]
    return []


def _extract_dict_list(raw: Any, key: str) -> list[dict[str, str]]:
    """Normalise provider output to list[dict[str,str]]."""
    candidates: list[Any] = []
    if isinstance(raw, list):
        candidates = raw
    elif isinstance(raw, dict):
        value = raw.get(key, [])
        if isinstance(value, list):
            candidates = value

    out: list[dict[str, str]] = []
    for item in candidates:
        if isinstance(item, dict):
            out.append({k: str(v) for k, v in item.items()})
    return out


def _as_string(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        # try common keys
        for k in ("text", "value", "utterance", "paraphrase"):
            if k in item and isinstance(item[k], str):
                return item[k].strip()
    return ""