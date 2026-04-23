"""
Tests for the LLM augmentation layer.

Uses a fake LLMProvider so tests never hit real APIs. Real provider
implementations (gemini.py, groq.py) are integration-tested separately
when needed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from yellowtest.generate.llm import augment
from yellowtest.generate.llm.base import LLMError, LLMProvider


class FakeProvider(LLMProvider):
    """Scripted provider: pre-programmed return values, or raises."""

    def __init__(self, responses: list[Any] | None = None, raise_on_call: bool = False):
        self.model = "fake-model"
        self._responses = responses or []
        self._raise_on_call = raise_on_call
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, system: str, user: str, **kwargs: Any) -> Any:
        self.calls.append((system, user))
        if self._raise_on_call:
            raise LLMError("simulated failure")
        if not self._responses:
            raise LLMError("fake provider ran out of scripted responses")
        return self._responses.pop(0)


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets a fresh cache dir — no cross-test contamination."""
    monkeypatch.setattr(
        augment, "get_settings", lambda: _FakeSettings(cache_dir=tmp_path)
    )
    return tmp_path


class _FakeSettings:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir


# =========================================================================
# paraphrase_utterances
# =========================================================================


def test_paraphrase_returns_empty_for_no_seeds(isolated_cache: Path) -> None:
    result = augment.paraphrase_utterances("intent", seeds=[], n=5)
    assert result == []


def test_paraphrase_happy_path(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(
        responses=[{"paraphrases": ["can I speak to a human", "please get me an agent"]}]
    )
    monkeypatch.setattr(augment, "get_provider", lambda: fake)

    result = augment.paraphrase_utterances(
        "talk to agent",
        seeds=["talk to agent", "chat with agent"],
        n=2,
    )

    assert result == ["can I speak to a human", "please get me an agent"]
    assert len(fake.calls) == 1
    # Prompt should mention intent + seeds
    _, user_prompt = fake.calls[0]
    assert "talk to agent" in user_prompt


def test_paraphrase_is_cached(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(responses=[{"paraphrases": ["a", "b", "c"]}])
    monkeypatch.setattr(augment, "get_provider", lambda: fake)

    first = augment.paraphrase_utterances("intent", seeds=["hi"], n=3)
    second = augment.paraphrase_utterances("intent", seeds=["hi"], n=3)

    assert first == second == ["a", "b", "c"]
    assert len(fake.calls) == 1, "second call should hit cache, not provider"


def test_paraphrase_cache_invalidates_on_input_change(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(
        responses=[
            {"paraphrases": ["x"]},
            {"paraphrases": ["y"]},
        ]
    )
    monkeypatch.setattr(augment, "get_provider", lambda: fake)

    r1 = augment.paraphrase_utterances("intent", seeds=["hello"], n=1)
    r2 = augment.paraphrase_utterances("intent", seeds=["different"], n=1)

    assert r1 == ["x"]
    assert r2 == ["y"]
    assert len(fake.calls) == 2


def test_paraphrase_returns_empty_on_provider_failure(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        augment, "get_provider", lambda: FakeProvider(raise_on_call=True)
    )
    result = augment.paraphrase_utterances("intent", seeds=["hi"], n=5)
    assert result == []


def test_paraphrase_tolerates_top_level_array(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gemini sometimes returns a JSON array at the top level."""
    fake = FakeProvider(responses=[["p1", "p2"]])
    monkeypatch.setattr(augment, "get_provider", lambda: fake)

    result = augment.paraphrase_utterances("intent", seeds=["hi"], n=2)
    assert result == ["p1", "p2"]


def test_paraphrase_tolerates_wrapped_objects(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some models wrap each paraphrase in {"text": "..."}."""
    fake = FakeProvider(
        responses=[{"paraphrases": [{"text": "hello there"}, {"text": "hi friend"}]}]
    )
    monkeypatch.setattr(augment, "get_provider", lambda: fake)

    result = augment.paraphrase_utterances("intent", seeds=["hi"], n=2)
    assert result == ["hello there", "hi friend"]


# =========================================================================
# suggest_cross_journey_scenarios
# =========================================================================


def test_scenarios_returns_empty_for_no_journeys(isolated_cache: Path) -> None:
    result = augment.suggest_cross_journey_scenarios(journeys=[], n=5)
    assert result == []


def test_scenarios_happy_path(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(
        responses=[
            {
                "scenarios": [
                    {"title": "Switch language mid-flow", "description": "Start in tracking…"},
                    {"title": "Abandon and restart", "description": "Begin claim, type 'hi'…"},
                ]
            }
        ]
    )
    monkeypatch.setattr(augment, "get_provider", lambda: fake)

    result = augment.suggest_cross_journey_scenarios(
        journeys=[
            {"name": "Tracking", "description": "Track a parcel"},
            {"name": "Main Menu", "description": "Main menu"},
        ],
        n=2,
    )

    assert len(result) == 2
    assert result[0]["title"] == "Switch language mid-flow"


def test_scenarios_cache_persists(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeProvider(responses=[{"scenarios": [{"title": "t", "description": "d"}]}])
    monkeypatch.setattr(augment, "get_provider", lambda: fake)

    journeys = [{"name": "A", "description": "a"}]
    r1 = augment.suggest_cross_journey_scenarios(journeys=journeys, n=1)
    r2 = augment.suggest_cross_journey_scenarios(journeys=journeys, n=1)

    assert r1 == r2
    assert len(fake.calls) == 1


def test_scenarios_empty_on_failure(
    isolated_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        augment, "get_provider", lambda: FakeProvider(raise_on_call=True)
    )
    result = augment.suggest_cross_journey_scenarios(
        journeys=[{"name": "A", "description": "a"}], n=1
    )
    assert result == []


# =========================================================================
# Utility coverage
# =========================================================================


def test_hash_is_deterministic() -> None:
    h1 = augment._hash("paraphrase", "intent", ["a", "b"], 5)
    h2 = augment._hash("paraphrase", "intent", ["a", "b"], 5)
    h3 = augment._hash("paraphrase", "intent", ["a", "b"], 6)
    assert h1 == h2
    assert h1 != h3