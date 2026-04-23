"""
Acceptance tests for the bot JSON parser.

These tests use a real Yellow.ai export (DHL Thailand bot) placed at
tests/fixtures/dhlThailand.json. If the file is missing, the tests skip
so CI doesn't break on fresh clones.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from yellowtest.ingest.parse_bot_json import parse
from yellowtest.models import BotGraph, QuickReplyOption

FIXTURE = Path(__file__).parent / "fixtures" / "dhlThailand.json"


@pytest.fixture(scope="module")
def graph() -> BotGraph:
    if not FIXTURE.exists():
        pytest.skip(
            f"Fixture {FIXTURE} not found — copy your bot JSON there to run this test"
        )
    return parse(FIXTURE)


def test_bot_id_extracted(graph: BotGraph) -> None:
    assert graph.bot_id == "x1770691999000"


def test_counts_match_expected(graph: BotGraph) -> None:
    # These numbers are what we counted in the DHL JSON during design.
    assert len(graph.journeys) == 50
    assert len(graph.steps) == 151
    assert len(graph.steps_by_id) == 151
    assert len(graph.intents) == 4


def test_default_and_fallback_journeys(graph: BotGraph) -> None:
    assert graph.default_journey is not None
    assert graph.default_journey.name == "welcome"
    assert graph.fallback_journey is not None
    assert graph.fallback_journey.name == "Main Menu"


def test_step_type_distribution(graph: BotGraph) -> None:
    from collections import Counter

    types = Counter(s.type for s in graph.steps.values())
    assert types["text"] == 109
    assert types["quickReplies"] == 25
    assert types["question"] == 6
    assert types["image"] == 6
    assert types["name_step"] == 2
    assert types["email_step"] == 1
    assert types["phone_step"] == 1
    assert types["response_cards"] == 1


def test_quickreplies_step_has_options(graph: BotGraph) -> None:
    qr_steps = [s for s in graph.steps.values() if s.type == "quickReplies"]
    assert qr_steps, "expected at least one quickReplies step"
    for step in qr_steps:
        assert step.quick_replies, f"{step.slug} has no options"
        for opt in step.quick_replies:
            assert isinstance(opt, QuickReplyOption)
            assert opt.title, f"{step.slug} has an option with empty title"
            assert opt.id, f"{step.slug} has an option with missing id"


def test_text_steps_have_messages(graph: BotGraph) -> None:
    text_steps = [s for s in graph.steps.values() if s.type == "text"]
    # Not every text step will have a message (localisation holes exist),
    # but the vast majority should.
    with_messages = [s for s in text_steps if s.messages]
    assert len(with_messages) / len(text_steps) > 0.9


def test_image_steps_have_url(graph: BotGraph) -> None:
    for step in graph.steps.values():
        if step.type == "image":
            assert step.image_url, f"{step.slug} image step has no URL"
            assert step.image_url.startswith("http")


def test_input_steps_have_output_variable(graph: BotGraph) -> None:
    for step in graph.steps.values():
        if step.type in ("name_step", "email_step", "phone_step"):
            assert step.output_variable, f"{step.slug} has no output variable"


def test_intents_linked_to_utterances(graph: BotGraph) -> None:
    talk_to_agent = next(
        (i for i in graph.intents if i.name == "talk to agent"), None
    )
    assert talk_to_agent is not None
    assert len(talk_to_agent.utterances) == 9
    assert "talk to agent" in talk_to_agent.utterances


def test_journey_lookup_by_name(graph: BotGraph) -> None:
    main = graph.journey_by_name("Main Menu")
    assert main is not None
    assert main.is_fallback is True


def test_step_lookup_roundtrip(graph: BotGraph) -> None:
    # Every slug in steps_by_slug should match by id in steps_by_id
    for slug, step in graph.steps.items():
        assert graph.steps_by_id[step.id].slug == slug


def test_next_pointers_resolve_or_none(graph: BotGraph) -> None:
    """
    Every step's `next` is either None, a slug that exists in the graph,
    or a reference to a non-step node (condition / stepaction).

    Yellow.ai journeys have three kinds of nodes:
      - regular steps (what we model) — user-visible
      - __condition__* nodes — branching logic
      - __stepaction__* nodes — API calls, variable sets, webhooks

    We only model steps, so `next` pointers to condition/stepaction nodes
    are *expected* to be unresolved in `graph.steps`. This test only guards
    against genuine typos (non-prefixed slugs that don't resolve).
    """
    genuinely_unresolved: list[tuple[str, str]] = []
    for step in graph.steps.values():
        if not step.next or step.next in graph.steps:
            continue
        # Known non-step node prefixes — skip these
        if step.next.startswith(("__condition__", "__stepaction__")):
            continue
        genuinely_unresolved.append((step.slug, step.next))

    assert not genuinely_unresolved, (
        f"{len(genuinely_unresolved)} next pointers don't resolve and aren't "
        f"condition/stepaction nodes either. Sample: {genuinely_unresolved[:5]}"
    )