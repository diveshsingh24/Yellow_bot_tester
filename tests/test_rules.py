"""
Acceptance tests for the deterministic test-case generator.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from yellowtest.generate.rules import generate_plan
from yellowtest.ingest.parse_bot_json import parse
from yellowtest.models import BotGraph, TestPlan

FIXTURE = Path(__file__).parent / "fixtures" / "dhlThailand.json"


@pytest.fixture(scope="module")
def graph() -> BotGraph:
    if not FIXTURE.exists():
        pytest.skip(f"Fixture {FIXTURE} not found")
    return parse(FIXTURE)


@pytest.fixture(scope="module")
def plan(graph: BotGraph) -> TestPlan:
    return generate_plan(graph)


def test_plan_has_cases(plan: TestPlan) -> None:
    # The generator now emits only safe/runnable cases by default.
    # Deep menu paths, internal QR tokens, and live-agent handoff flows are skipped
    # until coverage/blocking reporting and stronger graph walking are implemented.
    assert 10 <= len(plan.cases) <= 300, (
        f"Unexpected case count: {len(plan.cases)}"
    )


def test_plan_bot_id_matches(plan: TestPlan, graph: BotGraph) -> None:
    assert plan.bot_id == graph.bot_id


def test_every_category_represented(plan: TestPlan) -> None:
    """At least one test from smoke, intent, quickreply — input and text are best-effort."""
    categories_seen = set()
    for case in plan.cases:
        categories_seen.add(case.id.split("-")[1])
    # These three must always exist
    for required in ("smoke", "intent", "quickreply"):
        assert required in categories_seen, f"Missing category: {required}"


def test_case_ids_are_unique(plan: TestPlan) -> None:
    ids = [c.id for c in plan.cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs present"


def test_every_case_has_steps(plan: TestPlan) -> None:
    for case in plan.cases:
        assert case.steps, f"{case.id} has no steps"


def test_every_case_starts_with_reset(plan: TestPlan) -> None:
    """All generated cases should begin with a reset_conversation action."""
    for case in plan.cases:
        assert case.steps[0].action == "reset_conversation", (
            f"{case.id} doesn't start with reset_conversation: "
            f"{[s.action for s in case.steps[:3]]}"
        )


def test_smoke_uses_quick_reply_when_welcome_has_language_buttons(
    plan: TestPlan,
) -> None:
    """DHL bot starts with English/Thai QR — smoke should click English."""
    smokes = [c for c in plan.cases if c.id.startswith("TC-smoke-")]
    assert smokes, "no smoke case produced"
    smoke = smokes[0]

    action_types = [s.action for s in smoke.steps]
    assert "click_quick_reply" in action_types, (
        f"expected smoke to click a language button, got actions={action_types}"
    )
    assert "send_text" not in action_types, (
        f"smoke should not send_text for a quick-reply welcome, got {action_types}"
    )

    qr_actions = [s for s in smoke.steps if s.action == "click_quick_reply"]
    label = (qr_actions[0].label or "").lower()
    assert "english" in label or "thai" in label


def test_smoke_falls_back_to_text_when_no_language_buttons() -> None:
    """Bots without language QR fall back to send_text('hi')."""
    from yellowtest.generate.rules import _smoke_tests, _IdCounter
    from yellowtest.models import BotGraph, Journey

    empty_graph = BotGraph(
        bot_id="x-empty",
        journeys=[
            Journey(
                _id="j1",
                slug="welcome",
                name="welcome",
                description="",
                start=None,
                step_slugs=[],
                defaultJourney=True,
            )
        ],
    )

    cases = _smoke_tests(empty_graph, _IdCounter())
    assert cases
    # reset + send_text + wait_message
    assert cases[0].steps[0].action == "reset_conversation"
    assert cases[0].steps[1].action == "send_text"
    assert cases[0].steps[1].value == "hi"


def test_intent_cases_match_attached_workflow_utterances(
    plan: TestPlan, graph: BotGraph
) -> None:
    """One intent case per utterance per resolvable intent."""
    journey_names = {j.name.lower() for j in graph.journeys}
    intent_cases = [c for c in plan.cases if c.id.startswith("TC-intent-")]

    expected_count = 0
    for intent in graph.intents:
        has_resolvable_target = any(
            wf_name.lower() in journey_names
            for wf_name in intent.attached_workflows.values()
        )
        if has_resolvable_target:
            expected_count += len(intent.utterances)

    assert len(intent_cases) == expected_count, (
        f"Expected {expected_count} intent cases, got {len(intent_cases)}"
    )


def test_intent_cases_bootstrap_past_language_selection(plan: TestPlan) -> None:
    """Intent tests click English first to get past the language gate."""
    intent_cases = [c for c in plan.cases if c.id.startswith("TC-intent-")]
    if not intent_cases:
        pytest.skip("no intent cases in plan")

    sample = intent_cases[0]
    action_types = [s.action for s in sample.steps]
    # Expect: reset, click_quick_reply (English), send_text (utterance), wait
    assert action_types[0] == "reset_conversation"
    assert "click_quick_reply" in action_types, (
        f"intent cases should click past language, got {action_types}"
    )
    assert "send_text" in action_types


def test_quickreply_cases_have_click_action(plan: TestPlan) -> None:
    qr_cases = [c for c in plan.cases if c.id.startswith("TC-quickreply-")]
    assert qr_cases
    for case in qr_cases:
        assert any(s.action == "click_quick_reply" for s in case.steps), (
            f"{case.id} has no click_quick_reply step"
        )


def test_no_case_references_missing_journey(plan: TestPlan, graph: BotGraph) -> None:
    journey_names = {j.name for j in graph.journeys}
    for case in plan.cases:
        assert case.journey in journey_names


def test_plan_serialises_to_yaml_cleanly(plan: TestPlan) -> None:
    import yaml

    dumped = yaml.safe_dump(plan.model_dump(mode="json"))
    loaded = yaml.safe_load(dumped)
    rebuilt = TestPlan(**loaded)
    assert len(rebuilt.cases) == len(plan.cases)
    assert rebuilt.cases[0].id == plan.cases[0].id


# =========================================================================
# Augment path — uses a fake provider, no real API calls
# =========================================================================


def test_augment_adds_extra_intent_cases(
    graph: BotGraph, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from yellowtest.generate import rules
    from yellowtest.generate.llm import augment as aug_mod

    class _FakeSettings:
        def __init__(self, cache_dir: Path) -> None:
            self.cache_dir = cache_dir

    monkeypatch.setattr(aug_mod, "get_settings", lambda: _FakeSettings(tmp_path))

    def fake_paraphrase(intent_name: str, seeds: list[str], n: int) -> list[str]:
        return [f"paraphrase {i} of {intent_name}" for i in range(n)]

    monkeypatch.setattr(rules, "paraphrase_utterances", fake_paraphrase)

    plan_plain = rules.generate_plan(graph, augment=False)
    plan_augmented = rules.generate_plan(
        graph, augment=True, paraphrases_per_intent=5
    )

    augmented = [c for c in plan_augmented.cases if "augmented" in c.tags]
    assert len(augmented) > 0
    assert len(plan_augmented.cases) > len(plan_plain.cases)

    for case in augmented:
        assert case.steps
        assert case.steps[0].action == "reset_conversation"


def test_augment_failure_does_not_break_plan(
    graph: BotGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yellowtest.generate import rules

    monkeypatch.setattr(rules, "paraphrase_utterances", lambda *a, **kw: [])

    plan = rules.generate_plan(graph, augment=True)
    assert len(plan.cases) > 0
    assert not any("augmented" in c.tags for c in plan.cases)