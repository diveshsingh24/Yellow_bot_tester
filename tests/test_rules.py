"""
Acceptance tests for the deterministic test-case generator.

Given the real DHL bot JSON, the generator should produce a sensible,
stable test plan that we can sanity-check by shape and sample content.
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
    # We expect somewhere between 50 and 300 cases for a bot this size.
    assert 50 <= len(plan.cases) <= 300, (
        f"Unexpected case count: {len(plan.cases)}"
    )


def test_plan_bot_id_matches(plan: TestPlan, graph: BotGraph) -> None:
    assert plan.bot_id == graph.bot_id


def test_every_category_represented(plan: TestPlan) -> None:
    """At least one test from each generator category exists."""
    categories_seen = set()
    for case in plan.cases:
        # TC-{category}-{nnn}
        categories_seen.add(case.id.split("-")[1])
    expected = {"smoke", "intent", "quickreply", "input", "text"}
    missing = expected - categories_seen
    assert not missing, f"Missing categories: {missing}"


def test_case_ids_are_unique(plan: TestPlan) -> None:
    ids = [c.id for c in plan.cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs present"


def test_every_case_has_steps(plan: TestPlan) -> None:
    for case in plan.cases:
        assert case.steps, f"{case.id} has no steps"


def test_smoke_test_fires_hi(plan: TestPlan) -> None:
    smokes = [c for c in plan.cases if c.id.startswith("TC-smoke-")]
    assert smokes
    first_step = smokes[0].steps[0]
    assert first_step.action == "send_text"
    assert first_step.value.lower() == "hi"


def test_intent_cases_match_attached_workflow_utterances(
    plan: TestPlan, graph: BotGraph
) -> None:
    """
    Every intent that has both utterances AND a resolvable attached workflow
    should produce exactly one test case per utterance.
    Intents without attached workflows (like 'talk to agent' in the DHL bot)
    are intentionally skipped — they'd have nowhere to route to.
    """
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
        f"Expected {expected_count} intent cases (sum of utterances across "
        f"intents with resolvable targets), got {len(intent_cases)}"
    )


def test_quickreply_cases_have_click_action(plan: TestPlan) -> None:
    qr_cases = [c for c in plan.cases if c.id.startswith("TC-quickreply-")]
    assert qr_cases
    for case in qr_cases:
        assert any(s.action == "click_quick_reply" for s in case.steps), (
            f"{case.id} has no click_quick_reply step"
        )


def test_input_cases_exist_for_all_input_types(plan: TestPlan) -> None:
    input_cases = [c for c in plan.cases if c.id.startswith("TC-input-")]
    tags_seen = {tag for c in input_cases for tag in c.tags}
    # DHL bot has name, email, phone steps
    for expected_type in ("name_step", "email_step", "phone_step"):
        assert expected_type in tags_seen, (
            f"No input cases generated for {expected_type}"
        )


def test_no_case_references_missing_journey(plan: TestPlan, graph: BotGraph) -> None:
    journey_names = {j.name for j in graph.journeys}
    for case in plan.cases:
        assert case.journey in journey_names, (
            f"{case.id} references unknown journey '{case.journey}'"
        )


def test_plan_serialises_to_yaml_cleanly(plan: TestPlan) -> None:
    """Plan can round-trip through YAML without loss — proves it's shape-clean."""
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
    """When augment=True, we get extra test cases tagged 'augmented'."""
    from yellowtest.generate import rules
    from yellowtest.generate.llm import augment as aug_mod

    # Isolate the cache so test runs don't bleed into each other
    class _FakeSettings:
        def __init__(self, cache_dir: Path) -> None:
            self.cache_dir = cache_dir

    monkeypatch.setattr(aug_mod, "get_settings", lambda: _FakeSettings(tmp_path))

    # Fake paraphrase function — no real LLM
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

    # Every augmented case should have an intent-flavoured test structure
    for case in augmented:
        assert case.steps, f"{case.id} has no steps"
        assert case.steps[0].action == "send_text"


def test_augment_failure_does_not_break_plan(
    graph: BotGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If paraphrase_utterances returns [] (API error), generation still succeeds."""
    from yellowtest.generate import rules

    monkeypatch.setattr(
        rules, "paraphrase_utterances", lambda *a, **kw: []
    )

    plan = rules.generate_plan(graph, augment=True)
    assert len(plan.cases) > 0
    assert not any("augmented" in c.tags for c in plan.cases)    