"""
Deterministic test-case generator.

Walks a BotGraph and emits TestCase objects for:
  - Bot entry smoke test
  - Each NLU intent (one case per training utterance)
  - Each quickReplies step (one case per option)
  - Each input step (name/email/phone) — happy path
  - Each text step — assertion that expected message surfaces

No LLM calls. Fully reproducible from a given BotGraph. Unreachable steps
are logged and skipped; the LLM augment pass will try to synthesise routes
to them later.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from yellowtest.generate.llm.augment import paraphrase_utterances
from yellowtest.models import (
    Action,
    BotGraph,
    Intent,
    Journey,
    Step,
    TestCase,
    TestPlan,
)

log = logging.getLogger(__name__)


# =========================================================================
# Entry point
# =========================================================================


def generate_plan(
    graph: BotGraph,
    version: str = "1",
    *,
    augment: bool = False,
    paraphrases_per_intent: int = 8,
) -> TestPlan:
    """
    Walk the graph and produce a test plan.

    Args:
        graph: parsed BotGraph
        version: version tag stored in the plan
        augment: if True, call the LLM to paraphrase intent utterances and
                 add those as extra intent test cases. Falls back to rules-only
                 if the LLM call fails.
        paraphrases_per_intent: how many paraphrases to request per intent
                                when augment=True
    """
    cases: list[TestCase] = []
    counter = _IdCounter()

    cases.extend(_smoke_tests(graph, counter))
    cases.extend(_intent_tests(graph, counter))
    if augment:
        cases.extend(
            _augmented_intent_tests(graph, counter, paraphrases_per_intent)
        )
    cases.extend(_quickreply_tests(graph, counter))
    cases.extend(_input_step_tests(graph, counter))
    cases.extend(_text_message_tests(graph, counter))

    log.info(
        "Generated %d test cases from %s (augment=%s)",
        len(cases),
        graph.bot_id,
        augment,
    )
    return TestPlan(bot_id=graph.bot_id, version=version, cases=cases)


# =========================================================================
# Helpers
# =========================================================================


@dataclass
class _IdCounter:
    """Generates stable TC-ids with per-category numbering."""
    counters: dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.counters = {}

    def next(self, category: str) -> str:
        n = self.counters.get(category, 0) + 1
        self.counters[category] = n
        return f"TC-{category}-{n:03d}"


def _truncate(text: str, n: int = 60) -> str:
    """Shorten a bot message for use in scenario descriptions."""
    text = (text or "").strip().replace("\n", " ")
    return text[: n - 1] + "…" if len(text) > n else text


def _first_non_empty_message(step: Step) -> str | None:
    """Return the first non-empty message from a step, if any."""
    for m in step.messages:
        if m.strip():
            return m
    return None


def _journey_for_step(graph: BotGraph, step: Step) -> Journey | None:
    return next((j for j in graph.journeys if j.id == step.journey_id), None)


def _intent_for_journey(graph: BotGraph, journey: Journey) -> Intent | None:
    """Find the NLU intent that triggers this journey, if any."""
    for intent in graph.intents:
        for _slug, workflow_name in intent.attached_workflows.items():
            if workflow_name.lower() == journey.name.lower():
                return intent
    return None


def _entry_utterance(graph: BotGraph, journey: Journey) -> str | None:
    """Get an utterance that would trigger this journey's intent, if any."""
    intent = _intent_for_journey(graph, journey)
    if intent and intent.utterances:
        return intent.utterances[0]
    return None


# =========================================================================
# Category 1: Smoke tests
# =========================================================================


def _smoke_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    """One test that exercises the bot's default entry path."""
    default = graph.default_journey
    if not default:
        return []

    # Grab first user-visible message from the welcome journey to assert on.
    welcome_assertion: str | None = None
    for slug in default.step_slugs:
        step = graph.step(slug)
        if step and step.type == "text":
            msg = _first_non_empty_message(step)
            if msg:
                welcome_assertion = msg
                break

    steps: list[Action] = [Action(action="send_text", value="hi")]
    if welcome_assertion:
        steps.append(
            Action(
                action="wait_message",
                contains=welcome_assertion[:40],  # partial match — tolerates variable interpolation
                assertion_mode="contains",
                timeout_s=15.0,
            )
        )
    return [
        TestCase(
            id=c.next("smoke"),
            scenario="Bot greets on 'hi'",
            journey=default.name,
            tags=["smoke", "onboarding"],
            steps=steps,
        )
    ]


# =========================================================================
# Category 2: Intent tests — one case per training utterance
# =========================================================================


def _intent_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    out: list[TestCase] = []
    for intent in graph.intents:
        # Find the journey the intent triggers
        target_journey: Journey | None = None
        for _slug, workflow_name in intent.attached_workflows.items():
            target_journey = graph.journey_by_name(workflow_name)
            if target_journey:
                break
        if not target_journey:
            log.debug("intent '%s' has no resolvable target journey", intent.name)
            continue

        # What does the target journey show first? Use for assertion.
        expected: str | None = None
        for slug in target_journey.step_slugs:
            step = graph.step(slug)
            if step:
                msg = _first_non_empty_message(step)
                if msg:
                    expected = msg
                    break

        for utterance in intent.utterances:
            steps: list[Action] = [Action(action="send_text", value=utterance)]
            if expected:
                steps.append(
                    Action(
                        action="wait_message",
                        contains=expected[:40],
                        assertion_mode="contains",
                        timeout_s=15.0,
                    )
                )
            out.append(
                TestCase(
                    id=c.next("intent"),
                    scenario=f"Intent '{intent.name}' triggered by: '{_truncate(utterance, 40)}'",
                    journey=target_journey.name,
                    tags=["intent", "nlu", intent.name.lower().replace(" ", "-")],
                    steps=steps,
                )
            )
    return out

# =========================================================================
# Category 2b: LLM-paraphrased intent tests
# =========================================================================


def _augmented_intent_tests(
    graph: BotGraph, c: _IdCounter, n_per_intent: int
) -> list[TestCase]:
    """
    For each intent with a resolvable target journey, ask the LLM to generate
    `n_per_intent` paraphrases of the seed utterances and emit one test case
    per paraphrase.

    Uses the same assertion as the deterministic intent tests — we're just
    testing whether the NLU classifies the paraphrase as the same intent.
    """
    out: list[TestCase] = []

    for intent in graph.intents:
        # Only augment intents that have a working workflow hook
        target_journey: Journey | None = None
        for _slug, workflow_name in intent.attached_workflows.items():
            target_journey = graph.journey_by_name(workflow_name)
            if target_journey:
                break
        if not target_journey:
            continue

        paraphrases = paraphrase_utterances(
            intent.name,
            seeds=intent.utterances,
            n=n_per_intent,
        )
        if not paraphrases:
            log.debug("no paraphrases generated for intent '%s'", intent.name)
            continue

        # Same expected-message pattern as _intent_tests
        expected: str | None = None
        for slug in target_journey.step_slugs:
            step = graph.step(slug)
            if step:
                msg = _first_non_empty_message(step)
                if msg:
                    expected = msg
                    break

        for paraphrase in paraphrases:
            steps: list[Action] = [Action(action="send_text", value=paraphrase)]
            if expected:
                steps.append(
                    Action(
                        action="wait_message",
                        contains=expected[:40],
                        assertion_mode="contains",
                        timeout_s=15.0,
                    )
                )
            out.append(
                TestCase(
                    id=c.next("augmented"),
                    scenario=(
                        f"Paraphrase of '{intent.name}': "
                        f"'{_truncate(paraphrase, 40)}'"
                    ),
                    journey=target_journey.name,
                    tags=[
                        "intent",
                        "nlu",
                        "augmented",
                        intent.name.lower().replace(" ", "-"),
                    ],
                    steps=steps,
                )
            )
    return out

# =========================================================================
# Category 3: Quick reply tests — one case per option
# =========================================================================


def _quickreply_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    out: list[TestCase] = []
    for step in graph.steps.values():
        if step.type != "quickReplies" or not step.quick_replies:
            continue

        journey = _journey_for_step(graph, step)
        if not journey:
            continue

        entry_utterance = _entry_utterance(graph, journey)
        # What does the bot show after clicking? Look at step.next
        next_step = graph.step(step.next) if step.next else None
        next_message = (
            _first_non_empty_message(next_step) if next_step else None
        )

        for option in step.quick_replies:
            steps: list[Action] = []

            # Seed the conversation if we know how
            if entry_utterance:
                steps.append(Action(action="send_text", value=entry_utterance))

            # Wait for the quick-reply prompt to appear
            if step.quick_replies_title:
                steps.append(
                    Action(
                        action="wait_message",
                        contains=step.quick_replies_title[:40],
                        assertion_mode="contains",
                        timeout_s=15.0,
                    )
                )

            # Click the option under test
            steps.append(
                Action(
                    action="click_quick_reply",
                    label=option.title,
                    timeout_s=10.0,
                )
            )

            # Verify we transitioned
            if next_message:
                steps.append(
                    Action(
                        action="wait_message",
                        contains=next_message[:40],
                        assertion_mode="contains",
                        timeout_s=15.0,
                    )
                )

            out.append(
                TestCase(
                    id=c.next("quickreply"),
                    scenario=f"Quick reply '{_truncate(option.title, 40)}' in {journey.name}",
                    journey=journey.name,
                    tags=["quick-reply", journey.slug],
                    steps=steps,
                )
            )
    return out


# =========================================================================
# Category 4: Input step tests (name / email / phone) — happy path
# =========================================================================


_HAPPY_INPUTS: dict[str, str] = {
    "name_step": "Test User",
    "email_step": "test@example.com",
    "phone_step": "+66812345678",  # Thai format, matches the DHL bot region
}


def _input_step_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    out: list[TestCase] = []
    for step in graph.steps.values():
        if step.type not in _HAPPY_INPUTS:
            continue

        journey = _journey_for_step(graph, step)
        if not journey:
            continue

        entry_utterance = _entry_utterance(graph, journey)
        prompt_msg = _first_non_empty_message(step)
        happy_input = _HAPPY_INPUTS[step.type]

        steps: list[Action] = []
        if entry_utterance:
            steps.append(Action(action="send_text", value=entry_utterance))
        if prompt_msg:
            steps.append(
                Action(
                    action="wait_message",
                    contains=prompt_msg[:40],
                    assertion_mode="contains",
                    timeout_s=15.0,
                )
            )
        steps.append(Action(action="send_text", value=happy_input))

        out.append(
            TestCase(
                id=c.next("input"),
                scenario=f"Input {step.type} with valid value in {journey.name}",
                journey=journey.name,
                tags=["input", step.type],
                steps=steps,
            )
        )
    return out


# =========================================================================
# Category 5: Text message surface tests
# =========================================================================


def _text_message_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    """
    For each text step in a journey reachable via an intent, emit a case
    that triggers the journey and asserts the message shows up. Only the
    first text step per journey is checked (deeper steps are transitive).
    """
    out: list[TestCase] = []
    seen_journeys: set[str] = set()

    for step in graph.steps.values():
        if step.type != "text":
            continue
        if step.journey_id in seen_journeys:
            continue

        journey = _journey_for_step(graph, step)
        if not journey:
            continue

        entry_utterance = _entry_utterance(graph, journey)
        if not entry_utterance:
            log.debug("no entry utterance for journey '%s' — skipping", journey.name)
            continue

        msg = _first_non_empty_message(step)
        if not msg:
            continue

        seen_journeys.add(step.journey_id)

        out.append(
            TestCase(
                id=c.next("text"),
                scenario=f"Text message surfaces in {journey.name}",
                journey=journey.name,
                tags=["text", "content", journey.slug],
                steps=[
                    Action(action="send_text", value=entry_utterance),
                    Action(
                        action="wait_message",
                        contains=msg[:40],
                        assertion_mode="contains",
                        timeout_s=15.0,
                    ),
                ],
            )
        )
    return out