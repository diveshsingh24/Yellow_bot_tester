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


def _looks_like_user_text(text: str) -> bool:
    """
    Heuristic: user-facing bot text has whitespace or punctuation, and is
    longer than a typical variable key. Rejects strings like
    'UC9ie3vDhblgqdOZZGQp7' that are clearly internal IDs.
    """
    if not text:
        return False
    if len(text) < 8:
        return False
    if " " in text or any(p in text for p in (".", ",", "?", "!", ":", ";", "\n")):
        return True
    return False


# =========================================================================
# Category 1: Smoke tests
# =========================================================================


# Language buttons the welcome flow commonly uses.
_LANGUAGE_BUTTON_HINTS = ("english", "thai")


def _smoke_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    """
    Produce one smoke test that exercises the bot's entry path.

    Strategy:
      1. If the default journey's welcome flow exposes language quick replies
         (e.g. English / Thai), generate a quick-reply-driven smoke:
             open -> wait for greeting -> click 'English' -> assert any reply
         This matches bots like DHL Thailand that start with a launcher +
         language prompt, where typing 'hi' is not the intended interaction.

      2. Otherwise fall back to the generic text-driven smoke:
             open -> send_text('hi') -> assert greeting
    """
    default = graph.default_journey
    if not default:
        return []

    language_step = _find_welcome_language_qr(graph, default)

    if language_step is not None:
        return [_build_quick_reply_smoke(graph, default, language_step, c)]

    return [_build_text_smoke(graph, default, c)]


def _find_welcome_language_qr(graph: BotGraph, journey: Journey) -> Step | None:
    """
    Look through the default journey's steps for a quickReplies step whose
    options include a language-selection button (English / Thai / etc).
    Returns the first such step, or None if the bot doesn't start this way.
    """
    for slug in journey.step_slugs:
        step = graph.step(slug)
        if step is None or step.type != "quickReplies":
            continue
        if not step.quick_replies:
            continue
        titles_lower = [opt.title.lower() for opt in step.quick_replies]
        if any(any(hint in t for hint in _LANGUAGE_BUTTON_HINTS) for t in titles_lower):
            return step
    return None


def _build_quick_reply_smoke(
    graph: BotGraph, journey: Journey, language_step: Step, c: _IdCounter
) -> TestCase:
    """Smoke for a bot whose welcome flow is greeting + language quick replies."""
    english_option = next(
        (
            opt
            for opt in language_step.quick_replies
            if "english" in opt.title.lower()
        ),
        language_step.quick_replies[0],
    )

    greeting_snippet = _first_welcome_snippet(graph, journey)

    steps: list[Action] = []

    if greeting_snippet:
        steps.append(
            Action(
                action="wait_message",
                contains=greeting_snippet,
                assertion_mode="contains",
                timeout_s=30.0,
            )
        )
    else:
        steps.append(
            Action(
                action="wait_message",
                assertion_mode="semantic",
                expected_intent="Bot greets the user on load",
                timeout_s=30.0,
            )
        )

    steps.append(
        Action(
            action="click_quick_reply",
            label=english_option.title,
            timeout_s=15.0,
        )
    )

    steps.append(
        Action(
            action="wait_message",
            assertion_mode="semantic",
            expected_intent="Bot responds after language selection",
            timeout_s=30.0,
        )
    )

    return TestCase(
        id=c.next("smoke"),
        scenario=f"Welcome -> select '{english_option.title}'",
        journey=journey.name,
        tags=["smoke", "onboarding", "language"],
        steps=steps,
    )


def _build_text_smoke(graph: BotGraph, journey: Journey, c: _IdCounter) -> TestCase:
    """
    Smoke for a bot without language quick replies on start.
    Falls back to the legacy 'send hi, expect greeting' pattern.
    """
    greeting_snippet = _first_welcome_snippet(graph, journey)

    steps: list[Action] = [Action(action="send_text", value="hi")]
    if greeting_snippet:
        steps.append(
            Action(
                action="wait_message",
                contains=greeting_snippet,
                assertion_mode="contains",
                timeout_s=15.0,
            )
        )
    else:
        steps.append(
            Action(
                action="wait_message",
                assertion_mode="semantic",
                expected_intent="Bot greets the user",
                timeout_s=15.0,
            )
        )
    return TestCase(
        id=c.next("smoke"),
        scenario="Bot greets on 'hi'",
        journey=journey.name,
        tags=["smoke", "onboarding"],
        steps=steps,
    )


def _first_welcome_snippet(graph: BotGraph, journey: Journey) -> str | None:
    """
    Return a short, non-templatey prefix of the first user-visible welcome
    message in the journey, or None if we can't find one.
    """
    for slug in journey.step_slugs:
        step = graph.step(slug)
        if step is None or step.type != "text":
            continue
        for msg in step.messages:
            snippet = msg.strip()
            if _looks_like_user_text(snippet):
                return snippet[:40]
    return None


# =========================================================================
# Category 2: Intent tests — one case per training utterance
# =========================================================================


def _intent_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    out: list[TestCase] = []
    for intent in graph.intents:
        target_journey: Journey | None = None
        for _slug, workflow_name in intent.attached_workflows.items():
            target_journey = graph.journey_by_name(workflow_name)
            if target_journey:
                break
        if not target_journey:
            log.debug("intent '%s' has no resolvable target journey", intent.name)
            continue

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
    """
    out: list[TestCase] = []

    for intent in graph.intents:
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
        next_step = graph.step(step.next) if step.next else None
        next_message = (
            _first_non_empty_message(next_step) if next_step else None
        )

        for option in step.quick_replies:
            steps: list[Action] = []

            if entry_utterance:
                steps.append(Action(action="send_text", value=entry_utterance))

            if step.quick_replies_title:
                steps.append(
                    Action(
                        action="wait_message",
                        contains=step.quick_replies_title[:40],
                        assertion_mode="contains",
                        timeout_s=15.0,
                    )
                )

            steps.append(
                Action(
                    action="click_quick_reply",
                    label=option.title,
                    timeout_s=10.0,
                )
            )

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
    "phone_step": "+66812345678",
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
    that triggers the journey and asserts the message shows up.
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