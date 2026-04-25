"""
Deterministic test-case generator.

Walks a BotGraph and emits TestCase objects for:
  - Bot entry smoke test
  - Each NLU intent (one case per training utterance)
  - Each quickReplies option (one case per option, with path to reach it)
  - Each input step (name/email/phone) — happy path
  - Each text step — assertion that expected message surfaces

Uses the graph walker to compute conversational paths. Every generated
test case begins with a `reset_conversation` action so runs are independent.

No LLM calls in the base pipeline. Fully reproducible from a given BotGraph.
Unreachable steps are logged and skipped.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from yellowtest.generate.llm.augment import paraphrase_utterances
from yellowtest.generate.walker import PathStep, find_path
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
    """Walk the graph and produce a test plan."""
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
    """Shorten text for scenario descriptions."""
    text = (text or "").strip().replace("\n", " ")
    return text[: n - 1] + "…" if len(text) > n else text


def _first_non_empty_message(step: Step) -> str | None:
    """Return the first non-empty, user-facing message from a step."""
    for m in step.messages:
        snippet = m.strip()
        if _looks_like_user_text(snippet):
            return snippet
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


def _looks_like_user_text(text: str) -> bool:
    """
    Heuristic: user-facing bot text has whitespace or punctuation, and is
    longer than a typical variable key.

    Rejects strings like 'UC9ie3vDhblgqdOZZGQp7' that are clearly internal IDs.
    """
    if not text:
        return False

    if len(text) < 8:
        return False

    if " " in text or any(p in text for p in (".", ",", "?", "!", ":", ";", "\n")):
        return True

    return False


def _path_steps_to_actions(path_steps: list[PathStep]) -> list[Action]:
    """Convert walker PathSteps into executable test-plan Actions."""
    out: list[Action] = []

    for p in path_steps:
        if p.kind == "quick_reply":
            out.append(
                Action(
                    action="click_quick_reply",
                    label=p.label,
                    timeout_s=15.0,
                )
            )

        elif p.kind == "text_input":
            out.append(
                Action(
                    action="send_text",
                    value=p.value,
                    timeout_s=10.0,
                )
            )

        elif p.kind == "wait_message":
            if p.expected_contains and _is_safe_expected_message(p.expected_contains):
                out.append(
                    Action(
                        action="wait_message",
                        contains=p.expected_contains,
                        assertion_mode="contains",
                        timeout_s=15.0,
                    )
                )
            else:
                out.append(
                    Action(
                        action="wait_message",
                        assertion_mode="semantic",
                        expected_intent="Bot should send the expected path message",
                        timeout_s=15.0,
                    )
                )

    return out


def _reset_action() -> Action:
    """Prepend to every generated test so runs are independent."""
    return Action(action="reset_conversation", timeout_s=15.0)


def _semantic_wait(expected_intent: str, timeout_s: float = 30.0) -> Action:
    """
    Wait for any bot response.

    Used when the parsed graph cannot safely predict exact visible text.
    This is important for quick replies because Yellow.ai often routes through
    stepActionNodes/conditionalNodes before the real user-visible response.
    """
    return Action(
        action="wait_message",
        assertion_mode="semantic",
        expected_intent=expected_intent,
        timeout_s=timeout_s,
    )


def _contains_wait(text: str, timeout_s: float = 15.0) -> Action:
    """Wait for a specific visible text snippet."""
    return Action(
        action="wait_message",
        contains=text,
        assertion_mode="contains",
        timeout_s=timeout_s,
    )


def _is_safe_expected_message(text: str | None) -> bool:
    """
    Return False for known unsafe/generated/internal expectations.

    'Invalid Language selected' is a real text in the JSON, but it is not the
    correct post-click assertion for valid language quick replies because the
    live bot routes through language action/conditional logic first.
    """
    if not text:
        return False

    lowered = text.strip().lower()

    unsafe_fragments = (
        "invalid language selected",
    )

    if any(fragment in lowered for fragment in unsafe_fragments):
        return False

    return _looks_like_user_text(text)


# =========================================================================
# Category 1: Smoke tests
# =========================================================================


_LANGUAGE_BUTTON_HINTS = ("english", "thai")


def _smoke_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    """One smoke test exercising the bot's entry path."""
    default = graph.default_journey
    if not default:
        return []

    language_step = _find_welcome_language_qr(graph, default)

    if language_step is not None:
        return [_build_quick_reply_smoke(graph, default, language_step, c)]

    return [_build_text_smoke(graph, default, c)]


def _find_welcome_language_qr(graph: BotGraph, journey: Journey) -> Step | None:
    """Find a language-selection quick-reply step in the journey, if any."""
    for slug in journey.step_slugs:
        step = graph.step(slug)

        if step is None or step.type != "quickReplies":
            continue

        if not step.quick_replies:
            continue

        titles_lower = [opt.title.lower() for opt in step.quick_replies]

        if any(any(hint in title for hint in _LANGUAGE_BUTTON_HINTS) for title in titles_lower):
            return step

    return None


def _build_quick_reply_smoke(
    graph: BotGraph,
    journey: Journey,
    language_step: Step,
    c: _IdCounter,
) -> TestCase:
    """Smoke for a bot whose welcome flow is greeting + language quick replies."""
    english_option = next(
        (opt for opt in language_step.quick_replies if "english" in opt.title.lower()),
        language_step.quick_replies[0],
    )

    greeting_snippet = _first_welcome_snippet(graph, journey)

    steps: list[Action] = [_reset_action()]

    if greeting_snippet:
        steps.append(_contains_wait(greeting_snippet, timeout_s=30.0))
    else:
        steps.append(
            _semantic_wait(
                "Bot greets the user on load",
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
        _semantic_wait(
            "Bot responds after language selection",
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
    """Fallback smoke for bots without language quick replies on start."""
    greeting_snippet = _first_welcome_snippet(graph, journey)

    steps: list[Action] = [
        _reset_action(),
        Action(action="send_text", value="hi", timeout_s=10.0),
    ]

    if greeting_snippet:
        steps.append(_contains_wait(greeting_snippet, timeout_s=15.0))
    else:
        steps.append(
            _semantic_wait(
                "Bot greets the user",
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
    """First user-visible welcome text prefix, or None."""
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
    default = graph.default_journey

    for intent in graph.intents:
        target_journey: Journey | None = None

        for _slug, workflow_name in intent.attached_workflows.items():
            target_journey = graph.journey_by_name(workflow_name)

            if target_journey:
                break

        if not target_journey:
            log.debug("intent '%s' has no resolvable target journey", intent.name)
            continue

        expected = _first_assertable_message(graph, target_journey)

        for utterance in intent.utterances:
            steps: list[Action] = [_reset_action()]

            # Get past language selection if the bot has it.
            if default:
                steps.extend(_bootstrap_to_free_text(graph, default))

            steps.append(
                Action(
                    action="send_text",
                    value=utterance,
                    timeout_s=10.0,
                )
            )

            if expected and _is_safe_expected_message(expected):
                steps.append(_contains_wait(expected[:40], timeout_s=15.0))
            else:
                steps.append(
                    _semantic_wait(
                        f"Bot routes to {target_journey.name}",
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


def _bootstrap_to_free_text(graph: BotGraph, journey: Journey) -> list[Action]:
    """
    Return the actions needed to get past language selection and into a
    free-text-ready state. Empty list if the bot has no language gate.
    """
    lang_step = _find_welcome_language_qr(graph, journey)

    if not lang_step:
        return []

    english_option = next(
        (opt for opt in lang_step.quick_replies if "english" in opt.title.lower()),
        lang_step.quick_replies[0] if lang_step.quick_replies else None,
    )

    if not english_option:
        return []

    return [
        Action(
            action="click_quick_reply",
            label=english_option.title,
            timeout_s=15.0,
        ),
        _semantic_wait(
            "Bot should become ready after language selection",
            timeout_s=30.0,
        ),
    ]


def _first_assertable_message(graph: BotGraph, journey: Journey) -> str | None:
    """First safe user-visible text message in a journey we can assert on."""
    for slug in journey.step_slugs:
        step = graph.step(slug)

        if step is None:
            continue

        msg = _first_non_empty_message(step)

        if msg and _is_safe_expected_message(msg):
            return msg

    return None


# =========================================================================
# Category 2b: LLM-paraphrased intent tests
# =========================================================================


def _augmented_intent_tests(
    graph: BotGraph,
    c: _IdCounter,
    n_per_intent: int,
) -> list[TestCase]:
    out: list[TestCase] = []
    default = graph.default_journey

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

        expected = _first_assertable_message(graph, target_journey)

        for paraphrase in paraphrases:
            steps: list[Action] = [_reset_action()]

            if default:
                steps.extend(_bootstrap_to_free_text(graph, default))

            steps.append(
                Action(
                    action="send_text",
                    value=paraphrase,
                    timeout_s=10.0,
                )
            )

            if expected and _is_safe_expected_message(expected):
                steps.append(_contains_wait(expected[:40], timeout_s=15.0))
            else:
                steps.append(
                    _semantic_wait(
                        f"Bot routes to {target_journey.name}",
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
# Category 3: Quick reply tests — walker-driven
# =========================================================================


def _looks_like_internal_token(text: str | None) -> bool:
    """
    Detect Yellow/internal-looking IDs accidentally parsed as quick-reply titles.

    Examples observed from the DHL export:
      - krOmKNKVXmaxNldg7x1YV
      - 3wV8R0a8_322r81kcLS2K

    These are not user-visible buttons and should never become click labels.
    """
    if not text:
        return True

    stripped = text.strip()

    if len(stripped) >= 12 and " " not in stripped:
        has_lower = any(ch.islower() for ch in stripped)
        has_upper = any(ch.isupper() for ch in stripped)
        has_digit = any(ch.isdigit() for ch in stripped)
        has_symbol = any(ch in "_-" for ch in stripped)

        if has_lower and has_upper and (has_digit or has_symbol):
            return True

    return False


def _is_safe_quick_reply_label(label: str | None) -> bool:
    """Return True only for labels that look clickable/user-facing."""
    if not label:
        return False

    stripped = label.strip()

    if _looks_like_internal_token(stripped):
        return False

    if any(hint in stripped.lower() for hint in _LANGUAGE_BUTTON_HINTS):
        return True

    if " " in stripped:
        return True

    if any(ch in stripped for ch in ("?", "!", ".", ",", "(", ")", ":", ";", "/", "-")):
        return True

    if any(ord(ch) > 127 for ch in stripped):
        return True

    return False


def _is_live_reachable_path(path_actions: list[Action]) -> bool:
    """
    A quick-reply case is live-reachable if the walker produced an actual
    user-action path to the target step.

    For default/welcome quick replies, the path may be short.
    For deep quick replies, we expect onboarding/menu actions before the final click.
    """
    if not path_actions:
        return True

    return any(action.action in {"click_quick_reply", "send_text"} for action in path_actions)


def _quickreply_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    """
    Generate quick-reply tests using the walker.

    Current behavior:
      - Skip internal/non-visible token labels.
      - Use find_path(...) to reach the quick-reply step before clicking options.
      - Allow deep quick-reply cases when the walker can produce a user-action path.
      - Use semantic post-click assertion because exact next text can be unreliable
        through Yellow.ai stepAction/conditional routing.
    """
    out: list[TestCase] = []
    skipped_unreachable: list[str] = []
    skipped_internal: list[str] = []
    skipped_no_user_path: list[str] = []

    for step in graph.steps.values():
        if step.type != "quickReplies" or not step.quick_replies:
            continue

        journey = _journey_for_step(graph, step)

        if not journey:
            continue

        path = find_path(graph, step.slug)

        if path is None:
            skipped_unreachable.append(f"{journey.name}/{step.slug}")
            continue

        path_actions = _path_steps_to_actions(path.steps)

        if not _is_live_reachable_path(path_actions):
            skipped_no_user_path.append(f"{journey.name}/{step.slug}")
            continue

        for option in step.quick_replies:
            if not _is_safe_quick_reply_label(option.title):
                skipped_internal.append(f"{journey.name}/{step.slug}/{option.title}")
                continue

            steps: list[Action] = [_reset_action()]
            steps.extend(path_actions)

            steps.append(
                Action(
                    action="click_quick_reply",
                    label=option.title,
                    timeout_s=15.0,
                )
            )

            steps.append(
                _semantic_wait(
                    f"Bot responds after selecting quick reply '{option.title}'",
                    timeout_s=30.0,
                )
            )

            tags = ["quick-reply", journey.slug]
            if graph.default_journey and journey.id == graph.default_journey.id:
                tags.append("stable")
            else:
                tags.append("deep")

            out.append(
                TestCase(
                    id=c.next("quickreply"),
                    scenario=f"Quick reply '{_truncate(option.title, 40)}' in {journey.name}",
                    journey=journey.name,
                    tags=tags,
                    steps=steps,
                )
            )

    if skipped_internal:
        log.info(
            "skipped %d internal/non-visible QR option(s): %s",
            len(skipped_internal),
            ", ".join(skipped_internal[:5])
            + ("..." if len(skipped_internal) > 5 else ""),
        )

    if skipped_no_user_path:
        log.info(
            "skipped %d QR step(s) without user-action path: %s",
            len(skipped_no_user_path),
            ", ".join(skipped_no_user_path[:5])
            + ("..." if len(skipped_no_user_path) > 5 else ""),
        )

    if skipped_unreachable:
        log.info(
            "skipped %d unreachable QR step(s): %s",
            len(skipped_unreachable),
            ", ".join(skipped_unreachable[:5])
            + ("..." if len(skipped_unreachable) > 5 else ""),
        )

    return out


# =========================================================================
# Category 4: Input step tests — walker-driven
# =========================================================================


_HAPPY_INPUTS: dict[str, str] = {
    "name_step": "Test User",
    "email_step": "test@example.com",
    "phone_step": "+66812345678",
}


def _is_live_agent_or_handoff_journey(journey: Journey) -> bool:
    """
    Live-agent / Salesforce handoff flows are dynamic.

    They can depend on:
      - agent availability
      - queue state
      - backend routing
      - CRM/Salesforce availability
      - business hours

    For autonomous generated testing, these should not be treated as normal
    deterministic input flows yet. Later we should report them as
    "blocked / needs validation" instead of failing the suite.
    """
    haystack = f"{journey.name} {journey.slug} {journey.description}".lower()

    handoff_terms = (
        "live agent",
        "live_agent",
        "salesforce",
        "agent handoff",
        "handoff",
    )

    return any(term in haystack for term in handoff_terms)


def _input_step_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    """
    Generate happy-path input tests for deterministic bot-owned input steps.

    Important:
    - Do not generate normal input tests for live-agent / Salesforce handoff
      journeys yet. Those are dynamic and should become "blocked/needs-data"
      report entries later.
    - Do not assert exact input prompt text too aggressively. Bot JSON wording
      can differ from the live widget wording, e.g. JSON says
      "Can you please share your name?" while live UI says
      "What name do you go by?✍".
    """
    out: list[TestCase] = []
    skipped_handoff: list[str] = []

    for step in graph.steps.values():
        if step.type not in _HAPPY_INPUTS:
            continue

        journey = _journey_for_step(graph, step)

        if not journey:
            continue

        if _is_live_agent_or_handoff_journey(journey):
            skipped_handoff.append(f"{journey.name}/{step.slug}")
            continue

        path = find_path(graph, step.slug)

        if path is None:
            log.debug("unreachable input step %s in %s", step.slug, journey.name)
            continue

        happy_input = _HAPPY_INPUTS[step.type]

        steps: list[Action] = [_reset_action()]
        steps.extend(_path_steps_to_actions(path.steps))

        # Wait for the bot to be in an input-ready state.
        # Use semantic instead of exact prompt text to avoid brittle failures
        # when exported JSON text differs from live bot text.
        steps.append(
            _semantic_wait(
                f"Bot should ask for {step.type} input",
                timeout_s=30.0,
            )
        )

        steps.append(
            Action(
                action="send_text",
                value=happy_input,
                timeout_s=10.0,
            )
        )

        steps.append(
            _semantic_wait(
                f"Bot should continue after valid {step.type} input",
                timeout_s=30.0,
            )
        )

        out.append(
            TestCase(
                id=c.next("input"),
                scenario=f"Input {step.type} with valid value in {journey.name}",
                journey=journey.name,
                tags=["input", step.type],
                steps=steps,
            )
        )

    if skipped_handoff:
        log.info(
            "skipped %d live-agent/handoff input step(s): %s",
            len(skipped_handoff),
            ", ".join(skipped_handoff[:5])
            + ("..." if len(skipped_handoff) > 5 else ""),
        )

    return out


# =========================================================================
# Category 5: Text message surface tests — stable/default only for now
# =========================================================================


def _text_message_tests(graph: BotGraph, c: _IdCounter) -> list[TestCase]:
    """
    Generate stable text/content tests.

    Important:
    Deep journey content tests are NOT safe yet because the current walker can
    identify target text steps from the JSON, but it does not always produce a
    live-reachable user path through onboarding, name capture, menus, submenus,
    and conditionals.

    Example observed:
      Generated case expected Service Point / Claim / Our Service content,
      but the live bot was still at welcome -> English -> name prompt.

    Until the walker is upgraded, only assert text in the default/welcome
    journey where we know the bot naturally lands.
    """
    out: list[TestCase] = []

    default = graph.default_journey
    if not default:
        return out

    for slug in default.step_slugs:
        step = graph.step(slug)

        if step is None or step.type != "text":
            continue

        msg = _first_non_empty_message(step)

        if not msg or not _is_safe_expected_message(msg):
            continue

        steps: list[Action] = [
            _reset_action(),
            _contains_wait(msg[:40], timeout_s=30.0),
        ]

        out.append(
            TestCase(
                id=c.next("text"),
                scenario="Default welcome text surfaces",
                journey=default.name,
                tags=["text", "content", default.slug, "stable"],
                steps=steps,
            )
        )

        # One stable text case is enough until deep graph walking is fixed.
        break

    return out
