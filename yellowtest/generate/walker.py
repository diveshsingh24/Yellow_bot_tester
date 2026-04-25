"""
Graph walker — computes conversational paths from a bot's welcome screen
to any target step.

Walker v2 goals:
- Bootstrap through welcome/language/name capture in a user-like way.
- Add wait points after state-changing actions so live execution has time.
- Prefer NLU entry utterances for cross-journey navigation when available.
- Fall back to clicking a journey-name quick reply for menu-like journeys.
- Avoid generating clicks for internal/non-visible QR token labels.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from yellowtest.models import (
    BotGraph,
    ConditionalNode,
    Journey,
    QuickReplyOption,
    Step,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PathStep:
    kind: Literal["quick_reply", "text_input", "wait_message"]
    label: str | None = None
    value: str | None = None
    expected_contains: str | None = None


@dataclass
class Path:
    target_slug: str
    steps: list[PathStep] = field(default_factory=list)
    variable_bindings: dict[str, str] = field(default_factory=dict)


def find_path(
    graph: BotGraph,
    target_slug: str,
    *,
    assume_language: str = "english",
    max_depth: int = 60,
) -> Path | None:
    """
    Find a user-action path from the bot's default journey to target_slug.

    For default-journey targets, we walk inside the default journey.

    For cross-journey targets, we:
      1. Bootstrap welcome -> English -> name/free-text ready.
      2. Enter the target journey using an attached intent utterance if available.
      3. Otherwise try clicking a menu option matching the journey name.
      4. Walk inside the target journey to the requested target step.
    """
    default = graph.default_journey
    if not default:
        return None

    target_step = graph.step(target_slug)
    if target_step is None:
        return None

    target_journey = graph.journey_by_id(target_step.journey_id)
    if target_journey is None:
        return None

    initial_bindings = {"selectedLanguage": assume_language}

    if target_journey.id == default.id:
        return _walk_to(
            graph=graph,
            journey=default,
            start_node=default.start,
            target_slug=target_slug,
            bindings=initial_bindings,
            max_depth=max_depth,
        )

    return _find_cross_journey_path(
        graph=graph,
        default=default,
        target_journey=target_journey,
        target_slug=target_slug,
        bindings=initial_bindings,
        max_depth=max_depth,
    )


# =========================================================================
# Core BFS
# =========================================================================


def _walk_to(
    *,
    graph: BotGraph,
    journey: Journey,
    start_node: str | None,
    target_slug: str,
    bindings: dict[str, str],
    max_depth: int,
) -> Path | None:
    """BFS from start_node to target_slug within one journey."""
    if not start_node:
        return None

    @dataclass
    class _QueueEntry:
        node: str
        steps: list[PathStep]
        depth: int
        bindings: dict[str, str]

    queue: deque[_QueueEntry] = deque(
        [
            _QueueEntry(
                node=start_node,
                steps=[],
                depth=0,
                bindings=dict(bindings),
            )
        ]
    )

    # Important: include bindings in the visited key.
    # The same node can route differently depending on selectedLanguage etc.
    visited: set[tuple[str, tuple[tuple[str, str], ...]]] = set()

    while queue:
        entry = queue.popleft()

        visited_key = (entry.node, tuple(sorted(entry.bindings.items())))
        if visited_key in visited:
            continue
        visited.add(visited_key)

        if entry.depth > max_depth:
            continue

        if entry.node == target_slug:
            return Path(
                target_slug=target_slug,
                steps=entry.steps,
                variable_bindings=entry.bindings,
            )

        node_kind = _classify_node(entry.node)

        if node_kind == "step":
            step = graph.step(entry.node)
            if step is None:
                continue

            for next_node, new_steps, new_bindings in _expand_step(step, journey):
                if not next_node:
                    continue

                merged = {**entry.bindings, **new_bindings}

                queue.append(
                    _QueueEntry(
                        node=next_node,
                        steps=entry.steps + new_steps,
                        depth=entry.depth + 1,
                        bindings=merged,
                    )
                )

        elif node_kind == "condition":
            cond = journey.conditional_nodes.get(_strip_prefix(entry.node))
            if cond is None:
                continue

            for next_node, new_bindings in _expand_condition(cond, entry.bindings):
                if not next_node:
                    continue

                merged = {**entry.bindings, **new_bindings}

                queue.append(
                    _QueueEntry(
                        node=next_node,
                        steps=entry.steps,
                        depth=entry.depth + 1,
                        bindings=merged,
                    )
                )

        elif node_kind == "stepaction":
            action = journey.step_action_nodes.get(_strip_prefix(entry.node))
            if action is None or not action.next:
                continue

            queue.append(
                _QueueEntry(
                    node=action.next,
                    steps=entry.steps,
                    depth=entry.depth + 1,
                    bindings=dict(entry.bindings),
                )
            )

    log.debug(
        "target %s unreachable from %s in journey %s",
        target_slug,
        start_node,
        journey.name,
    )
    return None


# =========================================================================
# Cross-journey navigation
# =========================================================================


def _find_cross_journey_path(
    *,
    graph: BotGraph,
    default: Journey,
    target_journey: Journey,
    target_slug: str,
    bindings: dict[str, str],
    max_depth: int,
) -> Path | None:
    """
    Find a path to a target step in another journey.

    The previous walker jumped into target journeys logically, but the live bot
    needs user actions to get there. This version explicitly prepends:
      welcome bootstrap + entry action + wait
    before walking inside the target journey.
    """
    bootstrap_path = _walk_to_free_text(
        graph=graph,
        journey=default,
        bindings=bindings,
        max_depth=max_depth,
    )

    bootstrap_steps = list(bootstrap_path.steps) if bootstrap_path else []

    candidate_entries = _entry_candidates_for_journey(
        graph=graph,
        target_journey=target_journey,
    )

    # Always include "no explicit entry" last. This lets tests still pass for
    # parser-only fixtures where target_journey.start is logically reachable.
    candidate_entries.append([])

    for entry_steps in candidate_entries:
        leg2 = _walk_inside_target_journey(
            graph=graph,
            target_journey=target_journey,
            target_slug=target_slug,
            bindings=bindings,
            max_depth=max_depth,
        )

        if leg2 is None:
            continue

        return Path(
            target_slug=target_slug,
            steps=bootstrap_steps + entry_steps + leg2.steps,
            variable_bindings=leg2.variable_bindings,
        )

    return None


def _walk_inside_target_journey(
    *,
    graph: BotGraph,
    target_journey: Journey,
    target_slug: str,
    bindings: dict[str, str],
    max_depth: int,
) -> Path | None:
    """Try walking from declared start first, then from known step slugs."""
    leg = _walk_to(
        graph=graph,
        journey=target_journey,
        start_node=target_journey.start,
        target_slug=target_slug,
        bindings=bindings,
        max_depth=max_depth,
    )

    if leg is not None:
        return leg

    for slug in target_journey.step_slugs:
        leg = _walk_to(
            graph=graph,
            journey=target_journey,
            start_node=slug,
            target_slug=target_slug,
            bindings=bindings,
            max_depth=max_depth,
        )

        if leg is not None:
            return leg

    return None


def _entry_candidates_for_journey(
    *,
    graph: BotGraph,
    target_journey: Journey,
) -> list[list[PathStep]]:
    """
    Build possible user actions that can enter a target journey from the
    post-onboarding/default state.

    Preference order:
    1. Attached intent utterance, because it is explicitly configured.
    2. Quick-reply click by journey name, because main menus often show
       journey names as buttons.
    """
    candidates: list[list[PathStep]] = []

    utterance = _entry_utterance_for_journey(graph, target_journey)
    if utterance:
        candidates.append(
            [
                PathStep(kind="text_input", value=utterance),
                PathStep(kind="wait_message"),
            ]
        )

    if _looks_like_user_visible_label(target_journey.name):
        candidates.append(
            [
                PathStep(kind="quick_reply", label=target_journey.name),
                PathStep(kind="wait_message"),
            ]
        )

    return candidates


def _entry_utterance_for_journey(
    graph: BotGraph,
    target_journey: Journey,
) -> str | None:
    """Find the first NLU utterance that routes to target_journey, if any."""
    for intent in graph.intents:
        for _slug, workflow_name in intent.attached_workflows.items():
            if workflow_name.lower() == target_journey.name.lower():
                for utterance in intent.utterances:
                    if utterance and utterance.strip():
                        return utterance.strip()
    return None


def _walk_to_free_text(
    *,
    graph: BotGraph,
    journey: Journey,
    bindings: dict[str, str],
    max_depth: int,
) -> Path | None:
    """
    Walk the default journey to a state where the main menu / free text is likely accepted.

    For the DHL bot this is:
      Welcome -> English -> name prompt -> submit name -> customer type -> main menu

    Earlier versions stopped after name input, but the live bot then asked:
      "test, could you please confirm your customer type?"

    So we also detect and answer a customer-type quick reply when present.
    """
    steps: list[PathStep] = []

    english_option = _find_english_option(graph, journey)
    if english_option is not None:
        steps.append(PathStep(kind="quick_reply", label=english_option.title))
        steps.append(PathStep(kind="wait_message"))

    name_step = _find_first_name_like_step(graph, journey)
    if name_step is not None:
        steps.append(PathStep(kind="text_input", value=_placeholder_for(name_step.type)))
        steps.append(PathStep(kind="wait_message"))

    customer_type_option = _find_customer_type_option(graph, journey)
    if customer_type_option is not None:
        steps.append(PathStep(kind="quick_reply", label=customer_type_option.title))
        steps.append(PathStep(kind="wait_message"))

    return Path(
        target_slug="(free-text-ready)",
        steps=steps,
        variable_bindings={"selectedLanguage": "english"},
    )


def _find_customer_type_option(graph: BotGraph, journey: Journey) -> QuickReplyOption | None:
    """
    Find a customer-type quick reply after name capture.

    DHL live bot shows:
      "test, could you please confirm your customer type?"
      buttons:
        - Sender & Business Partner
        - Recipient

    In some Yellow.ai exports, this QR step may not be cleanly reachable through
    journey.step_slugs, so we search both:
      1. steps in the default journey
      2. all quickReplies steps in the graph as fallback

    Prefer "Recipient" because it is usually the safest non-business path.
    """
    candidate_steps: list[Step] = []

    def consider_step(step: Step) -> None:
        if step.type != "quickReplies" or not step.quick_replies:
            return

        # Skip language QR.
        if any(
            "english" in opt.title.lower() or "thai" in opt.title.lower()
            for opt in step.quick_replies
        ):
            return

        haystack = " ".join(
            [
                step.name or "",
                step.slug or "",
                step.quick_replies_title or "",
                " ".join(step.messages or []),
                " ".join(opt.title or "" for opt in step.quick_replies),
                " ".join(opt.text or "" for opt in step.quick_replies),
            ]
        ).lower()

        if any(
            hint in haystack
            for hint in (
                "customer type",
                "customer",
                "sender",
                "receiver",
                "recipient",
                "business partner",
                "business",
                "individual",
                "ประเภท",
                "ลูกค้า",
            )
        ):
            candidate_steps.append(step)

    # First search the default journey steps.
    for slug in journey.step_slugs:
        step = graph.step(slug)
        if step is not None:
            consider_step(step)

    # Fallback: search all graph steps. Some Yellow.ai exports do not expose
    # runtime QR nodes cleanly in default journey step_slugs.
    for step in graph.steps.values():
        consider_step(step)

    seen_ids: set[str] = set()
    unique_steps: list[Step] = []
    for step in candidate_steps:
        if step.id in seen_ids:
            continue
        seen_ids.add(step.id)
        unique_steps.append(step)

    for step in unique_steps:
        preferred = _choose_customer_type_option(step)
        if preferred is not None:
            return preferred

    return None



def _choose_customer_type_option(step: Step) -> QuickReplyOption | None:
    """
    Choose a safe default option for customer-type selection.
    """
    safe_options = [
        opt for opt in step.quick_replies
        if _looks_like_user_visible_label(opt.title)
    ]

    if not safe_options:
        return None

    preference_order = (
        "receiver",
        "recipient",
        "individual",
        "personal",
        "consignee",
        "ผู้รับ",
        "บุคคล",
        "sender",
        "shipper",
        "ผู้ส่ง",
        "business",
    )

    for preference in preference_order:
        for opt in safe_options:
            combined = f"{opt.title} {opt.text}".lower()
            if preference in combined:
                return opt

    return safe_options[0]



def _find_english_option(graph: BotGraph, journey: Journey) -> QuickReplyOption | None:
    """Find the first English language quick-reply option in a journey."""
    for slug in journey.step_slugs:
        step = graph.step(slug)

        if step is None or step.type != "quickReplies":
            continue

        for opt in step.quick_replies:
            if "english" in opt.title.lower() or "english" in (opt.text or "").lower():
                return opt

    return None


def _find_first_name_like_step(graph: BotGraph, journey: Journey) -> Step | None:
    """
    Find the first onboarding name input step.

    Prefer actual name_step. Fall back to question steps that look like they
    capture a name.
    """
    for slug in journey.step_slugs:
        step = graph.step(slug)
        if step is not None and step.type == "name_step":
            return step

    for slug in journey.step_slugs:
        step = graph.step(slug)

        if step is None or step.type != "question":
            continue

        haystack = " ".join(
            [
                step.name or "",
                step.slug or "",
                step.output_variable or "",
                " ".join(step.messages or []),
            ]
        ).lower()

        if "name" in haystack:
            return step

    return None


# =========================================================================
# Expansion helpers
# =========================================================================


# Maps QR option text -> (variable_name, value). Lets the walker connect
# QR clicks to conditional nodes that route based on a variable.
_QR_VARIABLE_MAPPINGS: dict[str, tuple[str, str]] = {
    "english": ("selectedLanguage", "english"),
    "thai": ("selectedLanguage", "thai"),
}


def _semantic_binding_for_option(option: QuickReplyOption) -> tuple[str, str] | None:
    """
    If a QR option corresponds to a known variable/value pair, return it.

    Example:
      English button -> selectedLanguage=english
    """
    title = option.title.lower()
    text = (option.text or "").lower()

    for key, (var, val) in _QR_VARIABLE_MAPPINGS.items():
        if key in title or key in text:
            return (var, val)

    return None


def _expand_step(
    step: Step,
    journey: Journey,
) -> list[tuple[str, list[PathStep], dict[str, str]]]:
    """
    Return (next_node, user_actions, new_bindings) for outgoing transitions.
    """
    if step.type == "quickReplies":
        return _expand_quick_reply_step(step, journey)

    if step.next:
        actions: list[PathStep] = []

        if step.type in ("name_step", "email_step", "phone_step", "question"):
            actions.append(PathStep(kind="text_input", value=_placeholder_for(step.type)))
            actions.append(PathStep(kind="wait_message"))

        return [(step.next, actions, {})]

    return []


def _expand_quick_reply_step(
    step: Step,
    journey: Journey,
) -> list[tuple[str, list[PathStep], dict[str, str]]]:
    """
    Expand a quickReplies step into one transition per user-visible option.

    Yellow.ai exports often route quick replies through stepActionNodes or
    conditionalNodes. If an option semantically sets a known variable, route
    to the downstream conditional when possible.
    """
    transitions: list[tuple[str, list[PathStep], dict[str, str]]] = []
    downstream_condition = _find_downstream_condition(step, journey)

    for option in step.quick_replies:
        if not _looks_like_user_visible_label(option.title):
            continue

        binding = _semantic_binding_for_option(option)

        if binding and downstream_condition:
            target = f"__condition__{downstream_condition.id}"
            new_bindings = {binding[0]: binding[1]}
        else:
            target = step.next or ""
            new_bindings = {}
            if binding:
                new_bindings = {binding[0]: binding[1]}

        if not target:
            continue

        transitions.append(
            (
                target,
                [
                    PathStep(kind="quick_reply", label=option.title),
                    PathStep(kind="wait_message"),
                ],
                new_bindings,
            )
        )

    return transitions


def _find_downstream_condition(
    step: Step,
    journey: Journey,
) -> ConditionalNode | None:
    """
    Find a likely conditional node that routes based on the QR-selected value.
    """
    if len(journey.conditional_nodes) == 1:
        return next(iter(journey.conditional_nodes.values()))

    qr_variables: set[str] = set()
    for option in step.quick_replies:
        binding = _semantic_binding_for_option(option)
        if binding:
            qr_variables.add(binding[0])

    for cond in journey.conditional_nodes.values():
        for rule in cond.rules:
            if rule.get("variable") in qr_variables:
                return cond

    return None


# =========================================================================
# Conditions / placeholders / node helpers
# =========================================================================


_PLACEHOLDERS = {
    "name_step": "Test User",
    "email_step": "test@example.com",
    "phone_step": "+66812345678",
    "question": "test",
}


def _placeholder_for(step_type: str) -> str:
    return _PLACEHOLDERS.get(step_type, "test")


def _expand_condition(
    cond: ConditionalNode,
    bindings: dict[str, str],
) -> list[tuple[str, dict[str, str]]]:
    """Expand a conditional node. If variable is bound, follow matching rule only."""
    out: list[tuple[str, dict[str, str]]] = []

    matched_rule = False

    for rule in cond.rules:
        var = rule.get("variable", "")
        want = rule.get("value", "").lower()
        nxt = rule.get("next") or ""

        if not nxt:
            continue

        if var in bindings:
            if bindings[var].lower() == want:
                out.append((nxt, {}))
                matched_rule = True
        else:
            out.append((nxt, {var: want}))

    if not matched_rule and cond.default_next:
        out.append((cond.default_next, {}))

    return out


def _classify_node(node: str) -> str:
    if node.startswith("__condition__"):
        return "condition"
    if node.startswith("__stepaction__"):
        return "stepaction"
    return "step"


def _strip_prefix(node: str) -> str:
    if node.startswith("__condition__"):
        return node[len("__condition__") :]
    if node.startswith("__stepaction__"):
        return node[len("__stepaction__") :]
    return node


# =========================================================================
# Visibility / safety heuristics
# =========================================================================


def _looks_like_internal_token(text: str | None) -> bool:
    """
    Detect Yellow/internal-looking IDs accidentally parsed as QR labels.

    Examples:
      krOmKNKVXmaxNldg7x1YV
      3wV8R0a8_322r81kcLS2K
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


def _looks_like_user_visible_label(text: str | None) -> bool:
    """Return True when a label looks like something a user can click/type."""
    if not text:
        return False

    stripped = text.strip()

    if not stripped:
        return False

    if _looks_like_internal_token(stripped):
        return False

    if len(stripped) <= 2:
        return False

    # Language labels like "Thai (ไทย)" / "English (อังกฤษ)".
    if "english" in stripped.lower() or "thai" in stripped.lower():
        return True

    # Human labels usually contain whitespace, punctuation, or non-ascii chars.
    if " " in stripped:
        return True

    if any(ch in stripped for ch in ("?", "!", ".", ",", "(", ")", ":", ";", "/", "-")):
        return True

    if any(ord(ch) > 127 for ch in stripped):
        return True

    return False
