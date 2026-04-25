"""
Decision policy for live bot exploration.

The policy decides the next user action from visible runtime state.
"""
from __future__ import annotations

from difflib import SequenceMatcher

from yellowtest.explore.state import BotState, ExplorationAction, ExplorationTarget


LANGUAGE_LABELS = ["English (อังกฤษ)", "English"]
NAME_VALUE = "Test User"
CUSTOMER_TYPE_PREFERENCES = [
    "Recipient",
    "Receiver",
    "Individual",
    "Personal",
    "Sender & Business Partner",
    "Sender",
    "Business",
]


def choose_next_action(
    state: BotState,
    target: ExplorationTarget,
    *,
    clicked_labels: set[str],
    sent_values: set[str],
) -> ExplorationAction | None:
    """
    Pick the next action based on the current visible bot state.
    """
    body = state.body_text.lower()
    labels = state.button_labels()

    # 1. Target visible: click it.
    target_match = best_label_match(target.label, labels)
    if target_match and target_match not in clicked_labels:
        return ExplorationAction(
            action="click_quick_reply",
            label=target_match,
            reason=f"Target option visible: {target.label}",
        )

    # 2. Language gate.
    for language in LANGUAGE_LABELS:
        match = best_label_match(language, labels)
        if match and match not in clicked_labels:
            return ExplorationAction(
                action="click_quick_reply",
                label=match,
                reason="Language selection gate",
            )

    # 3. Name gate.
    if state.input_visible and should_send_name(body) and NAME_VALUE not in sent_values:
        return ExplorationAction(
            action="send_text",
            value=NAME_VALUE,
            reason="Name input gate",
        )

    # 4. Customer type gate.
    if "customer type" in body or "confirm your customer type" in body:
        for pref in CUSTOMER_TYPE_PREFERENCES:
            match = best_label_match(pref, labels)
            if match and match not in clicked_labels:
                return ExplorationAction(
                    action="click_quick_reply",
                    label=match,
                    reason="Customer type gate",
                )

    # 5. Main menu / target journey.
    journey_match = best_label_match(target.journey, labels)
    if journey_match and journey_match not in clicked_labels:
        return ExplorationAction(
            action="click_quick_reply",
            label=journey_match,
            reason=f"Journey/main-menu entry visible: {target.journey}",
        )

    # 6. If target belongs to a broad journey, try related visible submenu labels.
    related = related_menu_candidates(target)
    for candidate in related:
        match = best_label_match(candidate, labels)
        if match and match not in clicked_labels:
            return ExplorationAction(
                action="click_quick_reply",
                label=match,
                reason=f"Related submenu candidate for target: {candidate}",
            )

    # 7. Pagination / expansion controls.
    for candidate in [
        "Show more",
        "More",
        "Next",
        "See more",
        "Load more",
        "Other",
        "Others",
        "More options",
    ]:
        match = best_label_match(candidate, labels)
        if match and match not in clicked_labels:
            return ExplorationAction(
                action="click_quick_reply",
                label=match,
                reason=f"Expansion/navigation control: {candidate}",
            )

    # 8. Go back can reveal parent menu/submenu if current screen is wrong.
    go_back_match = best_label_match("Go back", labels)
    if go_back_match and go_back_match not in clicked_labels:
        return ExplorationAction(
            action="click_quick_reply",
            label=go_back_match,
            reason="Go back recovery to reveal parent menu",
        )

    # 9. Home/restart recovery.
    home_match = best_label_match("Home", labels)
    if home_match and home_match not in clicked_labels:
        return ExplorationAction(
            action="click_quick_reply",
            label=home_match,
            reason="Home recovery to reach menu",
        )

    return None


def should_send_name(body: str) -> bool:
    name_hints = [
        "what name do you go by",
        "share your name",
        "your name",
        "name?",
        "ชื่อ",
    ]
    return any(hint in body for hint in name_hints)


def best_label_match(wanted: str, available: list[str]) -> str | None:
    """
    Match visible labels safely.
    """
    if not wanted:
        return None

    wanted_norm = normalize(wanted)

    # Exact match.
    for label in available:
        if normalize(label) == wanted_norm:
            return label

    # Contains match.
    for label in available:
        label_norm = normalize(label)
        if wanted_norm in label_norm or label_norm in wanted_norm:
            if len(label_norm) >= 3:
                return label

    # Fuzzy match for long labels.
    if len(wanted_norm) >= 12:
        best: tuple[str, float] | None = None

        for label in available:
            label_norm = normalize(label)
            if len(label_norm) < 6:
                continue

            score = SequenceMatcher(None, wanted_norm, label_norm).ratio()
            if best is None or score > best[1]:
                best = (label, score)

        if best and best[1] >= 0.78:
            return best[0]

    return None


def normalize(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def related_menu_candidates(target: ExplorationTarget) -> list[str]:
    """
    Guess useful intermediate submenu labels from target/journey text.

    This is not used for assertion; it only helps the live explorer navigate
    when the exact target is not visible yet.
    """
    haystack = f"{target.journey} {target.label}".lower()
    out: list[str] = []

    if "track" in haystack or "trace" in haystack or "parcel status" in haystack:
        out.extend([
            "Enquiry on Track & Trace",
            "Track and Trace",
            "Issue of delivery",
            "How can customer check their own parcel status",
        ])

    if "cod" in haystack:
        out.extend([
            "Enquiry on COD",
            "COD",
        ])

    if "receipt" in haystack or "invoice" in haystack:
        out.extend([
            "Enquiry on receipt/invoice",
            "Receipt",
            "Invoice",
        ])

    if "change" in haystack or "address" in haystack or "date" in haystack or "time" in haystack:
        out.extend([
            "Enquiry on changing date and time of delivery",
            "Can customers change the address of delivery?",
            "Can customers change the date of delivery and time",
        ])

    if "service point" in haystack or "fresh products" in haystack or "price" in haystack:
        out.extend([
            "Check Price of Delivery",
            "Service Point",
            "Fresh Products FAQs",
            "Parcel Delivery ( general )",
        ])

    if "claim" in haystack or "packaging" in haystack or "liability" in haystack:
        out.extend([
            "Enquiry of Claim",
            "Claim Conditions",
            "Packaging and Liability",
        ])

    # De-duplicate preserving order.
    seen = set()
    unique = []
    for item in out:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique
