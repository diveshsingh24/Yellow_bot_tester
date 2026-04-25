"""
Coverage summary for generated Yellow.ai bot test plans.

This report answers:
- What did we actually generate?
- Which journeys are covered by runnable test cases?
- Which journeys are not covered yet?
- Which areas are blocked because they need stronger walking, test data,
  or dynamic live-agent handling?
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from yellowtest.ingest.parse_bot_json import parse
from yellowtest.models import BotGraph, Journey, Step


def load_plan(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _is_live_agent_or_handoff_journey(journey: Journey) -> bool:
    haystack = f"{journey.name} {journey.slug} {journey.description}".lower()
    terms = (
        "live agent",
        "live_agent",
        "salesforce",
        "agent handoff",
        "handoff",
    )
    return any(term in haystack for term in terms)


def _looks_like_internal_token(text: str | None) -> bool:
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


def _journey_for_step(graph: BotGraph, step: Step) -> Journey | None:
    return next((j for j in graph.journeys if j.id == step.journey_id), None)


def build_coverage_summary(
    graph: BotGraph,
    plan: dict[str, Any],
) -> tuple[str, list[dict[str, str]]]:
    cases = plan.get("cases", [])

    case_tags = Counter()
    action_counts = Counter()
    covered_journeys: set[str] = set()

    for case in cases:
        journey = case.get("journey")
        if journey:
            covered_journeys.add(journey)

        for tag in case.get("tags", []):
            case_tags[tag] += 1

        for step in case.get("steps", []):
            action_counts[step.get("action", "<missing>")] += 1

    blocked_rows: list[dict[str, str]] = []

    for journey in graph.journeys:
        if journey.name in covered_journeys:
            continue

        if journey.is_fallback:
            reason = "Fallback journey not included in safe baseline yet"
            bucket = "fallback"
        elif _is_live_agent_or_handoff_journey(journey):
            reason = "Dynamic live-agent / Salesforce handoff flow"
            bucket = "dynamic_handoff"
        else:
            reason = "Deep journey not yet covered by proven live path walker"
            bucket = "deep_uncovered"

        blocked_rows.append(
            {
                "type": bucket,
                "journey": journey.name,
                "slug": journey.slug,
                "step": "",
                "reason": reason,
            }
        )

    default = graph.default_journey

    for step in graph.steps.values():
        if step.type == "quickReplies":
            journey = _journey_for_step(graph, step)
            if not journey:
                continue

            for option in step.quick_replies:
                if _looks_like_internal_token(option.title):
                    blocked_rows.append(
                        {
                            "type": "internal_quick_reply",
                            "journey": journey.name,
                            "slug": journey.slug,
                            "step": step.slug,
                            "reason": f"Non-visible/internal quick reply token: {option.title}",
                        }
                    )

            if default and journey.id != default.id:
                blocked_rows.append(
                    {
                        "type": "deep_quick_reply",
                        "journey": journey.name,
                        "slug": journey.slug,
                        "step": step.slug,
                        "reason": "Deep quick reply requires stronger walker: onboarding → input/menu → submenu → target",
                    }
                )

        if step.type in {"name_step", "email_step", "phone_step"}:
            journey = _journey_for_step(graph, step)
            if journey and _is_live_agent_or_handoff_journey(journey):
                blocked_rows.append(
                    {
                        "type": "handoff_input",
                        "journey": journey.name,
                        "slug": journey.slug,
                        "step": step.slug,
                        "reason": f"{step.type} inside live-agent/Salesforce handoff flow",
                    }
                )

    lines: list[str] = []
    lines.append("# Yellow Bot Test Coverage Summary")
    lines.append("")
    lines.append(f"Bot ID: `{graph.bot_id}`")
    lines.append(f"Total journeys in JSON: **{len(graph.journeys)}**")
    lines.append(f"Total steps in JSON: **{len(graph.steps)}**")
    lines.append(f"Generated runnable cases: **{len(cases)}**")
    lines.append(f"Covered journeys: **{len(covered_journeys)}**")
    lines.append(f"Blocked / skipped items: **{len(blocked_rows)}**")
    lines.append("")

    lines.append("## Generated Case Tags")
    lines.append("")
    if case_tags:
        for tag, count in case_tags.most_common():
            lines.append(f"- `{tag}`: {count}")
    else:
        lines.append("- No generated tags found.")
    lines.append("")

    lines.append("## Generated Action Types")
    lines.append("")
    if action_counts:
        for action, count in action_counts.most_common():
            lines.append(f"- `{action}`: {count}")
    else:
        lines.append("- No generated actions found.")
    lines.append("")

    lines.append("## Covered Journeys")
    lines.append("")
    if covered_journeys:
        for journey in sorted(covered_journeys):
            lines.append(f"- {journey}")
    else:
        lines.append("- None")
    lines.append("")

    blocked_by_type = Counter(row["type"] for row in blocked_rows)

    lines.append("## Blocked / Skipped Breakdown")
    lines.append("")
    if blocked_by_type:
        for item_type, count in blocked_by_type.most_common():
            lines.append(f"- `{item_type}`: {count}")
    else:
        lines.append("- None")
    lines.append("")

    lines.append("## Why this matters")
    lines.append("")
    lines.append(
        "The current generated suite intentionally prioritizes runnable, stable tests. "
        "Deep menu paths, handoff flows, and internal/non-visible quick replies are "
        "reported as blocked instead of being converted into fake failing tests."
    )
    lines.append("")
    lines.append("Next product milestone: upgrade the graph walker to convert `deep_quick_reply` and `deep_uncovered` items into runnable paths.")
    lines.append("")

    return "\n".join(lines), blocked_rows


def write_reports(
    bot_json: str | Path,
    plan_yaml: str | Path,
    out_dir: str | Path = "reports",
) -> None:
    graph = parse(str(bot_json))
    plan = load_plan(plan_yaml)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    markdown, blocked_rows = build_coverage_summary(graph, plan)

    md_path = out / "coverage-summary.md"
    csv_path = out / "blocked-coverage.csv"

    md_path.write_text(markdown)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["type", "journey", "slug", "step", "reason"],
        )
        writer.writeheader()
        writer.writerows(blocked_rows)

    print(f"Wrote {md_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate coverage summary for a Yellow.ai bot test plan.")
    parser.add_argument("--bot-json", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out", default="reports")

    args = parser.parse_args()

    write_reports(
        bot_json=args.bot_json,
        plan_yaml=args.plan,
        out_dir=args.out,
    )
