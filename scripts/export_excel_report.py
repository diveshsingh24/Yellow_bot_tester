from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from yellowtest.ingest.parse_bot_json import parse
from yellowtest.models import BotGraph, Journey, Step


STATUS_RUNNABLE = "✅ Runnable"
STATUS_DEEP = "⚠️ Needs deep walker"
STATUS_DYNAMIC = "⚠️ Dynamic/live-agent"
STATUS_INTERNAL = "⚠️ Internal/non-visible"
STATUS_VALIDATION = "⚠️ Needs validation"


def is_internal_token(text: str | None) -> bool:
    if not text:
        return True

    s = text.strip()

    if len(s) >= 12 and " " not in s:
        has_lower = any(ch.islower() for ch in s)
        has_upper = any(ch.isupper() for ch in s)
        has_digit = any(ch.isdigit() for ch in s)
        has_symbol = any(ch in "_-" for ch in s)
        return has_lower and has_upper and (has_digit or has_symbol)

    return False


def is_live_agent_or_handoff(journey: Journey) -> bool:
    haystack = f"{journey.name} {journey.slug} {journey.description}".lower()
    return any(
        term in haystack
        for term in [
            "live agent",
            "live_agent",
            "salesforce",
            "agent handoff",
            "handoff",
        ]
    )


def journey_for_step(graph: BotGraph, step: Step) -> Journey | None:
    return next((j for j in graph.journeys if j.id == step.journey_id), None)


def first_message(step: Step) -> str:
    for msg in step.messages:
        msg = (msg or "").strip()
        if msg:
            return msg
    return ""


def load_plan(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"cases": []}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {"cases": []}


def action_summary(steps: list[dict[str, Any]]) -> str:
    parts: list[str] = []

    for step in steps:
        action = step.get("action")

        if action == "reset_conversation":
            parts.append("Reset conversation")
        elif action == "click_quick_reply":
            parts.append(f"Click quick reply: {step.get('label') or step.get('value')}")
        elif action == "send_text":
            parts.append(f"Send text: {step.get('value')}")
        elif action == "wait_message":
            if step.get("contains"):
                parts.append(f"Wait for bot message containing: {step.get('contains')}")
            elif step.get("expected_intent"):
                parts.append(f"Wait for bot response: {step.get('expected_intent')}")
            else:
                parts.append("Wait for any bot response")
        elif action:
            parts.append(action)

    return " → ".join(parts)


def expected_summary(steps: list[dict[str, Any]]) -> str:
    parts: list[str] = []

    for step in steps:
        if step.get("action") != "wait_message":
            continue

        if step.get("contains"):
            parts.append(f"Bot message contains: {step.get('contains')}")
        elif step.get("expected_intent"):
            parts.append(step.get("expected_intent"))
        else:
            parts.append("Bot should respond")

    return " | ".join(parts) if parts else "Bot flow should complete successfully"


def build_runnable_rows(plan: dict[str, Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for case in plan.get("cases", []):
        steps = case.get("steps", [])

        rows.append(
            {
                "TC ID": case.get("id", ""),
                "Category": first_matching_tag(case.get("tags", [])),
                "Journey": case.get("journey", ""),
                "Scenario": case.get("scenario", ""),
                "Current Behavior": action_summary(steps),
                "Expected Behavior": expected_summary(steps),
                "Status": STATUS_RUNNABLE,
                "Comment": "Generated runnable test case from current safe plan.",
                "Source Step": "",
            }
        )

    return rows


def first_matching_tag(tags: list[str]) -> str:
    for tag in ["smoke", "quick-reply", "input", "text", "intent", "augmented"]:
        if tag in tags:
            return tag
    return ", ".join(tags) if tags else "Generated"


def build_exhaustive_rows(graph: BotGraph) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    counter = 1

    def next_id() -> str:
        nonlocal counter
        tc_id = f"EX-{counter:04d}"
        counter += 1
        return tc_id

    def add(
        *,
        category: str,
        journey: str,
        scenario: str,
        current_behavior: str,
        expected_behavior: str,
        status: str,
        comment: str,
        source_step: str = "",
    ) -> None:
        rows.append(
            {
                "TC ID": next_id(),
                "Category": category,
                "Journey": journey,
                "Scenario": scenario,
                "Current Behavior": current_behavior,
                "Expected Behavior": expected_behavior,
                "Status": status,
                "Comment": comment,
                "Source Step": source_step,
            }
        )

    # Journey-level cases
    for journey in graph.journeys:
        if journey.is_default:
            status = STATUS_RUNNABLE
            comment = "Default/welcome journey is covered by safe runnable baseline."
        elif journey.is_fallback:
            status = STATUS_VALIDATION
            comment = "Fallback journey should be tested with unknown/gibberish utterances."
        elif is_live_agent_or_handoff(journey):
            status = STATUS_DYNAMIC
            comment = "Depends on agent/Salesforce availability and runtime state."
        else:
            status = STATUS_DEEP
            comment = "Requires stronger deep walker to prove full live reachability."

        add(
            category="Journey",
            journey=journey.name,
            scenario=f"Validate journey coverage: {journey.name}",
            current_behavior=f"Journey exists with {len(journey.step_slugs)} configured steps.",
            expected_behavior="Journey should be reachable and complete its configured flow.",
            status=status,
            comment=comment,
        )

    # Intent cases
    for intent in graph.intents:
        target = ", ".join(intent.attached_workflows.values()) or "Unmapped"

        if not intent.utterances:
            add(
                category="Intent",
                journey=target,
                scenario=f"Intent has no utterances: {intent.name}",
                current_behavior="No training utterances found.",
                expected_behavior="Intent should either have training utterances or be intentionally unused.",
                status=STATUS_VALIDATION,
                comment="NLU coverage may be incomplete.",
            )
            continue

        for utterance in intent.utterances:
            status = STATUS_RUNNABLE if target.lower() == "welcome" else STATUS_DEEP

            add(
                category="Intent",
                journey=target,
                scenario=f"Trigger intent '{intent.name}' using utterance: {utterance}",
                current_behavior=f"Utterance configured under intent '{intent.name}'.",
                expected_behavior=f"Bot should route to: {target}",
                status=status,
                comment="Runnable only when target journey can be reached from current bot state.",
            )

    # Step-level cases
    for step in graph.steps.values():
        journey = journey_for_step(graph, step)
        journey_name = journey.name if journey else "Unknown Journey"

        if step.type == "text":
            msg = first_message(step)
            if not msg:
                continue

            if journey and journey.is_default:
                status = STATUS_RUNNABLE
                comment = "Default journey text is covered by safe baseline."
            elif journey and is_live_agent_or_handoff(journey):
                status = STATUS_DYNAMIC
                comment = "Text belongs to dynamic handoff flow."
            else:
                status = STATUS_DEEP
                comment = "Deep journey text requires stronger walker path."

            add(
                category="Text Response",
                journey=journey_name,
                scenario=f"Validate text response in {journey_name}",
                current_behavior=msg[:1000],
                expected_behavior="Bot should display this response at the correct point in the journey.",
                status=status,
                comment=comment,
                source_step=step.slug,
            )

        elif step.type == "quickReplies":
            prompt = step.quick_replies_title or first_message(step) or "Quick reply prompt"

            if journey and journey.is_default:
                prompt_status = STATUS_RUNNABLE
                prompt_comment = "Default/welcome quick reply prompt is runnable."
            elif journey and is_live_agent_or_handoff(journey):
                prompt_status = STATUS_DYNAMIC
                prompt_comment = "Prompt belongs to dynamic handoff flow."
            else:
                prompt_status = STATUS_DEEP
                prompt_comment = "Prompt requires deep walker to reach."

            add(
                category="Quick Reply Prompt",
                journey=journey_name,
                scenario=f"Validate quick reply prompt in {journey_name}",
                current_behavior=prompt[:1000],
                expected_behavior="Bot should show the prompt and configured user-visible options.",
                status=prompt_status,
                comment=prompt_comment,
                source_step=step.slug,
            )

            for option in step.quick_replies:
                if is_internal_token(option.title):
                    status = STATUS_INTERNAL
                    comment = "Looks like internal token, not a user-visible option."
                elif journey and journey.is_default:
                    status = STATUS_RUNNABLE
                    comment = "Default/welcome quick reply option is runnable."
                elif journey and is_live_agent_or_handoff(journey):
                    status = STATUS_DYNAMIC
                    comment = "Option belongs to dynamic handoff flow."
                else:
                    status = STATUS_DEEP
                    comment = "Requires deep walker path before live execution."

                add(
                    category="Quick Reply Option",
                    journey=journey_name,
                    scenario=f"Click quick reply: {option.title}",
                    current_behavior=f"Configured quick reply option: {option.title}",
                    expected_behavior="Bot should accept the option and proceed to the configured next step.",
                    status=status,
                    comment=comment,
                    source_step=step.slug,
                )

        elif step.type in {"name_step", "email_step", "phone_step", "question"}:
            if journey and journey.is_default:
                status = STATUS_RUNNABLE
                comment = "Default journey input is runnable."
            elif journey and is_live_agent_or_handoff(journey):
                status = STATUS_DYNAMIC
                comment = "Input belongs to live-agent/Salesforce handoff."
            else:
                status = STATUS_DEEP
                comment = "Requires proven deep path before live execution."

            add(
                category="Input",
                journey=journey_name,
                scenario=f"Submit valid value for {step.type} in {journey_name}",
                current_behavior=first_message(step)[:1000] or f"Input step type: {step.type}",
                expected_behavior="Bot should accept valid input and continue the configured flow.",
                status=status,
                comment=comment,
                source_step=step.slug,
            )

        elif step.type == "image":
            add(
                category="Image",
                journey=journey_name,
                scenario=f"Validate image renders in {journey_name}",
                current_behavior=step.image_url or "Image URL missing",
                expected_behavior="Image should load successfully in chat widget.",
                status=STATUS_VALIDATION,
                comment="Requires visual/network validation.",
                source_step=step.slug,
            )

        elif step.type == "response_cards":
            add(
                category="Card / Rich Response",
                journey=journey_name,
                scenario=f"Validate response card renders in {journey_name}",
                current_behavior="Response card step found in JSON.",
                expected_behavior="Card should render with correct title, body, media, and actions.",
                status=STATUS_VALIDATION,
                comment="Requires rich UI/card-specific assertions.",
                source_step=step.slug,
            )

    return rows


def write_sheet(ws, rows: list[dict[str, str]], headers: list[str]) -> None:
    ws.append(headers)

    for row in rows:
        ws.append([row.get(header, "") for header in headers])

    style_sheet(ws)


def style_sheet(ws) -> None:
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="D9E2F3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.border = border

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = border

            value = str(cell.value or "")
            if value.startswith("✅"):
                cell.fill = PatternFill("solid", fgColor="E2F0D9")
            elif value.startswith("⚠️"):
                cell.fill = PatternFill("solid", fgColor="FFF2CC")
            elif value.startswith("❌"):
                cell.fill = PatternFill("solid", fgColor="FCE4D6")

    widths = {
        "A": 14,
        "B": 22,
        "C": 28,
        "D": 50,
        "E": 70,
        "F": 70,
        "G": 24,
        "H": 55,
        "I": 24,
    }

    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def write_summary(ws, graph: BotGraph, runnable_rows: list[dict[str, str]], exhaustive_rows: list[dict[str, str]]) -> None:
    status_counts = Counter(row["Status"] for row in exhaustive_rows)
    category_counts = Counter(row["Category"] for row in exhaustive_rows)

    rows = [
        ["Metric", "Value"],
        ["Bot ID", graph.bot_id],
        ["Total journeys in JSON", len(graph.journeys)],
        ["Total parsed steps", len(graph.steps)],
        ["Total intents", len(graph.intents)],
        ["Runnable generated cases", len(runnable_rows)],
        ["Exhaustive test cases documented", len(exhaustive_rows)],
        ["", ""],
        ["Status breakdown", ""],
    ]

    for status, count in status_counts.most_common():
        rows.append([status, count])

    rows.append(["", ""])
    rows.append(["Category breakdown", ""])

    for category, count in category_counts.most_common():
        rows.append([category, count])

    for row in rows:
        ws.append(row)

    style_sheet(ws)
    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 30


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot-json", default="tests/fixtures/dhlThailand.json")
    parser.add_argument("--plan", default="plans/dhl.yaml")
    parser.add_argument("--out", default="reports/test-case-report.xlsx")
    args = parser.parse_args()

    graph = parse(args.bot_json)
    plan = load_plan(Path(args.plan))

    runnable_rows = build_runnable_rows(plan)
    exhaustive_rows = build_exhaustive_rows(graph)
    blocked_rows = [
        row for row in exhaustive_rows
        if not row["Status"].startswith("✅")
    ]

    headers = [
        "TC ID",
        "Category",
        "Journey",
        "Scenario",
        "Current Behavior",
        "Expected Behavior",
        "Status",
        "Comment",
        "Source Step",
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()

    ws_summary = wb.active
    ws_summary.title = "Summary"
    write_summary(ws_summary, graph, runnable_rows, exhaustive_rows)

    ws_runnable = wb.create_sheet("Runnable Generated Cases")
    write_sheet(ws_runnable, runnable_rows, headers)

    ws_exhaustive = wb.create_sheet("Exhaustive Test Cases")
    write_sheet(ws_exhaustive, exhaustive_rows, headers)

    ws_blocked = wb.create_sheet("Blocked Needs Work")
    write_sheet(ws_blocked, blocked_rows, headers)

    ws_journeys = wb.create_sheet("Journey Coverage")
    journey_rows = []
    covered_journeys = {row["Journey"] for row in runnable_rows}
    for journey in graph.journeys:
        if journey.name in covered_journeys:
            status = STATUS_RUNNABLE
            comment = "Covered by generated runnable case."
        elif journey.is_fallback:
            status = STATUS_VALIDATION
            comment = "Needs fallback/gibberish validation."
        elif is_live_agent_or_handoff(journey):
            status = STATUS_DYNAMIC
            comment = "Dynamic handoff journey."
        else:
            status = STATUS_DEEP
            comment = "Needs deep walker to execute fully."

        journey_rows.append(
            {
                "TC ID": "",
                "Category": "Journey Coverage",
                "Journey": journey.name,
                "Scenario": f"Journey coverage for {journey.name}",
                "Current Behavior": f"{len(journey.step_slugs)} configured steps",
                "Expected Behavior": "Journey should be reachable and testable.",
                "Status": status,
                "Comment": comment,
                "Source Step": journey.slug,
            }
        )
    write_sheet(ws_journeys, journey_rows, headers)

    wb.save(out_path)

    print(f"Wrote {out_path}")
    print(f"Runnable generated cases: {len(runnable_rows)}")
    print(f"Exhaustive documented cases: {len(exhaustive_rows)}")
    print(f"Blocked/needs-work cases: {len(blocked_rows)}")


if __name__ == "__main__":
    main()
