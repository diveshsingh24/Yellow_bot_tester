from __future__ import annotations

import csv
from pathlib import Path

from yellowtest.ingest.parse_bot_json import parse
from yellowtest.models import BotGraph, Journey, Step


BOT_JSON = Path("tests/fixtures/dhlThailand.json")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
        msg = msg.strip()
        if msg:
            return msg
    return ""


def add_row(
    rows: list[dict[str, str]],
    *,
    tc_id: str,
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
            "TC ID": tc_id,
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


def main() -> None:
    graph = parse(str(BOT_JSON))
    rows: list[dict[str, str]] = []
    counter = 1

    def next_id() -> str:
        nonlocal counter
        value = f"TC-{counter:04d}"
        counter += 1
        return value

    # 1. Journey-level coverage
    for journey in graph.journeys:
        if journey.is_default:
            status = "✅ Runnable"
            comment = "Default/welcome journey is covered by runnable smoke/text tests."
        elif journey.is_fallback:
            status = "⚠️ Needs validation"
            comment = "Fallback journey should be tested with unknown/gibberish utterances."
        elif is_live_agent_or_handoff(journey):
            status = "⚠️ Dynamic/live-agent"
            comment = "Depends on live-agent/Salesforce availability and should be validated separately."
        else:
            status = "⚠️ Needs deep walker"
            comment = "Journey exists in JSON, but current walker may not yet prove full live reachability."

        add_row(
            rows,
            tc_id=next_id(),
            category="Journey",
            journey=journey.name,
            scenario=f"Journey coverage: {journey.name}",
            current_behavior=f"Journey exists with {len(journey.step_slugs)} configured steps.",
            expected_behavior="Journey should be reachable and complete its configured flow.",
            status=status,
            comment=comment,
        )

    # 2. Intent utterance coverage
    for intent in graph.intents:
        if not intent.utterances:
            add_row(
                rows,
                tc_id=next_id(),
                category="Intent",
                journey="",
                scenario=f"Intent has no training utterances: {intent.name}",
                current_behavior="No utterances found in JSON.",
                expected_behavior="Intent should have representative utterances or be intentionally unused.",
                status="⚠️ Needs validation",
                comment="NLU coverage may be incomplete.",
            )
            continue

        for utterance in intent.utterances:
            target = ", ".join(intent.attached_workflows.values()) or "Unmapped"
            status = "✅ Runnable" if target.lower() == "welcome" else "⚠️ Needs deep walker"

            add_row(
                rows,
                tc_id=next_id(),
                category="Intent",
                journey=target,
                scenario=f"Trigger intent '{intent.name}' using utterance: {utterance}",
                current_behavior=f"Utterance is configured under intent '{intent.name}'.",
                expected_behavior=f"Bot should route to: {target}",
                status=status,
                comment="Runnable if target journey can be reached from current bot state.",
            )

    # 3. Step-level coverage
    for step in graph.steps.values():
        journey = journey_for_step(graph, step)
        journey_name = journey.name if journey else "Unknown Journey"

        if step.type == "text":
            msg = first_message(step)
            if not msg:
                continue

            status = "✅ Runnable" if journey and journey.is_default else "⚠️ Needs deep walker"
            if journey and is_live_agent_or_handoff(journey):
                status = "⚠️ Dynamic/live-agent"

            add_row(
                rows,
                tc_id=next_id(),
                category="Text Response",
                journey=journey_name,
                scenario=f"Validate text response in {journey_name}",
                current_behavior=msg[:500],
                expected_behavior="Bot should display this response at the correct point in the journey.",
                status=status,
                comment="Deep journey text requires walker path before live assertion.",
                source_step=step.slug,
            )

        elif step.type == "quickReplies":
            title = step.quick_replies_title or first_message(step) or "Quick reply prompt"

            add_row(
                rows,
                tc_id=next_id(),
                category="Quick Reply Prompt",
                journey=journey_name,
                scenario=f"Validate quick reply prompt in {journey_name}",
                current_behavior=title[:500],
                expected_behavior="Bot should show the prompt and all configured visible quick replies.",
                status="✅ Runnable" if journey and journey.is_default else "⚠️ Needs deep walker",
                comment="Prompt-level validation.",
                source_step=step.slug,
            )

            for option in step.quick_replies:
                if is_internal_token(option.title):
                    status = "⚠️ Internal/non-visible"
                    comment = "Looks like internal token, not a user-visible option."
                elif journey and journey.is_default:
                    status = "✅ Runnable"
                    comment = "Default/welcome quick reply is runnable."
                elif journey and is_live_agent_or_handoff(journey):
                    status = "⚠️ Dynamic/live-agent"
                    comment = "Quick reply belongs to dynamic handoff journey."
                else:
                    status = "⚠️ Needs deep walker"
                    comment = "Requires full path to this submenu before it can be clicked live."

                add_row(
                    rows,
                    tc_id=next_id(),
                    category="Quick Reply Option",
                    journey=journey_name,
                    scenario=f"Click quick reply: {option.title}",
                    current_behavior=f"Configured quick reply option: {option.title}",
                    expected_behavior="Bot should accept the option and proceed to the correct next step.",
                    status=status,
                    comment=comment,
                    source_step=step.slug,
                )

        elif step.type in {"name_step", "email_step", "phone_step", "question"}:
            if journey and is_live_agent_or_handoff(journey):
                status = "⚠️ Dynamic/live-agent"
                comment = "Input belongs to live-agent/Salesforce handoff."
            elif journey and journey.is_default:
                status = "✅ Runnable"
                comment = "Default journey input is runnable."
            else:
                status = "⚠️ Needs deep walker"
                comment = "Input step requires proven path before live execution."

            add_row(
                rows,
                tc_id=next_id(),
                category="Input",
                journey=journey_name,
                scenario=f"Submit valid value for {step.type} in {journey_name}",
                current_behavior=first_message(step)[:500] or f"Input step type: {step.type}",
                expected_behavior="Bot should accept valid input and continue the configured flow.",
                status=status,
                comment=comment,
                source_step=step.slug,
            )

        elif step.type == "image":
            add_row(
                rows,
                tc_id=next_id(),
                category="Image",
                journey=journey_name,
                scenario=f"Validate image renders in {journey_name}",
                current_behavior=step.image_url or "Image URL missing",
                expected_behavior="Image should load successfully in the chat widget.",
                status="⚠️ Needs validation",
                comment="Requires visual/network validation.",
                source_step=step.slug,
            )

        elif step.type == "response_cards":
            add_row(
                rows,
                tc_id=next_id(),
                category="Card / Rich Response",
                journey=journey_name,
                scenario=f"Validate response card renders in {journey_name}",
                current_behavior="Response card step found in JSON.",
                expected_behavior="Card should render with correct title, body, media, and actions.",
                status="⚠️ Needs validation",
                comment="Requires rich UI/card-specific assertion support.",
                source_step=step.slug,
            )

    csv_path = OUT_DIR / "exhaustive-test-cases.csv"
    md_path = OUT_DIR / "exhaustive-test-cases.md"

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

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Exhaustive Bot Test Cases\n\n")
        f.write(f"Bot ID: `{graph.bot_id}`\n\n")
        f.write(f"Total test cases generated: **{len(rows)}**\n\n")
        f.write("## Status meaning\n\n")
        f.write("- ✅ Runnable: current runner/walker should be able to execute this.\n")
        f.write("- ⚠️ Needs deep walker: test case is valid, but requires stronger path navigation.\n")
        f.write("- ⚠️ Dynamic/live-agent: depends on live-agent/Salesforce/runtime availability.\n")
        f.write("- ⚠️ Internal/non-visible: parsed from JSON but likely not visible to users.\n")
        f.write("- ⚠️ Needs validation: needs specialized checks or test data.\n\n")

        for row in rows:
            f.write(f"## {row['TC ID']} — {row['Scenario']}\n\n")
            f.write(f"- **Category:** {row['Category']}\n")
            f.write(f"- **Journey:** {row['Journey']}\n")
            f.write(f"- **Current Behavior:** {row['Current Behavior']}\n")
            f.write(f"- **Expected Behavior:** {row['Expected Behavior']}\n")
            f.write(f"- **Status:** {row['Status']}\n")
            f.write(f"- **Comment:** {row['Comment']}\n")
            f.write(f"- **Source Step:** `{row['Source Step']}`\n\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Generated {len(rows)} exhaustive test cases")


if __name__ == "__main__":
    main()
