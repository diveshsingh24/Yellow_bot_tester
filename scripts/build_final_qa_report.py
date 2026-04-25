from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from yellowtest.ingest.parse_bot_json import parse


BOT_JSON = Path("tests/fixtures/dhlThailand.json")
STATIC_PLAN = Path("plans/dhl.yaml")
DISCOVERED = Path("reports/discovered-paths.yaml")
OUT = Path("reports/final-qa-report.xlsx")


def load_yaml(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or default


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
            if value.startswith("✅") or value == "reached":
                cell.fill = PatternFill("solid", fgColor="E2F0D9")
            elif value.startswith("⚠️") or value == "blocked":
                cell.fill = PatternFill("solid", fgColor="FFF2CC")
            elif value.startswith("❌") or value == "failed":
                cell.fill = PatternFill("solid", fgColor="FCE4D6")

    for col in range(1, ws.max_column + 1):
        ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = min(
            max(18, max(len(str(ws.cell(row=r, column=col).value or "")) for r in range(1, min(ws.max_row, 30) + 1)) + 3),
            80,
        )

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def action_summary(steps: list[dict[str, Any]]) -> str:
    parts = []
    for step in steps:
        action = step.get("action")
        if action == "reset_conversation":
            parts.append("Reset conversation")
        elif action == "click_quick_reply":
            parts.append(f"Click: {step.get('label') or step.get('value')}")
        elif action == "send_text":
            parts.append(f"Send: {step.get('value')}")
        elif action == "wait_message":
            if step.get("contains"):
                parts.append(f"Wait for text: {step.get('contains')}")
            elif step.get("expected_intent"):
                parts.append(f"Wait: {step.get('expected_intent')}")
            else:
                parts.append("Wait for bot response")
        elif action:
            parts.append(action)
    return " → ".join(parts)


def explorer_action_summary(actions: list[dict[str, Any]]) -> str:
    parts = []
    for action in actions:
        if action.get("action") == "click_quick_reply":
            parts.append(f"Click: {action.get('label')}")
        elif action.get("action") == "send_text":
            parts.append(f"Send: {action.get('value')}")
        else:
            parts.append(action.get("action", ""))
    return " → ".join(parts)


def main() -> None:
    graph = parse(str(BOT_JSON))
    static_plan = load_yaml(STATIC_PLAN, {"cases": []})
    discovered = load_yaml(DISCOVERED, [])

    static_cases = static_plan.get("cases", [])

    reached = [item for item in discovered if item.get("status") == "reached"]
    blocked = [item for item in discovered if item.get("status") == "blocked"]
    failed = [item for item in discovered if item.get("status") == "failed"]

    wb = Workbook()

    # Summary
    ws = wb.active
    ws.title = "Summary"
    summary_rows = [
        ["Metric", "Value"],
        ["Bot ID", graph.bot_id],
        ["Total journeys in JSON", len(graph.journeys)],
        ["Total parsed steps", len(graph.steps)],
        ["Total intents", len(graph.intents)],
        ["Static runnable/generated cases", len(static_cases)],
        ["Dynamic explorer targets attempted", len(discovered)],
        ["Dynamic explorer reached", len(reached)],
        ["Dynamic explorer blocked", len(blocked)],
        ["Dynamic explorer failed", len(failed)],
        ["Primary output status", "Partial MVP complete"],
        [
            "Important note",
            "Static JSON generation works. Dynamic explorer can reach real live paths. Static replay is still brittle and should not be treated as source of truth yet.",
        ],
    ]
    for row in summary_rows:
        ws.append(row)
    style_sheet(ws)
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 90

    # Dynamic explorer results
    ws = wb.create_sheet("Dynamic Explorer Results")
    ws.append(
        [
            "Target ID",
            "Journey",
            "Category",
            "Target Label",
            "Status",
            "Reason",
            "Actions Taken",
            "Final Buttons",
            "Final Text",
        ]
    )

    for item in discovered:
        target = item.get("target", {})
        ws.append(
            [
                target.get("id", ""),
                target.get("journey", ""),
                target.get("category", ""),
                target.get("label", ""),
                item.get("status", ""),
                item.get("reason", ""),
                explorer_action_summary(item.get("actions", [])),
                ", ".join(item.get("final_buttons", []) or []),
                (item.get("final_text", "") or "")[:5000],
            ]
        )
    style_sheet(ws)

    # Reached paths only
    ws = wb.create_sheet("Reached Live Paths")
    ws.append(
        [
            "TC ID",
            "Journey",
            "Target Label",
            "Execution Status",
            "Live Actions",
            "Evidence / Final Text",
        ]
    )
    for idx, item in enumerate(reached, start=1):
        target = item.get("target", {})
        ws.append(
            [
                f"LIVE-{idx:04d}",
                target.get("journey", ""),
                target.get("label", ""),
                "✅ Executed by runtime explorer",
                explorer_action_summary(item.get("actions", [])),
                (item.get("final_text", "") or "")[:5000],
            ]
        )
    style_sheet(ws)

    # Blocked paths
    ws = wb.create_sheet("Blocked Explorer Paths")
    ws.append(
        [
            "Target ID",
            "Journey",
            "Target Label",
            "Status",
            "Reason",
            "Actions Tried",
            "Final Buttons",
        ]
    )
    for item in blocked + failed:
        target = item.get("target", {})
        status = "⚠️ Blocked" if item.get("status") == "blocked" else "❌ Failed"
        ws.append(
            [
                target.get("id", ""),
                target.get("journey", ""),
                target.get("label", ""),
                status,
                item.get("reason", ""),
                explorer_action_summary(item.get("actions", [])),
                ", ".join(item.get("final_buttons", []) or []),
            ]
        )
    style_sheet(ws)

    # Static generated cases
    ws = wb.create_sheet("Static Generated Cases")
    ws.append(
        [
            "TC ID",
            "Journey",
            "Scenario",
            "Tags",
            "Generated Steps",
            "Status",
            "Comment",
        ]
    )
    for case in static_cases:
        ws.append(
            [
                case.get("id", ""),
                case.get("journey", ""),
                case.get("scenario", ""),
                ", ".join(case.get("tags", [])),
                action_summary(case.get("steps", [])),
                "✅ Generated",
                "Generated from bot JSON/rules. Live execution may need dynamic explorer for deep flows.",
            ]
        )
    style_sheet(ws)

    # Journey coverage
    reached_journeys = Counter((item.get("target", {}) or {}).get("journey", "") for item in reached)
    static_journeys = Counter(case.get("journey", "") for case in static_cases)

    ws = wb.create_sheet("Journey Coverage")
    ws.append(
        [
            "Journey",
            "JSON Step Count",
            "Static Cases",
            "Live Reached Paths",
            "Coverage Status",
            "Comment",
        ]
    )
    for journey in graph.journeys:
        static_count = static_journeys.get(journey.name, 0)
        reached_count = reached_journeys.get(journey.name, 0)

        if reached_count > 0:
            status = "✅ Live explored"
            comment = "Runtime explorer reached at least one target in this journey."
        elif static_count > 0:
            status = "⚠️ Static only"
            comment = "Static cases exist, but live explorer has not proven this journey yet."
        else:
            status = "⚠️ Not covered"
            comment = "Needs future explorer target or test data."

        ws.append(
            [
                journey.name,
                len(journey.step_slugs),
                static_count,
                reached_count,
                status,
                comment,
            ]
        )
    style_sheet(ws)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)

    print(f"Wrote {OUT}")
    print(f"Static cases: {len(static_cases)}")
    print(f"Explorer attempted: {len(discovered)}")
    print(f"Explorer reached: {len(reached)}")
    print(f"Explorer blocked: {len(blocked)}")
    print(f"Explorer failed: {len(failed)}")


if __name__ == "__main__":
    main()
