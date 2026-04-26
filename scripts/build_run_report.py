from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from yellowtest.ingest.parse_bot_json import parse

load_dotenv()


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

    if ws.max_row >= 1:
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
        letter = ws.cell(row=1, column=col).column_letter
        sample = [
            len(str(ws.cell(row=r, column=col).value or ""))
            for r in range(1, min(ws.max_row, 30) + 1)
        ]
        ws.column_dimensions[letter].width = min(max(18, max(sample, default=18) + 3), 90)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def explorer_action_summary(actions: list[dict[str, Any]]) -> str:
    parts: list[str] = []

    for action in actions:
        if action.get("action") == "click_quick_reply":
            parts.append(f"Click: {action.get('label')}")
        elif action.get("action") == "send_text":
            parts.append(f"Send: {action.get('value')}")
        else:
            parts.append(action.get("action", ""))

    return " → ".join(parts)


def build_gemini_summary(discovered: list[dict[str, Any]]) -> dict[str, Any]:
    reached = [x for x in discovered if x.get("status") == "reached"]
    blocked = [x for x in discovered if x.get("status") == "blocked"]
    failed = [x for x in discovered if x.get("status") == "failed"]

    fallback = {
        "executive_summary": (
            f"Explorer attempted {len(discovered)} targets: {len(reached)} reached, "
            f"{len(blocked)} blocked, {len(failed)} failed."
        ),
        "key_successes": [
            "The runtime explorer executed reachable live bot flows.",
            "The report includes reached, blocked, and failed paths with evidence.",
        ],
        "key_blockers": [
            "Some targets were not visible from the current runtime state.",
            "Some flows may require deeper submenu navigation, test data, or external system availability.",
        ],
        "recommended_next_steps": [
            "Add screenshots for blocked states.",
            "Improve blocked reason classification.",
            "Test against a second Yellow.ai bot.",
        ],
        "blocked_reason_patterns": [
            {
                "pattern": "No suitable next action found",
                "explanation": "The explorer could not map the visible UI to the target path.",
                "suggested_fix": "Improve policy matching or mark the path as needing test data/submenu navigation.",
            }
        ],
    }

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        fallback["executive_summary"] += " Gemini enhancement skipped because GEMINI_API_KEY is not configured."
        return fallback

    try:
        from google import genai

        compact = []
        for item in discovered[:100]:
            target = item.get("target", {})
            compact.append(
                {
                    "journey": target.get("journey", ""),
                    "label": target.get("label", ""),
                    "status": item.get("status", ""),
                    "reason": item.get("reason", ""),
                    "actions": [
                        a.get("label") or a.get("value") or a.get("action", "")
                        for a in item.get("actions", [])
                    ],
                    "final_buttons": item.get("final_buttons", [])[:12],
                }
            )

        prompt = f"""
You are a senior QA analyst reviewing chatbot automation results.

Return ONLY valid JSON with these keys:
- executive_summary: string
- key_successes: array of strings
- key_blockers: array of strings
- recommended_next_steps: array of strings
- blocked_reason_patterns: array of objects with pattern, explanation, suggested_fix

Rules:
- Be honest.
- Do not claim full coverage.
- Use only the data provided.
- Explain blockers in practical QA/product language.

Exploration data:
{json.dumps(compact, ensure_ascii=False)}
""".strip()

        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_REPORT_MODEL") or os.getenv("LLM_MODEL") or "gemini-2.5-flash"
        response = client.models.generate_content(model=model, contents=prompt)
        text = response.text or ""

        start = text.find("{")
        end = text.rfind("}")

        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])

        fallback["executive_summary"] += " Gemini returned non-JSON output, so fallback summary was used."
        return fallback

    except Exception as e:
        fallback["executive_summary"] += f" Gemini enhancement failed: {type(e).__name__}: {e}"
        return fallback


def add_ai_summary_sheet(wb, discovered: list[dict[str, Any]]) -> None:
    ws = wb.create_sheet("AI Summary")
    summary = build_gemini_summary(discovered)

    rows = [
        ["Section", "Content"],
        ["Executive Summary", summary.get("executive_summary", "")],
        ["Key Successes", "\n".join(summary.get("key_successes", []))],
        ["Key Blockers", "\n".join(summary.get("key_blockers", []))],
        ["Recommended Next Steps", "\n".join(summary.get("recommended_next_steps", []))],
    ]

    patterns = summary.get("blocked_reason_patterns", [])
    if patterns:
        rows.append(["Blocked Reason Patterns", ""])
        for item in patterns:
            rows.append(
                [
                    item.get("pattern", ""),
                    f"{item.get('explanation', '')}\nSuggested fix: {item.get('suggested_fix', '')}",
                ]
            )

    for row in rows:
        ws.append(row)

    style_sheet(ws)
    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 110


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot-json", required=True)
    parser.add_argument("--discovered", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--enhance-with-ai", action="store_true")
    args = parser.parse_args()

    graph = parse(args.bot_json)
    discovered = load_yaml(Path(args.discovered), [])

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
        ["Explorer targets attempted", len(discovered)],
        ["Explorer reached", len(reached)],
        ["Explorer blocked", len(blocked)],
        ["Explorer failed", len(failed)],
        ["AI enhancement", "enabled" if args.enhance_with_ai else "disabled"],
    ]

    for row in summary_rows:
        ws.append(row)

    style_sheet(ws)
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 80

    # Explorer results
    ws = wb.create_sheet("Explorer Results")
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

    # Reached live paths
    ws = wb.create_sheet("Reached Live Paths")
    ws.append(["TC ID", "Journey", "Target Label", "Status", "Live Actions", "Evidence"])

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

    # Blocked / failed paths
    ws = wb.create_sheet("Blocked Failed Paths")
    ws.append(["Target ID", "Journey", "Target Label", "Status", "Reason", "Actions Tried", "Final Buttons"])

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

    # Journey inventory
    ws = wb.create_sheet("Journey Inventory")
    ws.append(["Journey", "Configured Step Count", "Status", "Comment"])

    reached_journeys = Counter((x.get("target", {}) or {}).get("journey", "") for x in reached)

    for journey in graph.journeys:
        if reached_journeys.get(journey.name, 0) > 0:
            status = "✅ Live explored"
            comment = "Explorer reached at least one target in this journey."
        else:
            status = "⚠️ Not live explored yet"
            comment = "Needs future explorer run, deeper policy, or test data."

        ws.append([journey.name, len(journey.step_slugs), status, comment])

    style_sheet(ws)

    if args.enhance_with_ai:
        add_ai_summary_sheet(wb, discovered)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)

    print(f"Wrote {out}")
    print(f"Attempted: {len(discovered)}, reached: {len(reached)}, blocked: {len(blocked)}, failed: {len(failed)}")
    print(f"AI enhancement: {'enabled' if args.enhance_with_ai else 'disabled'}")


if __name__ == "__main__":
    main()
