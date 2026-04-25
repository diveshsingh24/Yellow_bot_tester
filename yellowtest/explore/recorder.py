"""
Recording helpers for runtime exploration.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import yaml

from yellowtest.explore.state import ExplorationResult


def write_jsonl(path: str | Path, results: list[ExplorationResult]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")


def write_yaml(path: str | Path, results: list[ExplorationResult]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    data = [asdict(result) for result in results]

    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def write_runnable_plan(
    path: str | Path,
    *,
    bot_id: str,
    results: list[ExplorationResult],
) -> None:
    """
    Convert reached exploration paths into a runnable test plan.

    Only reached paths are emitted.
    """
    cases = []

    for index, result in enumerate(results, start=1):
        if result.status != "reached":
            continue

        steps = [
            {
                "action": "reset_conversation",
                "timeout_s": 15.0,
            }
        ]

        for action in result.actions:
            if action.action == "click_quick_reply" and action.label:
                steps.append(
                    {
                        "action": "click_quick_reply",
                        "label": action.label,
                        "timeout_s": 15.0,
                    }
                )
                steps.append(
                    {
                        "action": "wait_message",
                        "assertion_mode": "semantic",
                        "expected_intent": f"Bot responds after clicking {action.label}",
                        "timeout_s": 30.0,
                    }
                )

            elif action.action == "send_text" and action.value:
                steps.append(
                    {
                        "action": "send_text",
                        "value": action.value,
                        "timeout_s": 10.0,
                    }
                )
                steps.append(
                    {
                        "action": "wait_message",
                        "assertion_mode": "semantic",
                        "expected_intent": f"Bot responds after input {action.value}",
                        "timeout_s": 30.0,
                    }
                )

        cases.append(
            {
                "id": f"DX-{index:04d}",
                "scenario": f"Dynamically discovered path to: {result.target.label}",
                "journey": result.target.journey,
                "tags": ["dynamic-explorer", result.target.category],
                "steps": steps,
            }
        )

    plan = {
        "bot_id": bot_id,
        "version": "dynamic-explorer",
        "cases": cases,
    }

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(plan, f, sort_keys=False, allow_unicode=True)
