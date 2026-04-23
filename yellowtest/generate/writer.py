"""
Serialise a TestPlan to / from YAML.

YAML is the wire format for test plans so they can be:
  - Hand-edited by humans
  - Version-controlled readably
  - Diffed between runs
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from yellowtest.models import TestPlan


def dump_plan(plan: TestPlan, path: str | Path) -> Path:
    """Write a plan to YAML. Creates parent directories if missing."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # model_dump(mode="json") normalises Literals, dates, etc. into YAML-safe scalars
    payload: dict[str, Any] = plan.model_dump(mode="json", exclude_none=True)

    with dest.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            payload,
            f,
            sort_keys=False,           # preserve field order for readability
            allow_unicode=True,        # Thai/emoji in bot messages
            default_flow_style=False,  # block style — easier to diff
            width=100,
        )
    return dest


def load_plan(path: str | Path) -> TestPlan:
    """Read a YAML plan file back into a validated TestPlan."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TestPlan(**raw)