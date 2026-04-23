"""
Parse a Yellow.ai bot JSON export into a typed BotGraph.

No LLM. No heuristics that could silently drift. Every field is pulled from
an explicit JSON path; anything unexpected logs a warning but does not fail.

Usage:
    from yellowtest.ingest.parse_bot_json import parse
    graph = parse("dhlThailand.json")
    print(len(graph.steps), "steps across", len(graph.journeys), "journeys")
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from yellowtest.models import (
    BotGraph,
    Intent,
    Journey,
    QuickReplyOption,
    Step,
)

log = logging.getLogger(__name__)


def parse(path: str | Path) -> BotGraph:
    """Read a bot JSON file and return a validated BotGraph."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    payload = _unwrap(raw)
    bot_id = _extract_bot_id(payload)

    intents = _parse_intents(payload)
    journeys = _parse_journeys(payload)
    steps_list = _parse_steps(payload)

    steps_by_slug = {s.slug: s for s in steps_list}
    steps_by_id = {s.id: s for s in steps_list}

    return BotGraph(
        bot_id=bot_id,
        journeys=journeys,
        steps=steps_by_slug,
        steps_by_id=steps_by_id,
        intents=intents,
    )


# ---- unwrap helpers --------------------------------------------------------


def _unwrap(raw: dict[str, Any]) -> dict[str, Any]:
    """Yellow.ai exports wrap the real payload in {success, data: {data: {...}}}."""
    if "data" in raw and isinstance(raw["data"], dict) and "data" in raw["data"]:
        return raw["data"]["data"]
    if "data" in raw and isinstance(raw["data"], dict):
        return raw["data"]
    return raw


def _extract_bot_id(payload: dict[str, Any]) -> str:
    # Every step carries botId; pick any one. Falls back to botConfig if needed.
    for step in payload.get("steps", []):
        if step.get("botId"):
            return step["botId"]
    return payload.get("botConfig", {}).get("botId", "unknown")


# ---- intents ---------------------------------------------------------------


def _parse_intents(payload: dict[str, Any]) -> list[Intent]:
    """Link each NLU intent to its training utterances."""
    utterances_by_intent: dict[str, list[str]] = {}
    for t in payload.get("training", []):
        intent_slug = t.get("intent")
        if not intent_slug:
            continue
        utterances_by_intent.setdefault(intent_slug, []).extend(
            u["text"] for u in t.get("utterances", []) if u.get("text")
        )

    intents: list[Intent] = []
    for raw in payload.get("nluIntents", []):
        if raw.get("deleted"):
            continue
        intents.append(
            Intent(
                _id=raw["_id"],
                slug=raw["slug"],
                name=raw["name"],
                utterances=utterances_by_intent.get(raw["slug"], []),
                attachedWorkflows=raw.get("attachedWorkflows", {}),
            )
        )
    return intents


# ---- journeys --------------------------------------------------------------


def _parse_journeys(payload: dict[str, Any]) -> list[Journey]:
    journeys: list[Journey] = []
    for raw in payload.get("journeys", []):
        if raw.get("deleted"):
            continue
        step_slugs = [s["slug"] for s in raw.get("steps", []) if s.get("slug")]
        journeys.append(
            Journey(
                _id=raw["_id"],
                slug=raw["slug"],
                name=raw.get("name", ""),
                description=raw.get("description", "") or "",
                start=raw.get("start"),
                step_slugs=step_slugs,
                defaultJourney=bool(raw.get("defaultJourney")),
                fallbackJourney=bool(raw.get("fallbackJourney")),
            )
        )
    return journeys


# ---- steps -----------------------------------------------------------------


_ALLOWED_STEP_TYPES = {
    "text",
    "quickReplies",
    "question",
    "image",
    "name_step",
    "email_step",
    "phone_step",
    "response_cards",
}


def _parse_steps(payload: dict[str, Any]) -> list[Step]:
    steps: list[Step] = []
    for raw in payload.get("steps", []):
        if raw.get("deleted"):
            continue
        if raw.get("type") not in _ALLOWED_STEP_TYPES:
            log.debug("skipping unsupported step type: %s", raw.get("type"))
            continue

        # Required fields
        step_kwargs: dict[str, Any] = {
            "_id": raw["_id"],
            "slug": raw["slug"],
            "name": raw.get("name", ""),
            "type": raw["type"],
            "journeyId": raw["journeyId"],
            "next": raw.get("next"),
            "userInput": bool(raw.get("userInput")),
            "output_variable": _extract_output(raw.get("output")),
        }

        # Prompt content
        prompt = _first_prompt(raw)
        if prompt is not None:
            _populate_content(step_kwargs, raw["type"], prompt)

        steps.append(Step(**step_kwargs))
    return steps


def _first_prompt(raw_step: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the first messenger-channel prompt block from a step."""
    prompts_v2 = raw_step.get("promptsV2") or {}
    channel = prompts_v2.get("yellowmessenger") or []
    return channel[0] if channel else None


def _populate_content(
    kwargs: dict[str, Any],
    step_type: str,
    prompt: dict[str, Any],
) -> None:
    """Fill messages / image_url / quick_replies from the raw prompt block."""

    # Some steps use top-level `messages`, others stash the real content inside
    # `locale.{lang}.messages`. Pick whichever has non-empty content, preferring
    # the top level when it's populated.
    top_level_msgs = _extract_messages(prompt.get("messages"))
    if top_level_msgs:
        kwargs["messages"] = top_level_msgs
    else:
        kwargs["messages"] = _extract_locale_messages(prompt.get("locale"))

    if step_type == "image":
        kwargs["image_url"] = prompt.get("image")

    if step_type == "quickReplies":
        qr = prompt.get("quickReplies") or {}
        title_list = qr.get("title") or []
        kwargs["quick_replies_title"] = (
            title_list[0].get("value") if title_list and isinstance(title_list[0], dict) else None
        )
        kwargs["quick_replies"] = [
            QuickReplyOption(
                title=(o.get("title") or {}).get("value", ""),
                text=o.get("text", "") or "",
                id=o.get("id", ""),
                aliases=o.get("aliases", []) or [],
            )
            for o in (qr.get("options") or [])
        ]


def _extract_messages(raw: Any) -> list[str]:
    """Normalise a `messages` array that may contain dicts OR bare strings."""
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for m in raw:
        if isinstance(m, dict):
            value = m.get("value", "")
            if value:
                out.append(value)
        elif isinstance(m, str):
            if m:  # skip empty strings
                out.append(m)
        # silently skip anything else
    return out


def _extract_locale_messages(locale: Any) -> list[str]:
    """Pull messages from the first non-empty locale block, if present."""
    if not isinstance(locale, dict):
        return []
    for _lang_code, block in locale.items():
        if not isinstance(block, dict):
            continue
        msgs = _extract_messages(block.get("messages"))
        if msgs:
            return msgs
    return []


def _extract_output(raw_output: Any) -> str | None:
    """Normalise the `output` field — sometimes a string, sometimes a dict."""
    if raw_output is None:
        return None
    if isinstance(raw_output, str):
        return raw_output
    if isinstance(raw_output, dict):
        # shape: {"type": "user", "data": "email"}
        return raw_output.get("data") or raw_output.get("type")
    return None