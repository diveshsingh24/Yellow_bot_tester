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
import re
from pathlib import Path
from typing import Any

from yellowtest.models import (
    BotGraph,
    ConditionalNode,
    Edge,
    Intent,
    Journey,
    QuickReplyOption,
    Step,
    StepActionNode,
)

log = logging.getLogger(__name__)


# Template variables like {{user.firstName}} or {{{user.name}}} cannot be used
# as assertion targets because the bot interpolates them at runtime.
_TEMPLATE_VAR_PATTERN = re.compile(r"\{\{+\s*[\w.]+\s*\}\}+")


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
    for step in payload.get("steps", []):
        if step.get("botId"):
            return step["botId"]
    return payload.get("botConfig", {}).get("botId", "unknown")


# ---- intents ---------------------------------------------------------------


def _parse_intents(payload: dict[str, Any]) -> list[Intent]:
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


_EDGE_PATTERN = re.compile(r"^e#([^#]+)##(.+)$")


def _parse_edges(raw_edges: list[str]) -> list[Edge]:
    """
    Parse edge strings of the form 'e#<from_slug>##<trigger>'.

    Triggers we care about:
      - 'default' — the step's unconditional `next` pointer
      - 'quick_<option_id>' — which QR option fires this edge
      - 'r<rule_id>' — a named rule on a conditional node
    """
    out: list[Edge] = []
    for e in raw_edges:
        m = _EDGE_PATTERN.match(e)
        if not m:
            continue
        from_slug, trigger = m.group(1), m.group(2)
        out.append(Edge(from_node=from_slug, trigger=trigger))
    return out


def _parse_conditional_nodes(raw: Any) -> dict[str, ConditionalNode]:
    """
    Parse `conditionalNodes` — the if/else logic between steps.

    Shape (as seen in DHL bot):
      "cobb66815f08542b22": {
        "rules": [{"id": "r...", "variableKey": "selectedLanguage", ...,
                   "expressionTest": "english", "next": "__stepaction__sa..."}],
        "defaultRule": {"next": "__stepaction__sa..."}
      }
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, ConditionalNode] = {}
    for node_id, body in raw.items():
        if not isinstance(body, dict):
            continue
        rules: list[dict[str, str]] = []
        for rule in body.get("rules", []) or []:
            if not isinstance(rule, dict):
                continue
            rules.append(
                {
                    "id": rule.get("id", ""),
                    "variable": rule.get("variableKey", ""),
                    "expression": rule.get("expression", ""),
                    "value": str(rule.get("expressionTest", "")),
                    "next": rule.get("next") or "",
                }
            )
        default_next: str | None = None
        dr = body.get("defaultRule")
        if isinstance(dr, dict):
            default_next = dr.get("next")
        out[node_id] = ConditionalNode(
            id=node_id, rules=rules, default_next=default_next
        )
    return out


def _parse_step_action_nodes(raw: Any) -> dict[str, StepActionNode]:
    """
    Parse `stepActionNodes` — side-effect nodes between steps.

    Shape:
      "sab44a9fb00a79bc36": {
        "actions": [{"type": "setLanguage", ...}],
        "next": "7c2f4fb50126df16"
      }

    Note: `next` can be null for terminal action nodes.
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, StepActionNode] = {}
    for node_id, body in raw.items():
        if not isinstance(body, dict):
            continue
        action_types = [
            a.get("type", "")
            for a in (body.get("actions") or [])
            if isinstance(a, dict)
        ]
        out[node_id] = StepActionNode(
            id=node_id,
            action_types=action_types,
            next=body.get("next"),
        )
    return out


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
                edges=_parse_edges(raw.get("edges", []) or []),
                conditional_nodes=_parse_conditional_nodes(
                    raw.get("conditionalNodes")
                ),
                step_action_nodes=_parse_step_action_nodes(
                    raw.get("stepActionNodes")
                ),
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

        prompt = _first_prompt(raw)
        if prompt is not None:
            _populate_content(step_kwargs, raw["type"], prompt)

        steps.append(Step(**step_kwargs))
    return steps


def _first_prompt(raw_step: dict[str, Any]) -> dict[str, Any] | None:
    prompts_v2 = raw_step.get("promptsV2") or {}
    channel = prompts_v2.get("yellowmessenger") or []
    return channel[0] if channel else None


def _populate_content(
    kwargs: dict[str, Any],
    step_type: str,
    prompt: dict[str, Any],
) -> None:
    """
    Fill messages / image_url / quick_replies from the raw prompt block.

    Preference order for message text:
      1. Top-level `messages` if non-empty and non-template
      2. `locale.en.messages` (English — preferred for assertions)
      3. Any other locale as last-resort fallback
    """
    top_level_msgs = _extract_messages_from_block(prompt)
    if _all_templatey_or_empty(top_level_msgs):
        top_level_msgs = []

    if not top_level_msgs:
        top_level_msgs = _extract_locale_messages(prompt.get("locale"), prefer="en")

    kwargs["messages"] = top_level_msgs

    if step_type == "image":
        kwargs["image_url"] = prompt.get("image")

    if step_type == "quickReplies":
        qr = prompt.get("quickReplies") or {}
        title_list = qr.get("title") or []
        title_text = None
        if title_list and isinstance(title_list[0], dict):
            title_text = title_list[0].get("value")
        # Reject template-only titles
        if title_text and _is_template_only(title_text):
            title_text = None
        kwargs["quick_replies_title"] = title_text

        kwargs["quick_replies"] = [
            QuickReplyOption(
                title=(o.get("title") or {}).get("value", ""),
                text=o.get("text", "") or "",
                id=o.get("id", ""),
                aliases=o.get("aliases", []) or [],
            )
            for o in (qr.get("options") or [])
        ]


def _extract_messages_from_block(block: Any) -> list[str]:
    """Pull `messages` out of a block (raw dict shape varies)."""
    if not isinstance(block, dict):
        return []
    raw = block.get("messages")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for m in raw:
        if isinstance(m, dict):
            value = m.get("value", "")
            if value and not _is_template_only(value):
                out.append(value)
        elif isinstance(m, str):
            if m and not _is_template_only(m):
                out.append(m)
    return out


def _extract_locale_messages(
    locale: Any, *, prefer: str = "en"
) -> list[str]:
    """
    Pull messages from locale block, preferring a specific language.

    Search order: preferred lang → en → th → any other non-empty.
    """
    if not isinstance(locale, dict):
        return []

    search_order: list[str] = [prefer, "en", "th"]
    for k in locale.keys():
        if k not in search_order:
            search_order.append(k)

    for lang in search_order:
        if lang not in locale:
            continue
        msgs = _extract_messages_from_block(locale[lang])
        if msgs:
            return msgs
    return []


def _all_templatey_or_empty(msgs: list[str]) -> bool:
    """True if every message is empty or consists entirely of template variables."""
    if not msgs:
        return True
    return all((not m.strip()) or _is_template_only(m) for m in msgs)


def _is_template_only(text: str) -> bool:
    """True if the string is ONLY template variables with no literal content."""
    if not text:
        return True
    stripped = _TEMPLATE_VAR_PATTERN.sub("", text).strip()
    return not stripped


def strip_templates(text: str) -> str:
    """
    Remove template variables from text, leaving the literal surrounding text.

    '{{{user.firstName}}} could you please...' -> 'could you please...'
    Used by the rules generator to produce assertion-worthy snippets.
    """
    cleaned = _TEMPLATE_VAR_PATTERN.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_output(raw_output: Any) -> str | None:
    if raw_output is None:
        return None
    if isinstance(raw_output, str):
        return raw_output
    if isinstance(raw_output, dict):
        return raw_output.get("data") or raw_output.get("type")
    return None