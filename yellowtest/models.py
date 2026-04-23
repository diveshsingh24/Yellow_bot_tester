"""
Pydantic schemas for yellow-bot-tester.

Two concept layers:
1. Bot domain  — what we parsed from the bot JSON (read-only, typed view of the bot)
2. Test domain — what we produce from the bot (test plans, assertions, actions)

The parser produces BotGraph. The rules engine turns BotGraph → TestPlan.
"""
from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field


# =========================================================================
# Bot domain — parsed from the bot JSON
# =========================================================================


class QuickReplyOption(BaseModel):
    """A single tappable button in a quickReplies step."""

    title: str                  # what the user sees on the button
    text: str = ""              # payload sent back to bot (often empty, uses title)
    id: str                     # internal yellow.ai id, e.g. "quick_8ce24e83b623132b"
    aliases: list[str] = Field(default_factory=list)


class Step(BaseModel):
    """A single bot step (one message, one quick-reply set, one input, etc)."""

    model_config = ConfigDict(extra="ignore")  # ignore fields we don't model

    id: str = Field(alias="_id")
    slug: str
    name: str
    type: Literal[
        "text",
        "quickReplies",
        "question",
        "image",
        "name_step",
        "email_step",
        "phone_step",
        "response_cards",
    ]
    journey_id: str = Field(alias="journeyId")
    next: str | None = None
    user_input: bool = Field(default=False, alias="userInput")

    # Extracted content — populated by parser, not raw JSON
    messages: list[str] = Field(default_factory=list)           # text payloads
    image_url: str | None = None
    quick_replies_title: str | None = None
    quick_replies: list[QuickReplyOption] = Field(default_factory=list)
    output_variable: str | None = None                          # e.g. "userName" or "email"


class Journey(BaseModel):
    """A logical flow in the bot (Main Menu, Track Parcel, Change Language, etc)."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(alias="_id")
    slug: str
    name: str
    description: str = ""
    start: str | None = None                   # entry node — may be a conditional or step slug
    step_slugs: list[str] = Field(default_factory=list)   # all steps this journey contains
    is_default: bool = Field(default=False, alias="defaultJourney")
    is_fallback: bool = Field(default=False, alias="fallbackJourney")


class Intent(BaseModel):
    """An NLU intent + its training utterances."""

    id: str = Field(alias="_id")
    slug: str
    name: str
    utterances: list[str] = Field(default_factory=list)
    attached_workflows: dict[str, str] = Field(default_factory=dict, alias="attachedWorkflows")


class BotGraph(BaseModel):
    """Full typed view of a parsed bot. The spine object for everything downstream."""

    bot_id: str
    journeys: list[Journey]
    steps: dict[str, Step] = Field(default_factory=dict)       # indexed by slug
    steps_by_id: dict[str, Step] = Field(default_factory=dict)  # indexed by _id
    intents: list[Intent] = Field(default_factory=list)

    def step(self, slug: str) -> Step | None:
        return self.steps.get(slug)

    def journey_by_name(self, name: str) -> Journey | None:
        return next((j for j in self.journeys if j.name == name), None)

    @property
    def default_journey(self) -> Journey | None:
        return next((j for j in self.journeys if j.is_default), None)

    @property
    def fallback_journey(self) -> Journey | None:
        return next((j for j in self.journeys if j.is_fallback), None)


# =========================================================================
# Test domain — what we emit as a test plan
# =========================================================================

ActionType = Literal[
    "send_text",
    "click_quick_reply",
    "wait_message",
    "wait_typing_done",
    "upload_file",
    "screenshot",
]

AssertionMode = Literal["exact", "contains", "contains_any", "regex", "semantic"]


class Action(BaseModel):
    """One step in a test case — a thing the runner does or asserts."""

    action: ActionType

    # send_text / click_quick_reply
    value: str | None = None
    label: str | None = None

    # wait_message assertions
    contains: str | None = None
    contains_any: list[str] | None = None
    regex: str | None = None
    assertion_mode: AssertionMode = "contains"
    expected_intent: str | None = None       # used only in semantic mode

    # timing + misc
    timeout_s: float = 10.0
    screenshot_name: str | None = None


class TestCase(BaseModel):
    """One end-to-end scenario, e.g. 'Language selection via English quick reply'."""

    id: str                                  # TC-001, TC-quickreply-lang-001, etc
    scenario: str
    journey: str                             # name of the journey being exercised
    tags: list[str] = Field(default_factory=list)
    steps: list[Action]


class TestPlan(BaseModel):
    """Top-level test plan — what the CLI emits and the runner consumes."""

    bot_id: str
    version: str = "1"
    cases: list[TestCase]