"""
Pydantic schemas for yellow-bot-tester.

Two concept layers:
1. Bot domain  — what we parsed from the bot JSON (read-only, typed view of the bot)
2. Test domain — what we produce from the bot (test plans, assertions, actions)

The parser produces BotGraph. The rules engine turns BotGraph → TestPlan.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# =========================================================================
# Bot domain — parsed from the bot JSON
# =========================================================================


class QuickReplyOption(BaseModel):
    """A single tappable button in a quickReplies step."""

    title: str
    text: str = ""
    id: str
    aliases: list[str] = Field(default_factory=list)


class Step(BaseModel):
    """A single bot step (one message, one quick-reply set, one input, etc)."""

    model_config = ConfigDict(extra="ignore")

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

    messages: list[str] = Field(default_factory=list)
    image_url: str | None = None
    quick_replies_title: str | None = None
    quick_replies: list[QuickReplyOption] = Field(default_factory=list)
    output_variable: str | None = None


class Edge(BaseModel):
    """A directional link between two nodes in a journey graph."""

    from_node: str
    trigger: str  # "default", "quick_<id>", "r<rule_id>"


class ConditionalNode(BaseModel):
    """An if/else node between steps (e.g. check a variable value)."""

    id: str
    rules: list[dict[str, str]] = Field(default_factory=list)
    default_next: str | None = None


class StepActionNode(BaseModel):
    """A side-effect node between steps (setLanguage, API call, variable set)."""

    id: str
    action_types: list[str] = Field(default_factory=list)
    next: str | None = None


class Journey(BaseModel):
    """A logical flow in the bot."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(alias="_id")
    slug: str
    name: str
    description: str = ""
    start: str | None = None
    step_slugs: list[str] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    conditional_nodes: dict[str, ConditionalNode] = Field(default_factory=dict)
    step_action_nodes: dict[str, StepActionNode] = Field(default_factory=dict)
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
    """Full typed view of a parsed bot."""

    bot_id: str
    journeys: list[Journey]
    steps: dict[str, Step] = Field(default_factory=dict)
    steps_by_id: dict[str, Step] = Field(default_factory=dict)
    intents: list[Intent] = Field(default_factory=list)

    def step(self, slug: str) -> Step | None:
        return self.steps.get(slug)

    def journey_by_name(self, name: str) -> Journey | None:
        return next((j for j in self.journeys if j.name == name), None)

    def journey_by_id(self, journey_id: str) -> Journey | None:
        return next((j for j in self.journeys if j.id == journey_id), None)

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
    "reset_conversation",
]

AssertionMode = Literal["exact", "contains", "contains_any", "regex", "semantic"]


class Action(BaseModel):
    """One step in a test case — a thing the runner does or asserts."""

    action: ActionType

    value: str | None = None
    label: str | None = None

    contains: str | None = None
    contains_any: list[str] | None = None
    regex: str | None = None
    assertion_mode: AssertionMode = "contains"
    expected_intent: str | None = None

    timeout_s: float = 10.0
    screenshot_name: str | None = None


class TestCase(BaseModel):
    """One end-to-end scenario."""

    id: str
    scenario: str
    journey: str
    tags: list[str] = Field(default_factory=list)
    steps: list[Action]


class TestPlan(BaseModel):
    """Top-level test plan."""

    bot_id: str
    version: str = "1"
    cases: list[TestCase]