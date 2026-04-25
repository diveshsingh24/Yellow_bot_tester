"""
Runtime exploration state models.

These models are intentionally lightweight dataclasses, not Pydantic models,
because exploration state is transient and written to JSON/YAML reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ButtonInfo:
    label: str
    text: str = ""
    aria: str = ""
    selector_hint: str = ""
    visible: bool = True


@dataclass
class BotState:
    body_text: str
    buttons: list[ButtonInfo] = field(default_factory=list)
    input_visible: bool = False

    def button_labels(self) -> list[str]:
        return [button.label for button in self.buttons if button.label]


@dataclass
class ExplorationTarget:
    id: str
    category: str
    journey: str
    label: str
    source_step: str = ""


@dataclass
class ExplorationAction:
    action: str
    label: str | None = None
    value: str | None = None
    reason: str = ""


@dataclass
class ExplorationResult:
    target: ExplorationTarget
    status: str
    reason: str
    actions: list[ExplorationAction] = field(default_factory=list)
    final_text: str = ""
    final_buttons: list[str] = field(default_factory=list)
