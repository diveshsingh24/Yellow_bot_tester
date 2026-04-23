"""
Action executor — translates YAML plan actions into Playwright calls.

Runner is the main entry point:

    runner = Runner(page, bot_url)
    runner.open()
    for action in test_case.steps:
        runner.execute(action)

Each action type from the plan has a corresponding private method. When the
plan adds new action types, add a branch to `execute` and implement the
handler. Errors bubble up as pytest-visible assertion failures with
diagnostic messages.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError

from yellowtest.models import Action
from yellowtest.run.messenger import Messenger

log = logging.getLogger(__name__)


class RunnerError(AssertionError):
    """Raised when an action fails. Inherits AssertionError so pytest treats it as a failure."""


class Runner:
    """Drives a single test case against the live bot."""

    def __init__(self, page: Page, bot_url: str) -> None:
        self.page = page
        self.bot_url = bot_url
        self.messenger = Messenger(page=page)
        self._bot_message_baseline: int = 0

    def open(self) -> None:
        """Navigate to the bot and prepare for test actions."""
        log.debug("opening bot: %s", self.bot_url)
        self.messenger.open(self.bot_url)
        # Baseline stays at 0 — the first wait_message can assert on the
        # greeting messages that appear during page load.
        self._bot_message_baseline = 0
        log.debug("bot opened, baseline=0")

    # ---- dispatch -------------------------------------------------------

    def execute(self, action: Action) -> None:
        """Execute one action from the test plan."""
        log.debug("action: %s", action.model_dump(exclude_none=True))
        handler = self._handlers.get(action.action)
        if handler is None:
            raise RunnerError(f"Unknown action: {action.action}")
        handler(self, action)

    # ---- individual actions ---------------------------------------------

    def _send_text(self, action: Action) -> None:
        if action.value is None:
            raise RunnerError("send_text requires 'value'")
        input_box = self.messenger.text_input()
        input_box.wait_for(state="visible", timeout=int(action.timeout_s * 1000))
        input_box.fill(action.value)
        self.messenger.send_button().click()

    def _click_quick_reply(self, action: Action) -> None:
        if not action.label:
            raise RunnerError("click_quick_reply requires 'label'")
        button = self.messenger.quick_reply_by_label(action.label)
        try:
            button.first.wait_for(
                state="visible", timeout=int(action.timeout_s * 1000)
            )
        except PlaywrightTimeoutError as e:
            available = self._list_available_quick_replies()
            raise RunnerError(
                f"quick reply '{action.label}' not visible within "
                f"{action.timeout_s}s. Available: {available}"
            ) from e
        button.first.click()

    def _wait_message(self, action: Action) -> None:
        """
        Wait for a bot message (beyond the current baseline) that satisfies
        the assertion.

        Uses the FrameLocator API so it works across cross-origin iframes
        (yellow.ai's chat iframe is on a different subdomain from the host).
        """
        # Give the bot a moment to start typing if it's going to
        self._wait_for_typing_done(int(action.timeout_s * 1000))

        bot_msgs = self.messenger.bot_messages()

        # Poll until bot_msgs.count() > baseline
        deadline = time.monotonic() + action.timeout_s
        last_count = 0
        while time.monotonic() < deadline:
            try:
                last_count = bot_msgs.count()
            except Exception:
                last_count = 0
            if last_count > self._bot_message_baseline:
                break
            time.sleep(0.25)
        else:
            raise RunnerError(
                f"bot did not send a new message within {action.timeout_s}s "
                f"(baseline={self._bot_message_baseline}, final_count={last_count}, "
                f"expected: {self._describe_expectation(action)})"
            )

        # Let messages finish animating in before reading their text
        time.sleep(0.3)

        # Inspect every new bot message for a match
        total = bot_msgs.count()
        new_texts: list[str] = []
        for i in range(self._bot_message_baseline, total):
            try:
                text = bot_msgs.nth(i).inner_text(timeout=5_000)
                new_texts.append(text)
            except Exception as e:
                log.debug("couldn't read message %d: %s", i, e)

        log.debug("new bot messages: %s", [t[:60] for t in new_texts])

        if not self._any_matches(new_texts, action):
            raise RunnerError(
                f"no new bot message matched {self._describe_expectation(action)}.\n"
                f"Got {len(new_texts)} new message(s):\n"
                + "\n".join(f"  - {t[:200]}" for t in new_texts)
            )

        # Advance baseline so the next wait_message looks at even-newer msgs
        self._bot_message_baseline = total

    def _wait_typing_done(self, action: Action) -> None:
        self._wait_for_typing_done(int(action.timeout_s * 1000))

    def _screenshot(self, action: Action) -> None:
        name = action.screenshot_name or "screenshot"
        self.page.screenshot(path=f"{name}.png", full_page=True)

    def _upload_file(self, action: Action) -> None:
        raise RunnerError("upload_file is not implemented yet")

    # ---- internals ------------------------------------------------------

    def _wait_for_typing_done(self, timeout_ms: int) -> None:
        try:
            self.messenger.typing_indicator().wait_for(
                state="hidden", timeout=timeout_ms
            )
        except PlaywrightTimeoutError:
            pass

    def _any_matches(self, texts: list[str], action: Action) -> bool:
        mode = action.assertion_mode

        if mode == "exact" and action.contains:
            return any(action.contains == t.strip() for t in texts)

        if mode == "contains" and action.contains:
            target = action.contains.lower()
            return any(target in t.lower() for t in texts)

        if mode == "contains_any" and action.contains_any:
            targets = [c.lower() for c in action.contains_any]
            return any(any(t in text.lower() for t in targets) for text in texts)

        if mode == "regex" and action.regex:
            pattern = re.compile(action.regex)
            return any(pattern.search(t) for t in texts)

        if mode == "semantic":
            return bool(texts)

        return bool(texts)

    def _describe_expectation(self, action: Action) -> str:
        parts = [f"mode={action.assertion_mode}"]
        if action.contains:
            parts.append(f"contains={action.contains!r}")
        if action.contains_any:
            parts.append(f"contains_any={action.contains_any!r}")
        if action.regex:
            parts.append(f"regex={action.regex!r}")
        if action.expected_intent:
            parts.append(f"intent={action.expected_intent!r}")
        return ", ".join(parts)

    def _list_available_quick_replies(self) -> list[str]:
        try:
            buttons = self.messenger.quick_reply_buttons()
            count = buttons.count()
            return [buttons.nth(i).inner_text().strip() for i in range(count)]
        except Exception:
            return ["<unable to list>"]

    _handlers: dict[str, Any] = {
        "send_text": _send_text,
        "click_quick_reply": _click_quick_reply,
        "wait_message": _wait_message,
        "wait_typing_done": _wait_typing_done,
        "screenshot": _screenshot,
        "upload_file": _upload_file,
    }