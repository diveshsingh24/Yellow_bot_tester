"""
Action executor — translates YAML plan actions into Playwright calls.

Runner is the main entry point:

    runner = Runner(page, bot_url)
    runner.open()
    for action in test_case.steps:
        runner.execute(action)

Each action type from the plan has a corresponding private method. Errors
bubble up as pytest-visible assertion failures with diagnostic messages.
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

        # Yellow.ai liveBot pages sometimes show a preview/share page first.
        # The actual chat widget opens only after clicking the bot launcher card.
        self._try_open_preview_launcher()

        # Baseline stays at 0 so the first wait_message can assert on the
        # greeting messages that appeared during page/widget load.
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
        """Send text into the bot message input."""
        if action.value is None:
            raise RunnerError("send_text requires 'value'")

        input_box = self.messenger.text_input()

        try:
            input_box.wait_for(state="visible", timeout=int(action.timeout_s * 1000))
        except PlaywrightTimeoutError as e:
            raise RunnerError(
                "Text input was not visible. This bot may currently be showing "
                "quick replies/buttons instead of allowing free-text input."
            ) from e

        input_box.fill(action.value)

        # Prefer the messenger send button. Fall back to Enter if the button selector fails.
        try:
            self.messenger.send_button().click(timeout=3000)
        except Exception:
            input_box.press("Enter")

    def _click_quick_reply(self, action: Action) -> None:
        """Click a quick-reply button by label."""
        label = action.label or action.value
        if not label:
            raise RunnerError("click_quick_reply requires 'label' or 'value'")

        button = self.messenger.quick_reply_by_label(label)

        try:
            button.first.wait_for(
                state="visible",
                timeout=int(action.timeout_s * 1000),
            )
        except PlaywrightTimeoutError as e:
            available = self._list_available_quick_replies()
            raise RunnerError(
                f"quick reply {label!r} not visible within {action.timeout_s}s. "
                f"Available quick replies: {available}"
            ) from e

        button.first.click()

    def _wait_message(self, action: Action) -> None:
        """
        Wait for a bot message beyond the current baseline that satisfies
        the requested assertion.
        """
        timeout_ms = int(action.timeout_s * 1000)

        # Give the bot a moment to finish typing if a typing indicator is visible.
        self._wait_for_typing_done(timeout_ms)

        bot_msgs = self.messenger.bot_messages()
        deadline = time.monotonic() + action.timeout_s

        last_total = 0
        last_new_texts: list[str] = []

        while time.monotonic() < deadline:
            try:
                total = bot_msgs.count()
            except Exception:
                total = 0

            last_total = total

            if total > self._bot_message_baseline:
                new_texts: list[str] = []

                for i in range(self._bot_message_baseline, total):
                    try:
                        text = bot_msgs.nth(i).inner_text(timeout=1000).strip()
                        if text:
                            new_texts.append(text)
                    except Exception:
                        continue

                if new_texts:
                    last_new_texts = new_texts

                    if self._any_matches(new_texts, action):
                        self._bot_message_baseline = total
                        return

            time.sleep(0.25)

        if last_total == 0:
            raise RunnerError(
                f"bot did not send a new message within {action.timeout_s}s "
                f"(baseline={self._bot_message_baseline}, final_count={last_total}, "
                f"expected: {self._describe_expectation(action)})"
            )

        raise RunnerError(
            f"no new bot message matched {self._describe_expectation(action)}.\n"
            f"baseline={self._bot_message_baseline}, final_count={last_total}\n"
            f"New message(s) seen:\n"
            + "\n".join(f"  - {text[:300]}" for text in last_new_texts)
        )

    def _wait_typing_done(self, action: Action) -> None:
        """Wait until the bot typing indicator disappears."""
        self._wait_for_typing_done(int(action.timeout_s * 1000))

    def _screenshot(self, action: Action) -> None:
        """Take a full-page screenshot."""
        name = action.screenshot_name or "screenshot"
        self.page.screenshot(path=f"{name}.png", full_page=True)

    def _upload_file(self, action: Action) -> None:
        """Placeholder for future file-upload support."""
        raise RunnerError("upload_file is not implemented yet")

    # ---- internals ------------------------------------------------------

    def _try_open_preview_launcher(self) -> None:
        """
        Some Yellow.ai liveBot URLs render a preview/share page first.
        This tries to click the bot launcher/card if it is visible.
        """
        # If the chat already has messages or quick replies, do nothing.
        try:
            if self.messenger.bot_messages().count() > 0:
                return
        except Exception:
            pass

        try:
            if self.messenger.quick_reply_buttons().count() > 0:
                return
        except Exception:
            pass

        launcher_candidates = [
            "button:has-text('DHL Thailand - Cloud bot')",
            "button:has-text('Virtual Assistant for DHL Thailand')",
            "text=DHL Thailand - Cloud bot",
        ]

        for selector in launcher_candidates:
            try:
                candidate = self.page.locator(selector).first
                if candidate.count() > 0:
                    candidate.click(timeout=5000)
                    self.page.wait_for_timeout(5000)
                    return
            except Exception:
                continue

    def _wait_for_typing_done(self, timeout_ms: int) -> None:
        """Wait for typing indicator to hide, but do not fail if it is absent."""
        try:
            self.messenger.typing_indicator().wait_for(
                state="hidden",
                timeout=timeout_ms,
            )
        except PlaywrightTimeoutError:
            pass
        except Exception:
            pass

    def _any_matches(self, texts: list[str], action: Action) -> bool:
        """Return True if any text satisfies the assertion in the action."""
        mode = action.assertion_mode

        if mode == "exact" and action.contains:
            return any(action.contains == text.strip() for text in texts)

        if mode == "contains" and action.contains:
            target = action.contains.lower()
            return any(target in text.lower() for text in texts)

        if mode == "contains_any" and action.contains_any:
            targets = [item.lower() for item in action.contains_any]
            return any(
                any(target in text.lower() for target in targets)
                for text in texts
            )

        if mode == "regex" and action.regex:
            pattern = re.compile(action.regex)
            return any(pattern.search(text) for text in texts)

        if mode == "semantic":
            # Semantic judgment can happen later in the analyze stage.
            # For the live runner, any bot reply is enough.
            return bool(texts)

        # If no specific assertion content is provided, accept any new bot reply.
        return bool(texts)

    def _describe_expectation(self, action: Action) -> str:
        """Build a readable description of the expected bot response."""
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
        """Return visible quick-reply labels for useful failure messages."""
        try:
            buttons = self.messenger.quick_reply_buttons()
            count = buttons.count()
            out: list[str] = []

            for i in range(count):
                try:
                    text = buttons.nth(i).inner_text(timeout=1000).strip()
                    if text:
                        out.append(text)
                except Exception:
                    continue

            return out or ["<none visible>"]
        except Exception:
            return ["<unable to list>"]

    # Dispatch table — one line per action type.
    _handlers: dict[str, Any] = {
        "send_text": _send_text,
        "click_quick_reply": _click_quick_reply,
        "wait_message": _wait_message,
        "wait_typing_done": _wait_typing_done,
        "screenshot": _screenshot,
        "upload_file": _upload_file,
    }
