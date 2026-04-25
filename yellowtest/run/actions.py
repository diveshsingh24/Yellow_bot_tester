"""
Action executor — translates YAML plan actions into Playwright calls.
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

        # Used when Yellow.ai reopens in an existing session with only "Home".
        self._skip_next_bootstrap_input: bool = False
        self._skip_next_wait_message: bool = False

    def open(self) -> None:
        """Navigate to the bot and prepare for test actions.

        Yellow.ai may persist conversation state even after storage/cookie
        clearing. The runner therefore also handles already-progressed sessions
        at click time by using Home as a recovery point.
        """
        log.debug("opening bot fresh: %s", self.bot_url)

        self._clear_browser_state()

        self.messenger.open(self.bot_url)
        self._try_open_preview_launcher()

        self._bot_message_baseline = 0
        self._skip_next_bootstrap_input = False
        self._skip_next_wait_message = False
        log.debug("bot opened, baseline=0")

    def _clear_browser_state(self) -> None:
        """Clear browser state so each test tries to start from a fresh bot conversation."""
        try:
            self.page.context.clear_cookies()
        except Exception:
            pass

        try:
            self.page.goto("about:blank", wait_until="domcontentloaded", timeout=10000)
        except Exception:
            pass

        try:
            self.page.add_init_script(
                """
                try { window.localStorage.clear(); } catch (e) {}
                try { window.sessionStorage.clear(); } catch (e) {}
                """
            )
        except Exception:
            pass

    # ---- dispatch -------------------------------------------------------

    def execute(self, action: Action) -> None:
        """Execute one action from the test plan."""
        log.debug("action: %s", action.model_dump(exclude_none=True))

        handler = self._handlers.get(action.action)
        if handler is None:
            raise RunnerError(f"Unknown action: {action.action}")

        handler(self, action)

    # ---- individual actions ---------------------------------------------

    def _reset_conversation(self, action: Action) -> None:
        """Reset conversation before a test case."""
        log.debug("resetting conversation")
        self.open()

    def _send_text(self, action: Action) -> None:
        """Send text into the bot message input."""
        if action.value is None:
            raise RunnerError("send_text requires 'value'")

        # If Yellow.ai reopened directly at Home/main menu, the generated
        # deep-walker bootstrap still contains a placeholder name input.
        # Skip that one synthetic bootstrap input.
        if self._skip_next_bootstrap_input and action.value.strip().lower() in {
            "test",
            "test user",
        }:
            log.debug("skipping bootstrap input because session is already past onboarding")
            self._skip_next_bootstrap_input = False
            self._skip_next_wait_message = True
            return

        input_box = self.messenger.text_input()

        try:
            input_box.wait_for(state="visible", timeout=int(action.timeout_s * 1000))
        except PlaywrightTimeoutError as e:
            visible = self._debug_visible_state()
            raise RunnerError(
                "Text input was not visible. This bot may currently be showing "
                "quick replies/buttons instead of allowing free-text input.\n"
                f"{visible}"
            ) from e

        # Any wait_message after this send should wait for messages produced
        # after this user action, not stale messages already on screen.
        self._bot_message_baseline = self._current_bot_message_count()

        input_box.fill(action.value)

        try:
            self.messenger.send_button().click(timeout=3000)
        except Exception:
            input_box.press("Enter")

    def _click_quick_reply(self, action: Action) -> None:
        """Click a quick-reply/menu button by label."""
        label = action.label or action.value
        if not label:
            raise RunnerError("click_quick_reply requires 'label' or 'value'")

        try:
            self._click_label(label, timeout_s=action.timeout_s)
            return
        except PlaywrightTimeoutError:
            pass

        # Recovery 1:
        # Deep walker path starts with English, but Yellow.ai reopened in an
        # already-progressed session showing only Home. Treat Home as "already
        # past language/onboarding", click it, and skip the synthetic name input.
        if _is_english_label(label) and self._button_visible("Home", timeout_s=2):
            log.debug("English not visible; using Home recovery for existing Yellow.ai session")
            self._click_label("Home", timeout_s=5)
            self.page.wait_for_timeout(3000)

            self._skip_next_wait_message = True
            self._skip_next_bootstrap_input = True
            return

        # Recovery 2:
        # If any target quick reply is missing but Home is visible, click Home,
        # wait for the main menu, then retry the target once.
        if label.strip().lower() != "home" and self._button_visible("Home", timeout_s=2):
            log.debug("target %r not visible; clicking Home then retrying", label)
            self._click_label("Home", timeout_s=5)
            self.page.wait_for_timeout(3000)

            try:
                self._click_label(label, timeout_s=10)
                return
            except PlaywrightTimeoutError:
                pass

        available = self._list_available_quick_replies()
        raise RunnerError(
            f"quick reply {label!r} not visible within {action.timeout_s}s. "
            f"Available quick replies: {available}\n"
            f"{self._debug_visible_state()}"
        )

    def _wait_message(self, action: Action) -> None:
        """
        Wait for a bot message beyond the current baseline that satisfies
        the requested assertion.
        """
        if self._skip_next_wait_message:
            log.debug("skipping wait_message after recovered/no-op bootstrap action")
            self._skip_next_wait_message = False
            return

        timeout_ms = int(action.timeout_s * 1000)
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

                        # Yellow.ai often sends multiple bot messages in a burst.
                        # Without settling, the runner can send the next input too early
                        # while the bot is still printing onboarding/name prompts.
                        self._wait_for_message_stream_to_settle(bot_msgs)
                        self._bot_message_baseline = self._current_bot_message_count()
                        return

            time.sleep(0.25)

        if last_total == 0:
            raise RunnerError(
                f"bot did not send a new message within {action.timeout_s}s "
                f"(baseline={self._bot_message_baseline}, final_count={last_total}, "
                f"expected: {self._describe_expectation(action)})\n"
                f"{self._debug_visible_state()}"
            )

        raise RunnerError(
            f"no new bot message matched {self._describe_expectation(action)}.\n"
            f"baseline={self._bot_message_baseline}, final_count={last_total}\n"
            f"New message(s) seen:\n"
            + "\n".join(f"  - {text[:300]}" for text in last_new_texts)
            + "\n"
            + self._debug_visible_state()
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

    def _current_bot_message_count(self) -> int:
        """Best-effort current bot message count."""
        try:
            return self.messenger.bot_messages().count()
        except Exception:
            return 0

    def _wait_for_message_stream_to_settle(
        self,
        bot_msgs,
        *,
        settle_s: float = 1.5,
        max_s: float = 6.0,
    ) -> None:
        """
        Wait until bot message count stops changing briefly.

        This prevents the runner from sending the next input while Yellow.ai
        is still rendering a multi-message response burst.
        """
        deadline = time.monotonic() + max_s
        last_count = -1
        stable_since: float | None = None

        while time.monotonic() < deadline:
            try:
                current = bot_msgs.count()
            except Exception:
                return

            if current != last_count:
                last_count = current
                stable_since = time.monotonic()
            elif stable_since is not None and (time.monotonic() - stable_since) >= settle_s:
                return

            time.sleep(0.25)

    def _click_label(self, label: str, timeout_s: float) -> None:
        button = self.messenger.quick_reply_by_label(label).first
        button.wait_for(state="visible", timeout=int(timeout_s * 1000))

        # Any wait_message after this click should wait for messages produced
        # after this user action, not stale messages already on screen.
        self._bot_message_baseline = self._current_bot_message_count()

        button.click(timeout=int(timeout_s * 1000))

    def _button_visible(self, label: str, timeout_s: float = 1) -> bool:
        try:
            self.messenger.quick_reply_by_label(label).first.wait_for(
                state="visible",
                timeout=int(timeout_s * 1000),
            )
            return True
        except Exception:
            return False

    def _try_open_preview_launcher(self) -> None:
        """
        Some Yellow.ai liveBot URLs render a preview/share page first.
        This tries to click the bot launcher/card if it is visible.
        """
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

        # Generic fallback for other bots:
        try:
            buttons = self.page.locator("button")
            count = buttons.count()

            for i in range(count - 1, -1, -1):
                try:
                    btn = buttons.nth(i)
                    text = (btn.inner_text(timeout=500) or "").strip()
                    if btn.is_visible() and "DHL Thailand" in text:
                        btn.click(timeout=3000)
                        self.page.wait_for_timeout(5000)
                        return
                except Exception:
                    continue
        except Exception:
            pass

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
            return bool(texts)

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
                    btn = buttons.nth(i)
                    if not btn.is_visible():
                        continue
                    text = btn.inner_text(timeout=1000).strip()
                    aria = btn.get_attribute("aria-label") or ""
                    label = text or aria
                    if label:
                        out.append(label)
                except Exception:
                    continue

            return out or ["<none visible>"]
        except Exception:
            return ["<unable to list>"]

    def _debug_visible_state(self) -> str:
        """Return useful visible state for debugging failures."""
        try:
            visible_text = self.messenger.visible_text()
        except Exception:
            visible_text = ""

        try:
            buttons = self._list_available_quick_replies()
        except Exception:
            buttons = ["<unable to list>"]

        return (
            "Visible state debug:\n"
            f"Available quick replies/buttons: {buttons}\n"
            f"Visible iframe text:\n{visible_text[:1500]}"
        )

    _handlers: dict[str, Any] = {
        "reset_conversation": _reset_conversation,
        "send_text": _send_text,
        "click_quick_reply": _click_quick_reply,
        "wait_message": _wait_message,
        "wait_typing_done": _wait_typing_done,
        "screenshot": _screenshot,
        "upload_file": _upload_file,
    }


def _is_english_label(label: str) -> bool:
    return "english" in label.lower()
