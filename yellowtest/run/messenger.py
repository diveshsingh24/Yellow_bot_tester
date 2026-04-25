"""
Messenger selectors for Yellow.ai live bot widget.

This wrapper keeps Playwright selectors in one place so the runner can stay
focused on actions.

Yellow.ai renders different button types differently:
- initial language quick replies often use button.option.inlineqr
- deeper menu/options can be normal buttons, div[role=button], or elements with aria-label
So quick-reply selection must be more generic than only .inlineqr.
"""
from __future__ import annotations

import re

from playwright.sync_api import FrameLocator, Locator, Page


class Messenger:
    """Selectors for the Yellow.ai chat widget."""

    def __init__(self, page: Page) -> None:
        self.page = page

    def open(self, url: str) -> None:
        """Open the live bot page."""
        self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
        self.page.wait_for_timeout(5000)

    def frame(self) -> FrameLocator:
        """Return the Yellow.ai iframe."""
        return self.page.frame_locator("iframe#ymIframe")

    def bot_messages(self) -> Locator:
        """
        Bot message bubbles.

        Keep this broad enough to catch Yellow.ai message variants, but narrow
        enough to avoid user input fields/buttons.
        """
        frame = self.frame()
        return frame.locator(
            ", ".join(
                [
                    ".bot-message",
                    ".message.bot",
                    ".from-bot",
                    ".ym-bot-message",
                    ".message-wrapper.bot",
                    "[data-testid='bot-message']",
                    ".chat-message:not(.user-message)",
                    ".message-text",
                    ".text-message",
                ]
            )
        )

    def typing_indicator(self) -> Locator:
        """Typing/loading indicator if present."""
        frame = self.frame()
        return frame.locator(
            ", ".join(
                [
                    ".typing",
                    ".typing-indicator",
                    ".ym-typing",
                    "[data-testid='typing-indicator']",
                ]
            )
        )

    def text_input(self) -> Locator:
        """Message input box."""
        frame = self.frame()
        return frame.locator(
            ", ".join(
                [
                    "[data-testid='ym-message-input']",
                    "input[placeholder='Type your message']",
                    "textarea[placeholder='Type your message']",
                    "#ymMsgInput",
                    "input[type='text']",
                    "textarea",
                ]
            )
        ).first

    def send_button(self) -> Locator:
        """Send message button."""
        frame = self.frame()
        return frame.locator(
            ", ".join(
                [
                    "[data-testid='ym-send-message-button']",
                    "button[aria-label='Send']",
                    "button:has-text('Send')",
                    ".send-button",
                    ".send",
                ]
            )
        ).first

    def quick_reply_buttons(self) -> Locator:
        """
        All visible-ish quick reply / menu buttons.

        This intentionally includes more than button.option.inlineqr because
        Yellow.ai renders language buttons, menu buttons, and card buttons with
        different DOM/class names.
        """
        frame = self.frame()
        return frame.locator(
            ", ".join(
                [
                    "button.option.inlineqr",
                    "button.option",
                    "button[aria-label]",
                    "button:visible",
                    "[role='button'][aria-label]",
                    "[role='button']:visible",
                    ".quick-reply",
                    ".quick-reply-option",
                    ".suggestion",
                    ".suggestion-chip",
                    ".option",
                    ".ym-button",
                    ".card button",
                    ".carousel button",
                ]
            )
        )

    def quick_reply_by_label(self, label: str) -> Locator:
        """
        Find a quick reply/menu button by visible text or aria-label.

        Uses exact matching first, then a safe contains fallback.
        """
        frame = self.frame()
        escaped = _css_escape_double_quotes(label)
        regex = re.compile(rf"^\s*{re.escape(label)}\s*$", re.IGNORECASE)

        exact_candidates = [
            f'button.option.inlineqr[aria-label="{escaped}"]',
            f'button.option[aria-label="{escaped}"]',
            f'button[aria-label="{escaped}"]',
            f'[role="button"][aria-label="{escaped}"]',
        ]

        text_candidates = [
            frame.get_by_role("button", name=regex),
            frame.locator("button").filter(has_text=regex),
            frame.locator("[role='button']").filter(has_text=regex),
            frame.locator(".option").filter(has_text=regex),
            frame.locator(".quick-reply").filter(has_text=regex),
            frame.locator(".quick-reply-option").filter(has_text=regex),
            frame.locator(".suggestion").filter(has_text=regex),
            frame.locator(".suggestion-chip").filter(has_text=regex),
            frame.locator(".ym-button").filter(has_text=regex),
        ]

        # CSS aria-label exact candidates first.
        css_locator = frame.locator(", ".join(exact_candidates))

        # Then visible text candidates.
        combined = css_locator
        for loc in text_candidates:
            combined = combined.or_(loc)

        # Last fallback: contains text anywhere in the frame, but constrained
        # to clickable-ish elements.
        contains_regex = re.compile(re.escape(label), re.IGNORECASE)
        combined = combined.or_(
            frame.locator(
                "button, [role='button'], .option, .quick-reply, .suggestion, .suggestion-chip, .ym-button"
            ).filter(has_text=contains_regex)
        )

        return combined

    def visible_text(self) -> str:
        """Debug helper: current iframe body text."""
        try:
            return self.frame().locator("body").inner_text(timeout=3000)
        except Exception:
            return ""


def _css_escape_double_quotes(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
