"""
Yellow.ai messenger DOM bindings.

Everything we know about how the yellow.ai chat widget is structured lives
here and nowhere else. If the widget's DOM changes, this is the only file
that needs updating.

Widget structure (confirmed from DevTools, 2026-04):
    page
    └── iframe#ymIframe (title="chat window")
        └── div#chatContainer.container
            ├── div#chatDetails       (header)
            └── div#chatBoxMainContainer
                ├── div[role="group"] (message groups)
                │   └── div.chat-message.from-them.bot-message
                │       └── div[role="group"] (message text)
                ├── div#chatOptions.inline-QR (quick replies, when present)
                │   └── button.option.inlineqr[data-testid="ym-quick-reply-N"]
                └── div.send-input
                    └── div.send-input-form
                        ├── input[placeholder="Type your message"]
                        └── button[data-testid="ym-send-button"]
"""
from __future__ import annotations

from dataclasses import dataclass

from playwright.sync_api import FrameLocator, Locator, Page


# The iframe that hosts the entire chat widget
IFRAME_SELECTOR = "iframe#ymIframe"

# Popup close button — sometimes the bot auto-opens with a popup banner that
# covers the real chat. Dismiss it before doing anything else.
POPUP_CLOSE = "#ym-auto-pop-up-close-button"


@dataclass(frozen=True)
class Messenger:
    """
    Thin wrapper around the chat iframe. Exposes locators for every
    interactive element. All selectors are frame-relative.

    Design: every method returns a Locator (not a list, not a string) so
    callers can chain Playwright's built-in waiting, assertion, and action
    methods (`.click()`, `.fill()`, `.wait_for()`, etc).
    """

    page: Page

    # ---- top-level navigation --------------------------------------------

    def open(self, bot_url: str, *, timeout_ms: int = 30_000) -> None:
        """Navigate to the bot URL and wait for the chat iframe to be attached."""
        self.page.goto(bot_url, timeout=timeout_ms, wait_until="domcontentloaded")
        self.page.locator(IFRAME_SELECTOR).wait_for(
            state="attached", timeout=timeout_ms
        )
        # Dismiss the auto-popup banner if it appears (not every bot has this)
        self._try_dismiss_popup()

    def _try_dismiss_popup(self, timeout_ms: int = 2_000) -> None:
        try:
            self.page.locator(POPUP_CLOSE).click(timeout=timeout_ms)
        except Exception:
            # Popup isn't always present — fine either way
            pass

    @property
    def frame(self) -> FrameLocator:
        """The chat iframe. Everything inside the widget is accessed through this."""
        return self.page.frame_locator(IFRAME_SELECTOR)

    # ---- input -----------------------------------------------------------

    def text_input(self) -> Locator:
        """The 'Type your message' input box."""
        return self.frame.locator("input[placeholder='Type your message']")

    def send_button(self) -> Locator:
        return self.frame.locator("[data-testid='ym-send-button']")

    # ---- messages --------------------------------------------------------

    def bot_messages(self) -> Locator:
        """All bot-origin message bubbles currently in the DOM."""
        return self.frame.locator(".chat-message.from-them")

    def user_messages(self) -> Locator:
        return self.frame.locator(".chat-message.from-me")

    def last_bot_message_text(self) -> Locator:
        """Text content of the most recent bot message."""
        return self.bot_messages().last

    # ---- quick replies ---------------------------------------------------

    def quick_reply_container(self) -> Locator:
        """The container that holds quick-reply buttons. Empty when none are active."""
        return self.frame.locator("#chatOptions.inline-QR")

    def quick_reply_buttons(self) -> Locator:
        """All currently visible quick-reply buttons."""
        return self.frame.locator("button.option.inlineqr")

    def quick_reply_by_label(self, label: str) -> Locator:
        """Find a quick-reply button by its visible or aria-label text."""
        # aria-label carries the full localized text; `has-text` matches visible text.
        # Try aria-label first (more precise), fall back to visible text.
        return self.frame.locator(
            f"button.option.inlineqr[aria-label={_quote(label)}], "
            f"button.option.inlineqr:has-text({_quote(label)})"
        )

    # ---- typing indicator ------------------------------------------------

    def typing_indicator(self) -> Locator:
        """
        The 'bot is typing' indicator. Visible while the bot composes a reply,
        hidden otherwise. Use wait_for(state='hidden') to wait until the bot
        has finished responding.
        """
        return self.frame.locator("#typing")

    # ---- upload (for future upload_file action) --------------------------

    def attachment_button(self) -> Locator:
        return self.frame.locator("[data-testid='ym-attachment-button']")


def _quote(value: str) -> str:
    """
    Build a safely quoted CSS string literal for embedding in locator queries.

    `button[aria-label="Thai (ไทย)"]` needs quotes around the value. If the
    value itself contains double quotes, we fall back to single quotes.
    """
    if '"' not in value:
        return f'"{value}"'
    if "'" not in value:
        return f"'{value}'"
    # Both quote types present — escape doubles
    escaped = value.replace('"', '\\"')
    return f'"{escaped}"'