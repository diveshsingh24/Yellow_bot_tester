"""
Runtime dynamic explorer for Yellow.ai bots.

This is different from the static YAML runner.

Static runner:
  executes a pre-generated exact plan.

Explorer:
  observes the live UI at every step and chooses the next action dynamically.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from yellowtest.explore.policy import choose_next_action
from yellowtest.explore.recorder import write_jsonl, write_runnable_plan, write_yaml
from yellowtest.explore.state import (
    BotState,
    ButtonInfo,
    ExplorationAction,
    ExplorationResult,
    ExplorationTarget,
)
from yellowtest.ingest.parse_bot_json import parse
from yellowtest.models import BotGraph, Journey, QuickReplyOption, Step


def is_internal_token(text: str | None) -> bool:
    if not text:
        return True

    s = text.strip()

    if len(s) >= 12 and " " not in s:
        has_lower = any(ch.islower() for ch in s)
        has_upper = any(ch.isupper() for ch in s)
        has_digit = any(ch.isdigit() for ch in s)
        has_symbol = any(ch in "_-" for ch in s)

        if has_lower and has_upper and (has_digit or has_symbol):
            return True

    return False


def is_onboarding_label(label: str) -> bool:
    lower = label.lower()
    return any(
        item in lower
        for item in [
            "english",
            "thai",
            "recipient",
            "sender",
            "business partner",
            "home",
            "restart",
        ]
    )


def journey_for_step(graph: BotGraph, step: Step) -> Journey | None:
    return next((j for j in graph.journeys if j.id == step.journey_id), None)


def build_targets(graph: BotGraph, *, limit: int | None = None) -> list[ExplorationTarget]:
    """
    Build exploration targets from quick reply options in the bot JSON.

    We skip internal tokens and onboarding options.
    """
    targets: list[ExplorationTarget] = []

    for step in graph.steps.values():
        if step.type != "quickReplies":
            continue

        journey = journey_for_step(graph, step)
        if not journey:
            continue

        for option in step.quick_replies:
            label = (option.title or option.text or "").strip()
            if not label:
                continue
            if is_internal_token(label):
                continue
            if is_onboarding_label(label):
                continue

            targets.append(
                ExplorationTarget(
                    id=f"{step.slug}:{label}",
                    category="quick-reply",
                    journey=journey.name,
                    label=label,
                    source_step=step.slug,
                )
            )

            if limit and len(targets) >= limit:
                return targets

    return targets


class RuntimeExplorer:
    def __init__(
        self,
        *,
        page: Page,
        bot_url: str,
        bot_id: str,
        headed: bool = True,
        max_steps: int = 12,
    ) -> None:
        self.page = page
        self.bot_url = bot_url
        self.bot_id = bot_id
        self.max_steps = max_steps

    def explore_target(self, target: ExplorationTarget) -> ExplorationResult:
        actions: list[ExplorationAction] = []
        clicked_labels: set[str] = set()
        sent_values: set[str] = set()

        try:
            self._open_fresh()

            for _step_index in range(self.max_steps):
                state = self._read_state()

                # Success if target is visible and can be clicked.
                next_action = choose_next_action(
                    state,
                    target,
                    clicked_labels=clicked_labels,
                    sent_values=sent_values,
                )

                if next_action is None:
                    return ExplorationResult(
                        target=target,
                        status="blocked",
                        reason="No suitable next action found from current visible UI",
                        actions=actions,
                        final_text=state.body_text,
                        final_buttons=state.button_labels(),
                    )

                actions.append(next_action)

                if next_action.action == "click_quick_reply" and next_action.label:
                    clicked_labels.add(next_action.label)
                    self._click_label(next_action.label)
                    self._wait_after_action()

                    if _same_label(next_action.label, target.label):
                        final_state = self._read_state()
                        return ExplorationResult(
                            target=target,
                            status="reached",
                            reason="Clicked target option successfully",
                            actions=actions,
                            final_text=final_state.body_text,
                            final_buttons=final_state.button_labels(),
                        )

                elif next_action.action == "send_text" and next_action.value:
                    sent_values.add(next_action.value)
                    self._send_text(next_action.value)
                    self._wait_after_action()

            state = self._read_state()
            return ExplorationResult(
                target=target,
                status="blocked",
                reason=f"Max steps reached ({self.max_steps})",
                actions=actions,
                final_text=state.body_text,
                final_buttons=state.button_labels(),
            )

        except Exception as e:
            state = self._safe_read_state()
            return ExplorationResult(
                target=target,
                status="failed",
                reason=f"{type(e).__name__}: {e}",
                actions=actions,
                final_text=state.body_text,
                final_buttons=state.button_labels(),
            )

    def _open_fresh(self) -> None:
        """
        Open the bot in a best-effort fresh state.

        Yellow.ai/live bot pages occasionally fail with ERR_NETWORK_CHANGED or
        Page.goto timeout. These should be retried before marking a target as failed.
        """
        last_error: Exception | None = None

        for attempt in range(1, 4):
            try:
                self._open_fresh_once()
                return
            except Exception as e:
                last_error = e
                print(f"  open retry {attempt}/3 failed: {type(e).__name__}: {e}")
                try:
                    self.page.wait_for_timeout(3000)
                except Exception:
                    pass

        if last_error:
            raise last_error

    def _open_fresh_once(self) -> None:
        try:
            self.page.context.clear_cookies()
        except Exception:
            pass

        try:
            self.page.goto("about:blank", wait_until="domcontentloaded", timeout=15000)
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

        self.page.goto(self.bot_url, wait_until="domcontentloaded", timeout=90000)
        self.page.wait_for_timeout(5000)

        # Open preview card if needed.
        for selector in [
            "button:has-text('DHL Thailand - Cloud bot')",
            "text=DHL Thailand - Cloud bot",
        ]:
            try:
                self.page.locator(selector).first.click(timeout=3000)
                break
            except Exception:
                pass

        self.page.wait_for_timeout(5000)

    def _frame(self):
        return self.page.frame_locator("iframe#ymIframe")

    def _read_state(self) -> BotState:
        frame = self._frame()

        body_text = ""
        try:
            body_text = frame.locator("body").inner_text(timeout=5000)
        except Exception:
            pass

        buttons: list[ButtonInfo] = []
        locator = frame.locator(
            "button, [role='button'], .option, .quick-reply, .suggestion, .suggestion-chip, .ym-button"
        )

        try:
            count = locator.count()
        except Exception:
            count = 0

        seen: set[str] = set()

        for i in range(min(count, 150)):
            try:
                el = locator.nth(i)
                if not el.is_visible():
                    continue

                text = (el.inner_text(timeout=500) or "").strip()
                aria = el.get_attribute("aria-label") or ""
                label = (text or aria).strip()

                # Clean multiline labels.
                label = " ".join(label.split())

                if not label:
                    continue

                if label.lower() in seen:
                    continue
                seen.add(label.lower())

                buttons.append(
                    ButtonInfo(
                        label=label,
                        text=text,
                        aria=aria,
                        visible=True,
                    )
                )
            except Exception:
                continue

        input_visible = False
        try:
            input_visible = frame.locator(
                "[data-testid='ym-message-input'], input[placeholder='Type your message'], #ymMsgInput, input[type='text'], textarea"
            ).first.is_visible()
        except Exception:
            input_visible = False

        return BotState(
            body_text=body_text,
            buttons=buttons,
            input_visible=input_visible,
        )

    def _safe_read_state(self) -> BotState:
        try:
            return self._read_state()
        except Exception:
            return BotState(body_text="", buttons=[], input_visible=False)

    def _click_label(self, label: str) -> None:
        frame = self._frame()
        regex = re.compile(rf"^\s*{re.escape(label)}\s*$", re.I)

        candidates = [
            frame.get_by_role("button", name=regex),
            frame.locator("button").filter(has_text=regex),
            frame.locator("[role='button']").filter(has_text=regex),
            frame.locator(".option").filter(has_text=regex),
            frame.locator(".quick-reply").filter(has_text=regex),
            frame.locator(".suggestion").filter(has_text=regex),
            frame.locator(".suggestion-chip").filter(has_text=regex),
            frame.locator(".ym-button").filter(has_text=regex),
        ]

        # Exact first.
        for loc in candidates:
            try:
                loc.first.wait_for(state="visible", timeout=2000)
                loc.first.click(timeout=5000)
                return
            except Exception:
                pass

        # Contains fallback.
        contains = re.compile(re.escape(label), re.I)
        fallback = frame.locator(
            "button, [role='button'], .option, .quick-reply, .suggestion, .suggestion-chip, .ym-button"
        ).filter(has_text=contains)

        fallback.first.wait_for(state="visible", timeout=5000)
        fallback.first.click(timeout=5000)

    def _send_text(self, value: str) -> None:
        frame = self._frame()
        input_box = frame.locator(
            "[data-testid='ym-message-input'], input[placeholder='Type your message'], #ymMsgInput, input[type='text'], textarea"
        ).first

        input_box.wait_for(state="visible", timeout=15000)
        input_box.fill(value)

        try:
            frame.locator(
                "[data-testid='ym-send-message-button'], button[aria-label='send message'], button[aria-label='Send'], button:has-text('Send')"
            ).first.click(timeout=3000)
        except Exception:
            input_box.press("Enter")

    def _wait_after_action(self) -> None:
        # Wait for bursty Yellow.ai messages to settle.
        time.sleep(4)


def _same_label(a: str, b: str) -> bool:
    return " ".join(a.lower().split()) == " ".join(b.lower().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-b", "--bot-json", required=True)
    parser.add_argument("-u", "--url", required=True)
    parser.add_argument("--out", default="reports/discovered-paths.yaml")
    parser.add_argument("--jsonl", default="reports/raw-exploration.jsonl")
    parser.add_argument("--plan-out", default="reports/discovered-runnable.yaml")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()

    graph = parse(args.bot_json)
    targets = build_targets(graph, limit=args.limit)

    print(f"Built {len(targets)} exploration targets")

    results: list[ExplorationResult] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed)
        page = browser.new_page()

        explorer = RuntimeExplorer(
            page=page,
            bot_url=args.url,
            bot_id=graph.bot_id,
            max_steps=args.max_steps,
        )

        for index, target in enumerate(targets, start=1):
            print(f"[{index}/{len(targets)}] Exploring: {target.journey} -> {target.label}")
            result = explorer.explore_target(target)
            print(f"  {result.status}: {result.reason}")
            results.append(result)

        browser.close()

    write_yaml(args.out, results)
    write_jsonl(args.jsonl, results)
    write_runnable_plan(args.plan_out, bot_id=graph.bot_id, results=results)

    reached = sum(1 for result in results if result.status == "reached")
    blocked = sum(1 for result in results if result.status == "blocked")
    failed = sum(1 for result in results if result.status == "failed")

    print("")
    print(f"Wrote {args.out}")
    print(f"Wrote {args.jsonl}")
    print(f"Wrote {args.plan_out}")
    print(f"Reached: {reached}, blocked: {blocked}, failed: {failed}")


if __name__ == "__main__":
    main()
