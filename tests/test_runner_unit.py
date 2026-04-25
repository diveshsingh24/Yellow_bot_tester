"""
Unit tests for Runner's matching logic. Does not launch a browser.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from yellowtest.models import Action
from yellowtest.run.actions import Runner


def _fake_runner() -> Runner:
    r = Runner.__new__(Runner)
    r.page = MagicMock()
    r.bot_url = "https://example"
    r.messenger = MagicMock()
    r._bot_message_baseline = 0
    return r


def test_any_matches_contains_is_case_insensitive() -> None:
    r = _fake_runner()
    a = Action(action="wait_message", contains="Hello", assertion_mode="contains")
    assert r._any_matches(["HELLO world"], a) is True
    assert r._any_matches(["goodbye"], a) is False


def test_any_matches_contains_any() -> None:
    r = _fake_runner()
    a = Action(
        action="wait_message",
        contains_any=["hello", "สวัสดี"],
        assertion_mode="contains_any",
    )
    assert r._any_matches(["สวัสดีค่ะ"], a) is True
    assert r._any_matches(["unrelated"], a) is False


def test_any_matches_regex() -> None:
    r = _fake_runner()
    a = Action(action="wait_message", regex=r"order\s+#\d+", assertion_mode="regex")
    assert r._any_matches(["Your order #1234 shipped"], a) is True
    assert r._any_matches(["no numbers"], a) is False


def test_any_matches_exact() -> None:
    r = _fake_runner()
    a = Action(action="wait_message", contains="Hello", assertion_mode="exact")
    assert r._any_matches(["Hello"], a) is True
    assert r._any_matches(["Hello world"], a) is False


def test_semantic_mode_passes_on_any_reply() -> None:
    r = _fake_runner()
    a = Action(action="wait_message", assertion_mode="semantic")
    assert r._any_matches(["anything"], a) is True
    assert r._any_matches([], a) is False


def test_describe_expectation_is_diagnostic() -> None:
    r = _fake_runner()
    a = Action(
        action="wait_message", contains="hello", assertion_mode="contains", timeout_s=5
    )
    desc = r._describe_expectation(a)
    assert "contains" in desc
    assert "hello" in desc


def test_handlers_dispatch_table_has_reset() -> None:
    assert "reset_conversation" in Runner._handlers
    assert "send_text" in Runner._handlers
    assert "click_quick_reply" in Runner._handlers
    assert "wait_message" in Runner._handlers