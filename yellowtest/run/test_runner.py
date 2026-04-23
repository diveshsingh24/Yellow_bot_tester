"""
The only test function in the runner. pytest_generate_tests in conftest.py
parametrizes this with every case in the provided YAML plan.
"""
from __future__ import annotations

from playwright.sync_api import Page

from yellowtest.models import TestCase
from yellowtest.run.actions import Runner


def test_bot_case(test_case: TestCase, page: Page, bot_url: str) -> None:
    """Drive one test case end-to-end against the live bot."""
    runner = Runner(page=page, bot_url=bot_url)
    runner.open()
    for action in test_case.steps:
        runner.execute(action)