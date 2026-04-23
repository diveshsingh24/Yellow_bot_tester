"""
Pytest hooks that make `pytest yellowtest/run/` drive the YAML plan.

Adds two CLI options (--plan, --bot-url), then uses pytest_generate_tests
to parametrize the generic test function once per case in the plan.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from yellowtest.generate.writer import load_plan


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("yellowtest")
    group.addoption(
        "--plan",
        action="store",
        default=None,
        help="Path to a YAML test plan (from `yellowtest generate`).",
    )
    group.addoption(
        "--bot-url",
        action="store",
        default=None,
        help="URL of the live bot to drive.",
    )


@pytest.fixture(scope="session")
def bot_url(request: pytest.FixtureRequest) -> str:
    url = request.config.getoption("--bot-url")
    if not url:
        pytest.fail("--bot-url is required. Pass via CLI or yellowtest run.")
    return url


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize `test_bot_case` with one entry per test case in the YAML plan."""
    if "test_case" not in metafunc.fixturenames:
        return

    plan_path = metafunc.config.getoption("--plan")
    if not plan_path:
        pytest.skip("--plan not provided; skipping runner tests")
        return

    plan = load_plan(Path(plan_path))
    ids = [c.id for c in plan.cases]
    metafunc.parametrize("test_case", plan.cases, ids=ids)