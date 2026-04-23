"""Round-trip tests for YAML plan serialisation."""
from __future__ import annotations

from pathlib import Path

from yellowtest.generate.writer import dump_plan, load_plan
from yellowtest.models import Action, TestCase, TestPlan


def _sample_plan() -> TestPlan:
    return TestPlan(
        bot_id="x-test-001",
        version="1",
        cases=[
            TestCase(
                id="TC-smoke-001",
                scenario="Bot greets on 'hi'",
                journey="welcome",
                tags=["smoke", "onboarding"],
                steps=[
                    Action(action="send_text", value="hi"),
                    Action(
                        action="wait_message",
                        contains="Hello",
                        assertion_mode="contains",
                        timeout_s=10.0,
                    ),
                ],
            ),
            TestCase(
                id="TC-quickreply-001",
                scenario="Language selection via English",
                journey="welcome",
                tags=["quick-reply"],
                steps=[
                    Action(action="click_quick_reply", label="English"),
                ],
            ),
        ],
    )


def test_roundtrip_preserves_content(tmp_path: Path) -> None:
    original = _sample_plan()
    path = dump_plan(original, tmp_path / "plan.yaml")
    assert path.exists()

    reloaded = load_plan(path)
    assert reloaded.bot_id == original.bot_id
    assert reloaded.version == original.version
    assert len(reloaded.cases) == len(original.cases)
    assert reloaded.cases[0].id == "TC-smoke-001"
    assert reloaded.cases[0].steps[0].value == "hi"
    assert reloaded.cases[1].steps[0].label == "English"


def test_yaml_is_human_readable(tmp_path: Path) -> None:
    """Sanity check: no null-valued junk, unicode preserved, block style."""
    path = dump_plan(_sample_plan(), tmp_path / "plan.yaml")
    text = path.read_text(encoding="utf-8")

    assert "bot_id" in text
    assert "cases" in text
    assert "null" not in text        # exclude_none should drop these
    assert "{" not in text           # default_flow_style=False means no inline braces


def test_handles_unicode(tmp_path: Path) -> None:
    plan = TestPlan(
        bot_id="x-unicode",
        cases=[
            TestCase(
                id="TC-unicode-001",
                scenario="Thai greeting",
                journey="welcome",
                steps=[Action(action="send_text", value="สวัสดี")],
            )
        ],
    )
    path = dump_plan(plan, tmp_path / "plan.yaml")
    text = path.read_text(encoding="utf-8")
    assert "สวัสดี" in text, "Thai text should be preserved, not escaped"


def test_creates_parent_directories(tmp_path: Path) -> None:
    deep = tmp_path / "a" / "b" / "c" / "plan.yaml"
    dump_plan(_sample_plan(), deep)
    assert deep.exists()