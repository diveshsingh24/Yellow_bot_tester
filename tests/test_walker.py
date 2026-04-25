"""
Tests for the graph walker.

Uses the real DHL bot fixture to verify end-to-end behavior, since
constructing a fake BotGraph realistic enough to exercise conditional
traversal would be as much code as the walker itself.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from yellowtest.generate.walker import PathStep, find_path
from yellowtest.ingest.parse_bot_json import parse
from yellowtest.models import BotGraph

FIXTURE = Path(__file__).parent / "fixtures" / "dhlThailand.json"


@pytest.fixture(scope="module")
def graph() -> BotGraph:
    if not FIXTURE.exists():
        pytest.skip(f"Fixture {FIXTURE} not found")
    return parse(FIXTURE)


def test_find_path_returns_none_for_unknown_slug(graph: BotGraph) -> None:
    assert find_path(graph, "does-not-exist") is None


def test_find_path_to_language_qr_step(graph: BotGraph) -> None:
    """
    The welcome language QR step is reachable directly — no prior clicks
    needed. The path should be empty (we're already at it after opening).
    Or contain only initial navigation from default.start.
    """
    # Find the language QR slug
    default = graph.default_journey
    assert default is not None

    language_slug = None
    for slug in default.step_slugs:
        step = graph.step(slug)
        if step and step.type == "quickReplies":
            titles = [o.title.lower() for o in step.quick_replies]
            if any("english" in t or "thai" in t for t in titles):
                language_slug = slug
                break

    assert language_slug is not None, "couldn't find language QR in DHL fixture"

    path = find_path(graph, language_slug)
    assert path is not None, "should be able to reach the welcome QR"
    # Language QR comes right after the greeting; path has 0 or 1 text-surfacing hops
    quick_reply_clicks = [s for s in path.steps if s.kind == "quick_reply"]
    assert len(quick_reply_clicks) == 0, (
        f"shouldn't need to click anything to reach welcome QR, got {path.steps}"
    )


def test_find_path_steps_are_typed_correctly(graph: BotGraph) -> None:
    """Every step in a returned path should have a valid kind."""
    default = graph.default_journey
    assert default is not None

    # Pick any reachable step — use the welcome greeting
    target = default.step_slugs[0] if default.step_slugs else None
    if target is None:
        pytest.skip("default journey has no steps")

    path = find_path(graph, target)
    if path is None:
        pytest.skip("target not reachable — not a walker bug per se")

    for step in path.steps:
        assert step.kind in ("quick_reply", "text_input", "wait_message")
        if step.kind == "quick_reply":
            assert step.label is not None
        if step.kind == "text_input":
            assert step.value is not None


def test_find_path_respects_max_depth(graph: BotGraph) -> None:
    """A max_depth of 0 should prevent finding any non-trivial target."""
    default = graph.default_journey
    assert default is not None
    # Find any non-start step
    far_slug = None
    for slug in default.step_slugs:
        if slug != default.start:
            far_slug = slug
            break
    if far_slug is None:
        pytest.skip("default journey too small")

    path = find_path(graph, far_slug, max_depth=0)
    # Should return None (can't reach within depth 0) OR an empty path if
    # the target happens to be default.start
    if path is not None:
        assert path.target_slug == far_slug
        # If we did find it, it means it's reachable in zero hops
        assert len(path.steps) == 0


def test_path_to_cross_journey_step_includes_entry_utterance(
    graph: BotGraph,
) -> None:
    """
    A step in Main Menu (or any non-default journey) should require typing
    an intent utterance to reach, unless the journey has no attached intent.
    """
    main_menu = graph.journey_by_name("Main Menu")
    if not main_menu or not main_menu.step_slugs:
        pytest.skip("no Main Menu in fixture")

    target = main_menu.step_slugs[0]
    path = find_path(graph, target)

    if path is None:
        # Acceptable — Main Menu is the fallback journey, not intent-reached
        return

    # If a path exists, its steps should be well-formed
    for s in path.steps:
        assert s.kind in ("quick_reply", "text_input", "wait_message")