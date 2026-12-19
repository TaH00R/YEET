from types import SimpleNamespace

import pytest

from yeet.vision.inspection_policy import (
    InspectionPolicy,
    InspectionReason,
)


def pig(score=0.95, extent=40):
    return SimpleNamespace(
        score=score,
        bbox=(100, 100, extent, extent),
    )


def evaluate(pigs=(), **kwargs):
    options = {
        "playing": True,
        "settled": True,
    }

    options.update(kwargs)

    return InspectionPolicy().evaluate(
        pigs,
        **options,
    )


def test_no_pigs_requires_inspection():
    result = evaluate()

    assert result.required
    assert result.reason == InspectionReason.NO_PIGS


def test_confident_scene_skips_inspection():
    result = evaluate((pig(),))

    assert not result.required
    assert result.reason == InspectionReason.NOT_REQUIRED


def test_small_pig_requires_inspection():
    result = evaluate((pig(extent=16),))

    assert result.required
    assert result.reason == InspectionReason.SMALL_PIG


def test_low_confidence_requires_inspection():
    result = evaluate((pig(score=0.80),))

    assert result.required
    assert result.reason == InspectionReason.LOW_CONFIDENCE


def test_missing_tracked_pig():
    result = evaluate(
        (pig(),),
        missing_tracked_pigs=1,
    )

    assert result.required
    assert result.reason == InspectionReason.MISSING_TRACKED_PIG


def test_unstable_counts():
    result = evaluate(
        (pig(),),
        stable_counts=False,
    )

    assert result.required
    assert result.reason == InspectionReason.UNSTABLE_COUNTS


def test_inspection_budget():
    result = evaluate(inspections_used=2)

    assert not result.required
    assert result.reason == InspectionReason.BUDGET_EXHAUSTED


@pytest.mark.parametrize(
    "options",
    [
        {"playing": False},
        {"settled": False},
        {"bird_in_flight": True},
    ],
)
def test_unsafe_state(options):
    result = evaluate(**options)

    assert not result.required
    assert result.reason == InspectionReason.UNSAFE_STATE
