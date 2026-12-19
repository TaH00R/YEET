import pytest

from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
)
from yeet.vision.detectors.queue_recovery import (
    QueueRecoveryPolicy,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@pytest.fixture
def slingshot():
    return SlingshotDetection(
        bbox=(437, 762, 38, 90),
        anchor=(456.0, 749.85),
        score=0.8824,
        scale=0.9,
    )


def evaluate(
    slingshot,
    *,
    kind="red",
    species="red",
    bbox=(348, 817, 19, 14),
    score=0.739425,
    margin=0.01,
    overlap=0.65,
):
    return QueueRecoveryPolicy().accepts(
        candidate=EntityCandidate(
            kind=kind,
            bbox=bbox,
            score=0.85,
        ),
        species=species,
        bbox=bbox,
        score=score,
        margin=margin,
        slingshot=slingshot,
        terrain_overlap=overlap,
    )


def test_partial_red_recovered(slingshot):
    assert evaluate(slingshot)


def test_wrong_species_rejected(slingshot):
    assert not evaluate(
        slingshot,
        species="orange",
    )


def test_partial_low_score_rejected(slingshot):
    assert not evaluate(
        slingshot,
        score=0.70,
    )


def test_partial_fragment_rejected(slingshot):
    assert not evaluate(
        slingshot,
        bbox=(348, 817, 7, 8),
    )


def test_partial_terrain_conflict(slingshot):
    assert not evaluate(
        slingshot,
        overlap=0.90,
    )


def test_partial_negative_margin(slingshot):
    assert not evaluate(
        slingshot,
        margin=-0.01,
    )


def test_partial_outside_queue(slingshot):
    assert not evaluate(
        slingshot,
        bbox=(1200, 817, 19, 14),
    )


def test_partial_invalid_geometry(slingshot):
    assert not evaluate(
        slingshot,
        bbox=(348, 817, 0, 14),
    )


def test_partial_nan_confidence(slingshot):
    assert not evaluate(
        slingshot,
        score=float("nan"),
    )


def test_partial_without_slingshot():
    assert not evaluate(None)
