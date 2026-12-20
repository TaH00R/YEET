import numpy as np
import pytest

from yeet.vision.detectors.contextual_verification import (
    ContextualVerificationConfig,
    ContextualVerificationPolicy,
    is_loaded_candidate,
    terrain_overlap,
)
from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@pytest.fixture
def policy():
    return ContextualVerificationPolicy()


@pytest.fixture
def slingshot():
    return SlingshotDetection(
        bbox=(490, 752, 42, 90),
        anchor=(511.0, 738.5),
        score=0.97,
        scale=1.0,
    )


def evaluate(
    policy,
    slingshot,
    kind="red",
    species="red",
    bbox=(501, 730, 20, 19),
    score=0.7874,
    margin=0.0101,
    pigs=(),
    terrain=None,
):
    candidate = EntityCandidate(
        kind=kind,
        bbox=bbox,
        score=0.9,
    )

    return policy.evaluate(
        candidate=candidate,
        species=species,
        bbox=bbox,
        score=score,
        margin=margin,
        slingshot=slingshot,
        pig_candidates=pigs,
        terrain_mask=terrain,
    )


def test_loaded_location(slingshot):
    assert is_loaded_candidate(
        (501, 730, 20, 19),
        slingshot,
        0.4,
    )


def test_queue_location(slingshot):
    assert not is_loaded_candidate(
        (639, 816, 26, 25),
        slingshot,
        0.4,
    )


def test_missing_slingshot():
    assert not is_loaded_candidate(
        (501, 730, 20, 19),
        None,
        0.4,
    )


@pytest.mark.parametrize(
    ("score", "margin"),
    [
        (0.7874, 0.0101),
        (0.7830, 0.0009),
        (0.7874, 0.0102),
    ],
)
def test_loaded_red_regression(
    policy,
    slingshot,
    score,
    margin,
):
    result = evaluate(
        policy,
        slingshot,
        score=score,
        margin=margin,
    )

    assert result.accepted
    assert result.context == "loaded"


def test_loaded_yellow_regression(
    policy,
    slingshot,
):
    result = evaluate(
        policy,
        slingshot,
        kind="yellow",
        species="yellow",
        score=0.7777,
        margin=0.085,
    )

    assert result.accepted


def test_loaded_species_conflict(
    policy,
    slingshot,
):
    result = evaluate(
        policy,
        slingshot,
        species="terence",
    )

    assert not result.accepted
    assert result.reason == "loaded_species_conflict"


def test_loaded_low_score(
    policy,
    slingshot,
):
    result = evaluate(
        policy,
        slingshot,
        score=0.5,
    )

    assert not result.accepted


@pytest.mark.parametrize(
    "bbox",
    [
        (378, 835, 10, 12),
        (449, 840, 13, 12),
        (644, 839, 13, 13),
        (724, 837, 15, 15),
        (840, 839, 13, 13),
    ],
)
def test_grass_false_positive(
    policy,
    slingshot,
    bbox,
):
    result = evaluate(
        policy,
        slingshot,
        kind="green",
        species="pig",
        bbox=bbox,
        score=0.81,
        margin=0.15,
    )

    assert not result.accepted
    assert result.reason == "unsupported_pig"


def test_supported_pig(
    policy,
    slingshot,
):
    bbox = (1137, 667, 24, 24)

    pig = EntityCandidate(
        kind="pig",
        bbox=bbox,
        score=0.9,
    )

    result = evaluate(
        policy,
        slingshot,
        kind="pig",
        species="pig",
        bbox=bbox,
        score=0.8374,
        margin=0.2271,
        pigs=(pig,),
    )

    assert result.accepted
    assert result.pig_supported


def test_pig_at_anchor(
    policy,
    slingshot,
):
    result = evaluate(
        policy,
        slingshot,
        species="pig",
        score=0.95,
        margin=0.2,
    )

    assert not result.accepted
    assert result.reason == "pig_at_anchor"


def test_queue_ambiguity(
    policy,
    slingshot,
):
    result = evaluate(
        policy,
        slingshot,
        bbox=(639, 816, 26, 25),
        score=0.85,
        margin=0.01,
    )

    assert not result.accepted
    assert result.reason == "ambiguous"


def test_terrain_overlap():
    mask = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    mask[50:, :] = 255

    assert terrain_overlap(
        mask,
        (10, 40, 20, 20),
    ) == pytest.approx(0.5)


def test_missing_terrain():
    assert (
        terrain_overlap(
            None,
            (10, 10, 20, 20),
        )
        == 0.0
    )


def test_terrain_species_conflict(
    policy,
    slingshot,
):
    mask = np.ones(
        (1053, 1840),
        dtype=np.uint8,
    )

    result = evaluate(
        policy,
        slingshot,
        kind="green",
        species="yellow",
        bbox=(700, 830, 20, 20),
        score=0.9,
        margin=0.1,
        terrain=mask,
    )

    assert not result.accepted
    assert result.reason == "terrain_conflict"


def test_queue_bird_touching_terrain(
    policy,
    slingshot,
):
    mask = np.ones(
        (1053, 1840),
        dtype=np.uint8,
    )

    result = evaluate(
        policy,
        slingshot,
        kind="red",
        species="red",
        bbox=(639, 816, 26, 25),
        score=0.8979,
        margin=0.0979,
        terrain=mask,
    )

    assert result.accepted


@pytest.mark.parametrize(
    "kwargs",
    [
        {"loaded_radius_ratio": -1},
        {"loaded_min_score": 1.1},
        {"queue_min_margin": -1},
        {"pig_min_score": 1.5},
        {"terrain_overlap_threshold": -1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ContextualVerificationConfig(**kwargs)


@pytest.mark.parametrize(
    ("score", "margin"),
    (
        (0.767599, 0.036756),
        (0.768525, 0.034944),
    ),
)
def test_weak_queue_species_conflict(
    policy,
    slingshot,
    score,
    margin,
):
    result = evaluate(
        policy,
        slingshot,
        kind="green",
        species="pink",
        bbox=(324, 817, 19, 13),
        score=score,
        margin=margin,
    )

    assert not result.accepted
    assert result.reason == "queue_species_conflict"


def test_confident_queue_reclassification(
    policy,
    slingshot,
):
    result = evaluate(
        policy,
        slingshot,
        kind="green",
        species="pink",
        bbox=(639, 816, 26, 25),
        score=0.91,
        margin=0.12,
    )

    assert result.accepted
