from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    EntityVerificationConfig,
    EntityVerifier,
    bbox_iou,
)
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceResult,
    ShortlistResult,
)
from yeet.vision.detectors.sprite_appearance import (
    AppearanceMatch,
    AppearanceResult,
)


@pytest.fixture
def image():
    return np.zeros(
        (200, 300, 3),
        dtype=np.uint8,
    )


@pytest.fixture
def classifier():
    return Mock()


@pytest.fixture
def verifier(classifier):
    return EntityVerifier(classifier)


def candidate(
    kind="red",
    bbox=(30, 30, 20, 20),
    score=0.9,
):
    return EntityCandidate(
        kind=kind,
        bbox=bbox,
        score=score,
    )


def prediction(
    species="red",
    bbox=(30, 30, 20, 20),
    score=0.95,
    margin=0.1,
    accepted=True,
):
    return OptimizedAppearanceResult(
        appearance=AppearanceResult(
            best=AppearanceMatch(
                species=species,
                sprite_name=f"sprite_{species}",
                bbox=bbox,
                score=score,
            ),
            alternatives=(),
            accepted=accepted,
            margin=margin,
            comparisons=20,
        ),
        shortlist=ShortlistResult(
            candidates=(),
            total_templates=54,
        ),
    )


def test_identical_iou():
    bbox = (10, 10, 20, 20)

    assert bbox_iou(bbox, bbox) == 1.0


def test_disjoint_iou():
    assert (
        bbox_iou(
            (0, 0, 10, 10),
            (20, 20, 10, 10),
        )
        == 0.0
    )


def test_partial_iou():
    assert bbox_iou(
        (0, 0, 10, 10),
        (5, 0, 10, 10),
    ) == pytest.approx(1 / 3)


def test_empty_candidates(
    image,
    verifier,
    classifier,
):
    result = verifier.verify(
        image,
        (),
    )

    assert result.bird_count == 0
    assert result.pig_count == 0
    assert result.comparisons == 0

    classifier.classify.assert_not_called()


def test_verified_bird(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction()

    result = verifier.verify(
        image,
        (candidate(),),
    )

    assert result.bird_count == 1
    assert result.pig_count == 0
    assert result.birds[0].kind == "red"


def test_verified_pig(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction(
        species="pig",
    )

    result = verifier.verify(
        image,
        (candidate(kind="pig"),),
    )

    assert result.bird_count == 0
    assert result.pig_count == 1


def test_cross_species_reclassification(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction(
        species="pig",
    )

    result = verifier.verify(
        image,
        (candidate(kind="green"),),
    )

    assert result.bird_count == 0
    assert result.pig_count == 1
    assert result.reclassified_count == 1


def test_recovered_bbox(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction(
        bbox=(25, 25, 30, 30),
    )

    result = verifier.verify(
        image,
        (candidate(),),
    )

    assert result.birds[0].bbox == (25, 25, 30, 30)

    assert result.birds[0].original_bbox == (30, 30, 20, 20)


def test_low_score_rejection(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction(
        score=0.5,
        accepted=False,
    )

    result = verifier.verify(
        image,
        (candidate(),),
    )

    assert result.bird_count == 0
    assert result.rejected[0].reason == "low_score"


def test_ambiguity_rejection(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction(
        margin=0.01,
        accepted=False,
    )

    result = verifier.verify(
        image,
        (candidate(),),
    )

    assert result.bird_count == 0
    assert result.rejected[0].reason == "ambiguous"


def test_candidate_deduplication(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction()

    result = verifier.verify(
        image,
        (
            candidate(score=0.9),
            candidate(score=0.8),
        ),
    )

    assert result.bird_count == 1
    assert result.candidate_duplicates == 1
    assert classifier.classify.call_count == 1


def test_cross_species_duplicate(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction(
        species="pig",
    )

    result = verifier.verify(
        image,
        (
            candidate(kind="green"),
            candidate(kind="pig"),
        ),
    )

    assert result.pig_count == 1
    assert result.bird_count == 0
    assert result.entity_duplicates == 1


def test_distinct_entities(
    image,
    verifier,
    classifier,
):
    classifier.classify.side_effect = (
        prediction(
            bbox=(30, 30, 20, 20),
        ),
        prediction(
            bbox=(80, 30, 20, 20),
        ),
    )

    result = verifier.verify(
        image,
        (
            candidate(
                bbox=(30, 30, 20, 20),
            ),
            candidate(
                bbox=(80, 30, 20, 20),
            ),
        ),
    )

    assert result.bird_count == 2
    assert result.entity_duplicates == 0


def test_candidate_budget(
    image,
    classifier,
):
    verifier = EntityVerifier(
        classifier,
        EntityVerificationConfig(
            max_candidates=1,
        ),
    )

    classifier.classify.return_value = prediction()

    result = verifier.verify(
        image,
        (
            candidate(score=0.9),
            candidate(
                bbox=(80, 30, 20, 20),
                score=0.8,
            ),
        ),
    )

    assert result.budget_dropped == 1
    assert result.bird_count == 1
    assert classifier.classify.call_count == 1


def test_invalid_candidate(
    image,
    verifier,
    classifier,
):
    result = verifier.verify(
        image,
        (
            candidate(
                bbox=(-10, 0, 20, 20),
            ),
        ),
    )

    assert result.bird_count == 0
    assert result.rejected[0].reason == ("invalid_candidate")

    classifier.classify.assert_not_called()


def test_comparison_accounting(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction()

    result = verifier.verify(
        image,
        (candidate(),),
    )

    assert result.comparisons == 20


def test_input_unchanged(
    image,
    verifier,
    classifier,
):
    classifier.classify.return_value = prediction()

    original = image.copy()

    verifier.verify(
        image,
        (candidate(),),
    )

    assert np.array_equal(
        image,
        original,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_iou": -1},
        {"entity_iou": 1.5},
        {"min_score": -1},
        {"min_margin": 1.5},
        {"max_candidates": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EntityVerificationConfig(**kwargs)
