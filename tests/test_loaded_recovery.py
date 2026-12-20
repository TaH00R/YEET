from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.detectors.cached_appearance import CachedAppearanceClassifier
from yeet.vision.detectors.contextual_verification import ContextualVerificationPolicy
from yeet.vision.detectors.entity_verification import EntityCandidate, EntityVerifier
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceResult,
    ShortlistResult,
)
from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.vision.detectors.sprite_appearance import AppearanceMatch, AppearanceResult


def setup_case(
    kind="red",
    score=0.7771,
    margin=0.0469,
    matched_kind="red",
):
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)

    sling = SlingshotDetection(
        (520, 771, 42, 90),
        (541.0, 757.5),
        0.91,
        1.0,
    )

    candidate = EntityCandidate(
        kind,
        (536, 748, 13, 12),
        0.8,
    )

    primary = Mock()

    primary.classify.return_value = OptimizedAppearanceResult(
        AppearanceResult(
            AppearanceMatch(
                "terence",
                "initial",
                candidate.bbox,
                0.7644,
            ),
            (),
            False,
            0.01,
            20,
        ),
        ShortlistResult((), 54),
    )

    reference = Mock()

    reference.classify.return_value = AppearanceResult(
        AppearanceMatch(
            matched_kind,
            "recovery",
            (525, 746, 27, 26),
            score,
        ),
        (),
        False,
        margin,
        268,
    )

    verifier = EntityVerifier(
        primary,
        policy=ContextualVerificationPolicy(),
        loaded_classifier=CachedAppearanceClassifier(
            reference,
            max_entries=128,
        ),
    )

    return image, sling, candidate, primary, reference, verifier


def test_recover_reported_loaded_fragment():
    image, sling, candidate, _, reference, verifier = setup_case()

    result = verifier.verify(
        image,
        (candidate,),
        slingshot=sling,
    )

    assert result.bird_count == 1
    assert result.birds[0].context == "loaded"
    assert result.birds[0].bbox == (525, 746, 27, 26)
    assert result.birds[0].original_bbox == candidate.bbox
    assert not result.rejected
    assert result.comparisons == 288

    assert reference.classify.call_args.args[1] == (
        530,
        746,
        23,
        23,
    )


def test_recovery_rejects_uncertain_matches():
    for kwargs in (
        {"score": 0.74},
        {"margin": 0.02},
        {"matched_kind": "pig"},
        {"matched_kind": "yellow"},
    ):
        image, sling, candidate, _, _, verifier = setup_case(
            **kwargs,
        )

        result = verifier.verify(
            image,
            (candidate,),
            slingshot=sling,
        )

        assert result.bird_count == 0
        assert len(result.rejected) == 1


def test_recovery_requires_anchor_support():
    image, sling, _, _, reference, verifier = setup_case()

    for candidates in (
        (),
        (EntityCandidate("red", (700, 838, 13, 12), 0.8),),
        (EntityCandidate("orange", (542, 763, 6, 6), 0.8),),
    ):
        verifier.verify(
            image,
            candidates,
            slingshot=sling,
        )

    reference.classify.assert_not_called()


def test_recovery_skips_verified_loaded_bird():
    image, sling, candidate, primary, reference, verifier = setup_case()

    primary.classify.return_value = OptimizedAppearanceResult(
        AppearanceResult(
            AppearanceMatch(
                "red",
                "normal",
                (525, 746, 27, 26),
                0.85,
            ),
            (),
            True,
            0.06,
            20,
        ),
        ShortlistResult((), 54),
    )

    result = verifier.verify(
        image,
        (candidate,),
        slingshot=sling,
    )

    assert result.bird_count == 1
    reference.classify.assert_not_called()


def test_recovery_cache_invalidates_changed_anchor():
    image, sling, candidate, _, reference, verifier = setup_case()

    for _ in range(2):
        result = verifier.verify(
            image,
            (candidate,),
            slingshot=sling,
        )

        assert result.bird_count == 1

    assert reference.classify.call_count == 1

    image[755, 540] = 255

    verifier.verify(
        image,
        (candidate,),
        slingshot=sling,
    )

    assert reference.classify.call_count == 2


def test_adaptive_loaded_recovery():
    image, sling, candidate, _, reference, verifier = setup_case(
        score=0.762551,
        margin=0.039401,
    )

    initial = reference.classify.return_value

    expanded = replace(
        initial,
        margin=0.044850,
    )

    reference.classify.side_effect = (
        initial,
        expanded,
    )

    result = verifier.verify(
        image,
        (candidate,),
        slingshot=sling,
    )

    assert result.bird_count == 1
    assert result.birds[0].context == "loaded"
    assert result.birds[0].kind == "red"
    assert result.birds[0].margin == pytest.approx(0.044850)
    assert result.comparisons == 556
    assert not result.rejected

    calls = reference.classify.call_args_list

    assert len(calls) == 2

    assert calls[0].args[1] == (
        530,
        746,
        23,
        23,
    )

    assert calls[1].args[1] == (
        528,
        744,
        26,
        26,
    )


def test_adaptive_recovery_remains_uncertain():
    image, sling, candidate, _, reference, verifier = setup_case(
        score=0.762551,
        margin=0.039401,
    )

    result = verifier.verify(
        image,
        (candidate,),
        slingshot=sling,
    )

    assert result.bird_count == 0
    assert len(result.rejected) == 1
    assert reference.classify.call_count == 2
    assert result.comparisons == 556


@pytest.mark.parametrize(
    ("score", "margin", "matched_kind"),
    (
        (0.74, 0.039, "red"),
        (0.77, 0.020, "red"),
        (0.77, 0.039, "pig"),
        (0.77, 0.039, "yellow"),
    ),
)
def test_adaptive_recovery_rejects_invalid_support(
    score,
    margin,
    matched_kind,
):
    image, sling, candidate, _, reference, verifier = setup_case(
        score=score,
        margin=margin,
        matched_kind=matched_kind,
    )

    result = verifier.verify(
        image,
        (candidate,),
        slingshot=sling,
    )

    assert result.bird_count == 0
    assert reference.classify.call_count == 1


def test_adaptive_recovery_rejects_expanded_species_conflict():
    image, sling, candidate, _, reference, verifier = setup_case(
        score=0.762551,
        margin=0.039401,
    )

    initial = reference.classify.return_value

    expanded = replace(
        initial,
        best=replace(
            initial.best,
            species="yellow",
            score=0.85,
        ),
        margin=0.10,
    )

    reference.classify.side_effect = (
        initial,
        expanded,
    )

    result = verifier.verify(
        image,
        (candidate,),
        slingshot=sling,
    )

    assert result.bird_count == 0
    assert reference.classify.call_count == 2


def test_adaptive_recovery_uses_cached_hypotheses():
    image, sling, candidate, _, reference, verifier = setup_case(
        score=0.762551,
        margin=0.039401,
    )

    initial = reference.classify.return_value

    expanded = replace(
        initial,
        margin=0.044850,
    )

    reference.classify.side_effect = (
        initial,
        expanded,
    )

    for _ in range(10):
        result = verifier.verify(
            image,
            (candidate,),
            slingshot=sling,
        )

        assert result.bird_count == 1

    assert reference.classify.call_count == 2

    stats = verifier.loaded_classifier.recognition_cache_info()

    assert stats.hits == 18
    assert stats.misses == 2
    assert stats.entries == 2
