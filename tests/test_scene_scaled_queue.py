from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.detectors.contextual_verification import (
    ContextualVerificationPolicy,
)
from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    EntityVerifier,
    RejectedEntity,
    VerifiedEntity,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)
from yeet.vision.detectors.sprite_appearance import (
    AppearanceMatch,
    AppearanceResult,
)


@pytest.mark.parametrize(
    ("species", "margin", "expected"),
    (
        ("red", 0.065, True),
        ("red", 0.010, False),
        ("terence", 0.065, False),
        ("pink", 0.065, False),
    ),
)
def test_scene_scaled_queue_recovery(
    species,
    margin,
    expected,
):
    image = np.zeros(
        (1053, 1840, 3),
        dtype=np.uint8,
    )

    sling = SlingshotDetection(
        (511, 723, 38, 81),
        (530.0, 710.85),
        0.90,
        0.90,
    )

    candidate = EntityCandidate(
        "red",
        (415, 814, 19, 17),
        0.80,
    )

    rejected = [
        RejectedEntity(
            candidate,
            "queue_species_conflict",
            "terence",
            0.7849,
            0.02,
        ),
    ]

    verified = [
        VerifiedEntity(
            kind="red",
            bbox=(447, 783, 22, 22),
            score=0.8372,
            margin=0.0320,
            sprite_name="BIRD_RED",
            original_kind="red",
            original_bbox=(447, 783, 22, 22),
            context="queue",
        ),
    ]

    classifier = Mock()

    classifier.classify.return_value = AppearanceResult(
        best=AppearanceMatch(
            species,
            "sprite",
            (408, 820, 26, 22),
            0.84,
        ),
        alternatives=(
            AppearanceMatch(
                "yellow",
                "alternative",
                (408, 820, 26, 22),
                0.70,
            ),
        ),
        accepted=True,
        margin=margin,
        comparisons=178,
    )

    verifier = EntityVerifier(
        Mock(),
        policy=ContextualVerificationPolicy(),
        scene_scale_classifier=classifier,
    )

    comparisons = verifier._recover_scene_scaled_queue(
        image,
        sling,
        verified,
        rejected,
        (),
        None,
        0.50,
    )

    assert comparisons == 178

    if expected:
        assert len(verified) == 2
        assert verified[-1].kind == "red"
        assert not rejected
    else:
        assert len(verified) == 1
        assert len(rejected) == 1
