import cv2
import numpy as np
import pytest

from yeet.vision.detectors.contextual_verification import ContextualVerificationPolicy
from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    EntityVerificationConfig,
    pig_skin_fraction,
)
from yeet.vision.detectors.slingshot import SlingshotDetection

SKIN = (60, 210, 95)
FOLIAGE = (50, 160, 130)


def patch(color):
    return np.full((40, 40, 3), color, dtype=np.uint8)


def test_foliage_is_not_pig_skin():
    assert pig_skin_fraction(patch(FOLIAGE), (0, 0, 40, 40)) == 0


def test_pig_body_is_pig_skin():
    assert pig_skin_fraction(patch(SKIN), (0, 0, 40, 40)) == 1


def test_helmeted_pig_retains_support():
    image = patch((110, 110, 110))
    cv2.rectangle(image, (4, 28), (35, 36), SKIN, -1)

    fraction = pig_skin_fraction(image, (0, 0, 40, 40))

    assert fraction >= EntityVerificationConfig().min_pig_skin_fraction


def test_empty_region_has_no_skin():
    assert pig_skin_fraction(patch(SKIN), (50, 50, 10, 10)) == 0


@pytest.mark.parametrize(("extent", "accepted"), [(16, False), (21, True)])
def test_minimum_physical_pig_size(extent, accepted):
    sling = SlingshotDetection(
        bbox=(454, 674, 38, 81),
        anchor=(473.0, 661.85),
        score=0.85,
        scale=0.9,
    )
    bbox = (1102, 811, extent, extent)
    candidate = EntityCandidate("pig", bbox, 0.85)

    decision = ContextualVerificationPolicy().evaluate(
        candidate=candidate,
        species="pig",
        bbox=bbox,
        score=0.85,
        margin=0.2,
        slingshot=sling,
        pig_candidates=(candidate,),
    )

    assert decision.accepted is accepted
