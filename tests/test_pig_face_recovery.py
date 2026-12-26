from types import SimpleNamespace

import numpy as np
import pytest

from yeet.vision.detectors.pig_face_recovery import (
    PigFaceRecovery,
    overlaps,
)


class FakeClassifier:
    def __init__(self, species="pig", score=0.80, margin=0.10):
        self.species = species
        self.score = score
        self.margin = margin
        self.calls = 0

    def classify(self, image, bbox):
        self.calls += 1

        return SimpleNamespace(
            best=SimpleNamespace(
                species=self.species,
                bbox=bbox,
                score=self.score,
                sprite_name="test_sprite",
            ),
            margin=self.margin,
        )


@pytest.fixture
def frame():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[20:40, 20:40] = (0, 220, 0)
    return image


def test_detect_face_candidate(frame):
    engine = PigFaceRecovery(FakeClassifier())

    assert engine.candidates(frame) == ((20, 20, 20, 20),)


def test_recover_valid_pig(frame):
    engine = PigFaceRecovery(FakeClassifier())

    recovered = engine.recover(frame)

    assert len(recovered) == 1
    assert recovered[0].bbox == (20, 20, 20, 20)


@pytest.mark.parametrize(
    "species,score,margin",
    [
        ("yellow", 0.90, 0.20),
        ("pig", 0.60, 0.20),
        ("pig", 0.85, 0.01),
    ],
)
def test_reject_unreliable_candidate(
    frame,
    species,
    score,
    margin,
):
    classifier = FakeClassifier(
        species=species,
        score=score,
        margin=margin,
    )

    engine = PigFaceRecovery(classifier)

    assert engine.recover(frame) == ()


def test_preserve_existing_detection(frame):
    classifier = FakeClassifier()
    engine = PigFaceRecovery(classifier)

    recovered = engine.recover(
        frame,
        existing=((20, 20, 20, 20),),
    )

    assert recovered == ()
    assert classifier.calls == 0


def test_empty_image():
    engine = PigFaceRecovery(FakeClassifier())

    image = np.zeros((64, 64, 3), dtype=np.uint8)

    assert engine.recover(image) == ()


def test_overlap_containment():
    assert overlaps(
        (20, 20, 10, 10),
        (10, 10, 40, 40),
    )


def test_separate_entities():
    assert not overlaps(
        (0, 0, 10, 10),
        (30, 30, 10, 10),
    )
