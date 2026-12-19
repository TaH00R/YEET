import cv2
import numpy as np
import pytest

from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    BirdType,
    universal_profiles,
)


@pytest.fixture
def detector():
    return BirdDetector(
        BirdDetectorConfig(
            profiles=universal_profiles(),
        )
    )


@pytest.fixture
def scene():
    return np.zeros((400, 600, 3), dtype=np.uint8)


SPECIES = (
    (BirdType.RED, (20, 20, 220), 12),
    (BirdType.YELLOW, (20, 230, 230), 12),
    (BirdType.BLUE, (220, 100, 30), 8),
    (BirdType.BLACK, (35, 35, 35), 15),
    (BirdType.WHITE, (235, 235, 235), 15),
    (BirdType.GREEN, (40, 180, 40), 12),
    (BirdType.TERENCE, (25, 25, 150), 35),
    (BirdType.ORANGE, (20, 130, 240), 9),
    (BirdType.PINK, (180, 80, 240), 12),
)


def test_all_profiles_present():
    kinds = {profile.kind for profile in universal_profiles()}

    assert kinds == set(BirdType) - {BirdType.UNKNOWN}


def test_unique_profiles():
    profiles = universal_profiles()

    assert len(profiles) == 9
    assert len({profile.kind for profile in profiles}) == 9


@pytest.mark.parametrize(
    ("kind", "color", "radius"),
    SPECIES,
)
def test_species_detection(
    detector,
    scene,
    kind,
    color,
    radius,
):
    cv2.circle(scene, (150, 150), radius, color, -1)

    result = detector.detect(scene)

    assert result.count == 1
    assert result.detections[0].kind == kind.value

    np.testing.assert_allclose(
        result.detections[0].center,
        (150, 150),
        atol=1,
    )


def test_all_species_in_one_scene(detector, scene):
    expected = set()

    for index, (kind, color, radius) in enumerate(SPECIES):
        x = 100 + index % 3 * 180
        y = 80 + index // 3 * 120

        cv2.circle(scene, (x, y), radius, color, -1)
        expected.add(kind.value)

    result = detector.detect(scene)

    assert result.count == 9
    assert {item.kind for item in result.detections} == expected


def test_empty_scene(detector, scene):
    assert detector.detect(scene).count == 0


def test_small_noise(detector, scene):
    for index, (_, color, _) in enumerate(SPECIES):
        cv2.circle(
            scene,
            (30 + index * 50, 100),
            1,
            color,
            -1,
        )

    assert detector.detect(scene).count == 0


def test_large_background(detector, scene):
    scene[:] = (235, 235, 235)

    assert detector.detect(scene).count == 0


def test_masks_available_for_all_species(detector, scene):
    result = detector.detect(scene)

    expected = set(BirdType) - {BirdType.UNKNOWN}

    assert set(result.raw_masks) == expected
    assert set(result.cleaned_masks) == expected


def test_input_unchanged(detector, scene):
    cv2.circle(scene, (150, 150), 12, (20, 20, 220), -1)

    original = scene.copy()

    detector.detect(scene)

    np.testing.assert_array_equal(scene, original)
