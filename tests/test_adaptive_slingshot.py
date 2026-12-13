from unittest.mock import patch

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotConfig,
    AdaptiveSlingshotDetector,
    rectangular_sums,
    same_location,
    select_candidate,
    silhouette_response,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@pytest.fixture
def template():
    image = np.full(
        (90, 42, 3),
        (220, 200, 170),
        dtype=np.uint8,
    )

    cv2.line(
        image,
        (21, 87),
        (21, 45),
        (40, 100, 170),
        9,
    )

    cv2.line(
        image,
        (21, 45),
        (8, 3),
        (40, 100, 170),
        9,
    )

    cv2.line(
        image,
        (21, 45),
        (34, 3),
        (40, 100, 170),
        9,
    )

    cv2.line(
        image,
        (22, 80),
        (22, 48),
        (65, 140, 210),
        3,
    )

    return image


@pytest.fixture
def config():
    return AdaptiveSlingshotConfig(
        scales=(1.0,),
        search_roi=(0.0, 0.0, 1.0, 1.0),
        silhouette_threshold=0.75,
        global_fallback=False,
    )


@pytest.fixture
def detector(template, config):
    return AdaptiveSlingshotDetector(
        template,
        config,
    )


@pytest.fixture
def scene(template):
    image = np.full(
        (300, 500, 3),
        (220, 200, 170),
        dtype=np.uint8,
    )

    image[120:210, 100:142] = template

    return image


def candidate(x, y, score):
    return SlingshotDetection(
        bbox=(x, y, 40, 90),
        anchor=(x + 20, y - 13.5),
        score=score,
        scale=1.0,
        method="silhouette",
    )


def test_integral_image():
    binary = np.array(
        [
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
        ],
        dtype=np.float32,
    )

    integral = cv2.integral(
        binary,
        sdepth=cv2.CV_64F,
    )

    result = rectangular_sums(
        integral,
        2,
        2,
    )

    np.testing.assert_array_equal(
        result,
        [
            [2, 3],
            [3, 3],
        ],
    )


@pytest.mark.parametrize(
    "width,height",
    [(1, 1), (2, 3), (5, 7), (20, 20)],
)
def test_rectangular_sums_against_naive(
    width,
    height,
):
    rng = np.random.default_rng(42)

    binary = rng.integers(
        0,
        2,
        size=(20, 20),
    ).astype(np.float32)

    integral = cv2.integral(
        binary,
        sdepth=cv2.CV_64F,
    )

    actual = rectangular_sums(
        integral,
        width,
        height,
    )

    expected = np.array(
        [
            [
                binary[
                    y : y + height,
                    x : x + width,
                ].sum()
                for x in range(21 - width)
            ]
            for y in range(21 - height)
        ]
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "width,height",
    [(0, 2), (2, 0), (21, 2), (2, 21)],
)
def test_invalid_rectangle(width, height):
    integral = np.zeros(
        (21, 21),
        dtype=np.float64,
    )

    with pytest.raises(ValueError):
        rectangular_sums(
            integral,
            width,
            height,
        )


def test_exact_silhouette_response(detector):
    template = detector.templates[0]

    binary = template.binary.copy()

    integral = cv2.integral(
        binary,
        sdepth=cv2.CV_64F,
    )

    response = silhouette_response(
        binary,
        integral,
        template,
    )

    assert response.shape == (1, 1)
    assert response[0, 0] == pytest.approx(1)


def test_extra_foreground_penalty(detector):
    template = detector.templates[0]

    binary = np.ones_like(template.binary)

    integral = cv2.integral(
        binary,
        sdepth=cv2.CV_64F,
    )

    response = silhouette_response(
        binary,
        integral,
        template,
    )

    expected = template.area / binary.size

    assert response[0, 0] == pytest.approx(expected)


def test_empty_candidate_list():
    assert (
        select_candidate(
            [],
            0.6,
            0.03,
        )
        is None
    )


def test_low_score_rejected():
    assert (
        select_candidate(
            [candidate(100, 100, 0.4)],
            0.6,
            0.03,
        )
        is None
    )


def test_clear_candidate():
    first = candidate(100, 100, 0.9)
    second = candidate(300, 100, 0.7)

    assert (
        select_candidate(
            [second, first],
            0.6,
            0.03,
        )
        == first
    )


def test_ambiguous_candidates():
    first = candidate(100, 100, 0.9)
    second = candidate(300, 100, 0.89)

    assert (
        select_candidate(
            [first, second],
            0.6,
            0.03,
        )
        is None
    )


def test_nearby_candidates():
    first = candidate(100, 100, 0.9)
    second = candidate(103, 102, 0.89)

    assert same_location(first, second)

    assert (
        select_candidate(
            [first, second],
            0.6,
            0.03,
        )
        == first
    )


def test_distinct_candidates():
    assert not same_location(
        candidate(100, 100, 0.9),
        candidate(300, 100, 0.9),
    )


def test_exact_detection(detector, scene):
    result = detector.detect(scene)

    assert result is not None
    assert result.method == "silhouette"
    assert result.bbox == (100, 120, 42, 90)

    np.testing.assert_allclose(
        result.anchor,
        (121, 106.5),
        atol=1,
    )


def test_input_not_modified(detector, scene):
    original = scene.copy()

    detector.detect(scene)

    np.testing.assert_array_equal(
        scene,
        original,
    )


def test_empty_scene(detector):
    image = np.zeros(
        (300, 500, 3),
        dtype=np.uint8,
    )

    assert detector.detect(image) is None


def test_duplicate_slingshots(
    detector,
    scene,
    template,
):
    scene[120:210, 350:392] = template

    assert detector.detect(scene) is None


def test_global_fallback(template, scene):
    detector = AdaptiveSlingshotDetector(
        template,
        AdaptiveSlingshotConfig(
            scales=(1.0,),
            search_roi=(0.6, 0.0, 1.0, 1.0),
            silhouette_threshold=0.75,
            global_fallback=True,
        ),
    )

    result = detector.detect(scene)

    assert result is not None
    assert result.method == "silhouette_global"
    assert result.bbox == (100, 120, 42, 90)


def test_global_fallback_disabled(
    template,
    scene,
):
    detector = AdaptiveSlingshotDetector(
        template,
        AdaptiveSlingshotConfig(
            scales=(1.0,),
            search_roi=(0.6, 0.0, 1.0, 1.0),
            global_fallback=False,
        ),
    )

    assert detector.detect(scene) is None


def test_masked_fallback(detector, scene):
    with patch(
        "yeet.vision.detectors.adaptive_slingshot.silhouette_response",
        return_value=np.zeros(
            (211, 459),
            dtype=np.float32,
        ),
    ):
        result = detector.detect(scene)

    assert result is not None
    assert result.method == "masked"
    assert result.bbox == (100, 120, 42, 90)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
        np.zeros((0, 0, 3), dtype=np.uint8),
    ],
)
def test_invalid_image(detector, image):
    with pytest.raises(ValueError):
        detector.detect(image)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scales": ()},
        {"scales": (0.0,)},
        {"silhouette_threshold": 0},
        {"masked_threshold": 1.1},
        {"ambiguity_margin": -0.1},
        {"search_roi": (0.8, 0.0, 0.2, 1.0)},
        {"candidates_per_scale": 1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        AdaptiveSlingshotConfig(**kwargs)
