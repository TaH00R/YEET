import cv2
import numpy as np
import pytest

from yeet.vision.detectors.birds import BirdDetector
from yeet.vision.detectors.slingshot import (
    SlingshotConfig,
    SlingshotDetection,
    SlingshotDetector,
    find_loaded_bird,
)


@pytest.fixture
def template():
    rng = np.random.default_rng(42)

    return rng.integers(
        0,
        256,
        size=(40, 24),
        dtype=np.uint8,
    )


@pytest.fixture
def config():
    return SlingshotConfig(
        scales=(1.0,),
        min_score=0.95,
        anchor_x=0.5,
        anchor_y=0.25,
    )


def test_exact_match(template, config):
    scene = np.zeros((150, 200), dtype=np.uint8)

    scene[60:100, 80:104] = template

    result = SlingshotDetector(
        template,
        config,
    ).detect(scene)

    assert result is not None
    assert result.bbox == (80, 60, 24, 40)
    assert result.anchor == (92.0, 70.0)
    assert result.scale == 1.0
    assert result.score == pytest.approx(1.0, abs=1e-5)


def test_missing_template(template, config):
    scene = np.zeros((150, 200), dtype=np.uint8)

    detector = SlingshotDetector(template, config)

    assert detector.detect(scene) is None


@pytest.mark.parametrize("scale", [0.75, 1.0, 1.25])
def test_multiscale_matching(template, scale):
    width = round(template.shape[1] * scale)
    height = round(template.shape[0] * scale)

    resized = cv2.resize(
        template,
        (width, height),
        interpolation=(cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
    )

    scene = np.zeros((200, 300), dtype=np.uint8)

    scene[
        60 : 60 + height,
        80 : 80 + width,
    ] = resized

    detector = SlingshotDetector(
        template,
        SlingshotConfig(
            scales=(0.75, 1.0, 1.25),
            min_score=0.95,
            anchor_y=0.25,
        ),
    )

    result = detector.detect(scene)

    assert result is not None
    assert result.scale == scale
    assert result.bbox == (80, 60, width, height)


def test_roi_coordinates(template):
    scene = np.zeros((200, 300), dtype=np.uint8)

    scene[100:140, 120:144] = template

    detector = SlingshotDetector(
        template,
        SlingshotConfig(
            scales=(1.0,),
            min_score=0.95,
            anchor_y=0.25,
            search_roi=(0.2, 0.2, 0.8, 0.9),
        ),
    )

    result = detector.detect(scene)

    assert result is not None
    assert result.bbox == (120, 100, 24, 40)


def test_roi_excludes_template(template):
    scene = np.zeros((200, 300), dtype=np.uint8)

    scene[100:140, 200:224] = template

    detector = SlingshotDetector(
        template,
        SlingshotConfig(
            scales=(1.0,),
            min_score=0.95,
            search_roi=(0.0, 0.0, 0.5, 1.0),
        ),
    )

    assert detector.detect(scene) is None


def test_template_larger_than_image(template, config):
    scene = np.zeros((10, 10), dtype=np.uint8)

    detector = SlingshotDetector(template, config)

    assert detector.detect(scene) is None


def test_constant_template():
    template = np.zeros((40, 24), dtype=np.uint8)

    with pytest.raises(ValueError):
        SlingshotDetector(template)


def test_brightness_invariance(config):
    rng = np.random.default_rng(42)

    template = rng.integers(
        30,
        150,
        size=(40, 24),
        dtype=np.uint8,
    )

    scene = np.zeros((150, 200), dtype=np.uint8)

    scene[60:100, 80:104] = template + 30

    result = SlingshotDetector(
        template,
        config,
    ).detect(scene)

    assert result is not None
    assert result.bbox == (80, 60, 24, 40)
    assert result.score == pytest.approx(1.0, abs=1e-5)


def test_input_not_modified(template, config):
    scene = np.zeros((150, 200), dtype=np.uint8)

    scene[60:100, 80:104] = template

    original = scene.copy()

    SlingshotDetector(template, config).detect(scene)

    np.testing.assert_array_equal(scene, original)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scales": ()},
        {"scales": (0.0,)},
        {"scales": (-1.0,)},
        {"scales": (float("nan"),)},
        {"min_score": 0},
        {"min_score": 1.1},
        {"anchor_x": float("inf")},
        {"search_roi": (0.8, 0.0, 0.2, 1.0)},
        {"search_roi": (0.0, 0.0, 1.5, 1.0)},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SlingshotConfig(**kwargs)


@pytest.fixture
def birds():
    scene = np.zeros((300, 500, 3), dtype=np.uint8)

    cv2.circle(scene, (100, 100), 12, (20, 20, 220), -1)
    cv2.circle(scene, (200, 200), 12, (20, 20, 220), -1)

    return BirdDetector().detect(scene).detections


@pytest.fixture
def slingshot():
    return SlingshotDetection(
        bbox=(85, 110, 30, 80),
        anchor=(102.0, 101.0),
        score=0.95,
        scale=1.0,
    )


def test_loaded_bird(slingshot, birds):
    result = find_loaded_bird(slingshot, birds)

    assert result is not None

    np.testing.assert_allclose(
        result.center,
        (100, 100),
        atol=1,
    )


def test_no_nearby_bird(slingshot, birds):
    assert (
        find_loaded_bird(
            slingshot,
            birds,
            max_distance=1,
        )
        is None
    )


def test_empty_bird_list(slingshot):
    assert find_loaded_bird(slingshot, ()) is None


@pytest.mark.parametrize("distance", [0, -1, float("nan")])
def test_invalid_distance(slingshot, birds, distance):
    with pytest.raises(ValueError):
        find_loaded_bird(
            slingshot,
            birds,
            max_distance=distance,
        )
