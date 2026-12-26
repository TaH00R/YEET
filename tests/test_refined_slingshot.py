from dataclasses import replace

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotConfig,
    AdaptiveSlingshotDetector,
    wood_mask,
)
from yeet.vision.detectors.refined_slingshot import (
    RefinedSlingshotDetector,
    SlingshotRefinementConfig,
    capped_template_error,
)

BACKGROUND = (220, 200, 170)


@pytest.fixture
def template():
    image = np.full((90, 42, 3), BACKGROUND, dtype=np.uint8)

    cv2.line(image, (21, 87), (21, 45), (40, 100, 170), 9)
    cv2.line(image, (21, 45), (8, 3), (40, 100, 170), 9)
    cv2.line(image, (21, 45), (34, 3), (40, 100, 170), 9)
    cv2.line(image, (22, 80), (22, 48), (65, 140, 210), 3)

    return image


@pytest.fixture
def coarse(template):
    return AdaptiveSlingshotDetector(
        template,
        AdaptiveSlingshotConfig(
            search_roi=(0.0, 0.0, 1.0, 1.0),
            silhouette_threshold=0.60,
            global_fallback=False,
        ),
    )


def place(template, scale, x=100, y=120):
    size = (round(42 * scale), round(90 * scale))
    image = np.full((300, 500, 3), BACKGROUND, dtype=np.uint8)
    image[y : y + size[1], x : x + size[0]] = cv2.resize(
        template,
        size,
        interpolation=cv2.INTER_AREA,
    )

    return image


@pytest.mark.parametrize("scale", [0.82, 0.86, 0.94, 1.0, 1.06])
def test_recovers_intermediate_scale(template, coarse, scale):
    result = RefinedSlingshotDetector(template, coarse).detect(place(template, scale))

    assert result.scale == pytest.approx(scale, abs=0.021)
    assert result.anchor[0] == pytest.approx(100 + 21 * scale, abs=1)
    assert result.anchor[1] == pytest.approx(120 - 13.5 * scale, abs=1)


def test_occluded_fork_keeps_same_geometry(template, coarse):
    image = place(template, 0.86)
    detection = coarse.detect(image)
    refiner = RefinedSlingshotDetector(template, coarse)
    clean = refiner.refine(image, detection)

    cv2.circle(image, (124, 134), 9, (245, 245, 245), -1)

    covered = refiner.refine(image, detection)

    assert covered.scale == pytest.approx(clean.scale, abs=0.011)
    assert covered.anchor == pytest.approx(clean.anchor, abs=1)


def test_poor_fit_preserves_coarse_detection(template, coarse):
    image = place(template, 0.86)
    detection = coarse.detect(image)
    noise = np.random.default_rng(4).integers(0, 256, image.shape, dtype=np.uint8)

    assert (
        RefinedSlingshotDetector(template, coarse).refine(noise, detection) is detection
    )


def test_missing_slingshot(template, coarse):
    blank = np.full((300, 500, 3), BACKGROUND, dtype=np.uint8)

    assert RefinedSlingshotDetector(template, coarse).detect(blank) is None


def test_error_is_symmetric_for_unsigned_images():
    mask = np.ones((4, 4), dtype=np.uint8)
    dark = np.full((4, 4, 3), 10, dtype=np.uint8)
    bright = np.full((4, 4, 3), 20, dtype=np.uint8)

    assert capped_template_error(dark, bright, mask, 0, 0, 0, 0, 40)[0] == 10
    assert capped_template_error(bright, dark, mask, 0, 0, 0, 0, 40)[0] == 10


@pytest.mark.parametrize(
    "values",
    [
        {"scale_radius": -1},
        {"scale_step": 0},
        {"error_cap": 0},
        {"maximum_error": 50},
        {"anchor_x": float("nan")},
    ],
)
def test_invalid_refinement(values):
    with pytest.raises(ValueError):
        SlingshotRefinementConfig(**values)


def test_large_loaded_bird_does_not_shrink_slingshot():
    template = cv2.imread("data/templates/slingshot.png")

    if template is None:
        pytest.skip("Slingshot template unavailable")

    detector = AdaptiveSlingshotDetector(template)
    image = np.full((1053, 1840, 3), (240, 225, 200), dtype=np.uint8)
    size = (38, 81)
    patch = cv2.resize(template, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(wood_mask(template), size, interpolation=cv2.INTER_NEAREST) > 0
    image[672:753, 454:492][mask] = patch[mask]

    clean = detector.detect(image)

    cv2.circle(image, (481, 686), 11, (245, 245, 245), -1)

    covered = detector.detect(image)

    assert clean.scale == 0.9
    assert covered.scale == pytest.approx(clean.scale)
    assert covered.anchor == pytest.approx(clean.anchor, abs=2)


def test_refinement_preserves_detection_score(template, coarse):
    image = place(template, 0.86)
    detection = replace(coarse.detect(image), score=0.77)
    refined = RefinedSlingshotDetector(template, coarse).refine(image, detection)

    assert refined.score == 0.77


@pytest.mark.parametrize("scale", [0.875, 0.915, 0.955])
def test_scale_is_not_limited_to_whole_pixel_templates(template, coarse, scale):
    image = np.full((300, 500, 3), BACKGROUND, dtype=np.uint8)
    matrix = np.array([[scale, 0, 100.3], [0, scale, 120.4]])
    cv2.warpAffine(
        template,
        matrix,
        (500, 300),
        dst=image,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_TRANSPARENT,
    )

    result = RefinedSlingshotDetector(template, coarse).detect(image)

    assert result.scale == pytest.approx(scale, abs=0.015)
    assert result.anchor[1] == pytest.approx(120.4 - 13.5 * scale, abs=1)
