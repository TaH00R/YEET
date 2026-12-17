from dataclasses import replace

import cv2
import numpy as np
import pytest

from yeet.vision.adaptive_terrain import (
    DEFAULT_ADAPTIVE_CONFIG,
    AdaptiveTerrainConfig,
    AdaptiveTerrainSegmenter,
    fill_enclosed_holes,
    learn_palette,
)
from yeet.world.geometry import Point

PALETTES = (
    ((140, 200, 240), (145, 100, 55)),
    ((15, 85, 105), (55, 40, 43)),
    ((100, 150, 190), (220, 230, 240)),
    ((100, 100, 150), (65, 65, 70)),
    ((40, 60, 100), (175, 45, 30)),
    ((170, 200, 220), (60, 110, 50)),
    ((25, 25, 45), (130, 65, 150)),
    ((230, 180, 110), (40, 40, 40)),
)


FAST_CONFIG = replace(
    DEFAULT_ADAPTIVE_CONFIG,
    grabcut_iterations=0,
    processing_width=320,
    opening_size=0,
    closing_size=0,
)


def create_scene(
    sky,
    ground,
    width=320,
    height=200,
):
    image = np.empty(
        (height, width, 3),
        dtype=np.uint8,
    )

    image[:, :] = sky
    image[150:, :] = ground

    return image


def iou(predicted, expected):
    predicted = predicted != 0
    expected = expected != 0

    return np.count_nonzero(predicted & expected) / max(
        1,
        np.count_nonzero(predicted | expected),
    )


@pytest.mark.parametrize(
    "sky,ground",
    PALETTES,
)
def test_multiple_terrain_palettes(sky, ground):
    image = create_scene(
        sky,
        ground,
    )

    result = AdaptiveTerrainSegmenter(FAST_CONFIG).reconstruct(image)

    assert result.terrain.ground_profile == (150,) * 320

    assert result.diagnostics.reliable


@pytest.mark.parametrize(
    "sky,ground",
    PALETTES,
)
def test_multiple_hill_palettes(sky, ground):
    image = create_scene(
        sky,
        ground,
    )

    truth = np.zeros(
        (200, 320),
        dtype=np.uint8,
    )

    truth[150:, :] = 1

    polygon = np.array(
        [
            [80, 150],
            [130, 80],
            [180, 80],
            [230, 150],
        ],
        dtype=np.int32,
    )

    cv2.fillPoly(
        image,
        [polygon],
        ground,
    )

    cv2.fillPoly(
        truth,
        [polygon],
        1,
    )

    result = AdaptiveTerrainSegmenter(FAST_CONFIG).reconstruct(image)

    assert (
        iou(
            result.terrain.mask,
            truth,
        )
        > 0.99
    )

    assert result.terrain.ground_height(150) == 80


def test_disconnected_background_rejected():
    image = create_scene(
        (140, 200, 240),
        (60, 40, 45),
    )

    image[20:70, 100:200] = (60, 40, 45)

    result = AdaptiveTerrainSegmenter(FAST_CONFIG).reconstruct(image)

    assert result.terrain.occupied(Point(150, 40)) is False

    assert result.terrain.occupied(Point(150, 170)) is True


def test_learns_multiple_ground_colors():
    image = create_scene(
        (140, 200, 240),
        (60, 40, 45),
    )

    image[150:, :160] = (130, 80, 60)

    result = AdaptiveTerrainSegmenter(FAST_CONFIG).reconstruct(image)

    assert len(result.diagnostics.palette.centers) >= 2

    assert result.terrain.ground_profile == (150,) * 320


def test_uniform_image_unreliable():
    image = np.full(
        (200, 320, 3),
        100,
        dtype=np.uint8,
    )

    result = AdaptiveTerrainSegmenter(FAST_CONFIG).reconstruct(image)

    assert not result.diagnostics.reliable

    assert "Excessive terrain coverage" in result.diagnostics.warnings


def test_exclusion_mask():
    image = create_scene(
        (140, 200, 240),
        (60, 40, 45),
    )

    exclusion = np.zeros(
        (200, 320),
        dtype=np.uint8,
    )

    exclusion[160:180, 100:120] = 1

    result = AdaptiveTerrainSegmenter(FAST_CONFIG).reconstruct(
        image,
        exclusion_mask=exclusion,
    )

    assert result.terrain.occupied(Point(110, 170)) is False


def test_resolution_restored():
    image = create_scene(
        (140, 200, 240),
        (60, 40, 45),
    )

    result = AdaptiveTerrainSegmenter(
        replace(
            FAST_CONFIG,
            processing_width=160,
        )
    ).reconstruct(image)

    assert result.terrain.width == 320
    assert result.terrain.height == 200


def test_grabcut_refinement():
    image = create_scene(
        (140, 200, 240),
        (60, 40, 45),
    )

    result = AdaptiveTerrainSegmenter(
        replace(
            FAST_CONFIG,
            grabcut_iterations=1,
        )
    ).reconstruct(image)

    assert result.diagnostics.refinement_applied
    assert result.diagnostics.reliable


def test_palette_tolerances():
    image = create_scene(
        (140, 200, 240),
        (60, 40, 45),
    )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB,
    )

    palette = learn_palette(
        lab,
        FAST_CONFIG,
    )

    assert palette.sample_count > 0
    assert palette.centers

    for tolerance in palette.distances:
        assert (
            FAST_CONFIG.minimum_color_distance
            <= tolerance
            <= FAST_CONFIG.maximum_color_distance
        )


@pytest.mark.parametrize("seed", range(20))
def test_randomized_color_palettes(seed):
    rng = np.random.default_rng(seed)

    sky = tuple(int(value) for value in rng.integers(180, 256, size=3))

    ground = tuple(int(value) for value in rng.integers(0, 100, size=3))

    image = create_scene(
        sky,
        ground,
    )

    truth = np.zeros(
        (200, 320),
        dtype=np.uint8,
    )

    truth[150:, :] = 1

    result = AdaptiveTerrainSegmenter(FAST_CONFIG).reconstruct(image)

    assert (
        iou(
            result.terrain.mask,
            truth,
        )
        > 0.99
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"processing_width": 0},
        {"clusters": 0},
        {"seed_bottom_fraction": 0.0},
        {"seed_top_fraction": 0.6},
        {"seed_side_margin": 0.5},
        {"minimum_color_distance": -1.0},
        {"maximum_color_distance": 0.0},
        {"opening_size": 2},
        {"grabcut_iterations": -1},
        {"maximum_coverage": 0.0},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        AdaptiveTerrainConfig(**kwargs)


def test_fill_enclosed_hole():
    mask = np.zeros((200, 320), dtype=np.uint8)
    mask[150:, :] = 1
    mask[165:175, 20:30] = 0

    repaired = fill_enclosed_holes(mask)

    assert np.all(repaired[150:, :] == 1)
    assert np.all(repaired[:150, :] == 0)


def test_preserve_open_gap():
    mask = np.zeros((200, 320), dtype=np.uint8)
    mask[150:, :] = 1
    mask[150:175, 20:30] = 0

    repaired = fill_enclosed_holes(mask)

    assert np.array_equal(repaired, mask)


def test_preserve_large_hole():
    mask = np.zeros((200, 320), dtype=np.uint8)
    mask[100:, :] = 1
    mask[120:180, 100:200] = 0

    repaired = fill_enclosed_holes(mask)

    assert np.array_equal(repaired, mask)


def test_disable_hole_repair():
    mask = np.ones((100, 100), dtype=np.uint8)
    mask[40:45, 40:45] = 0

    repaired = fill_enclosed_holes(
        mask,
        maximum_fraction=0.0,
    )

    assert np.array_equal(repaired, mask)


@pytest.mark.parametrize(
    "fraction",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_hole_fraction(fraction):
    mask = np.ones((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        fill_enclosed_holes(mask, fraction)
